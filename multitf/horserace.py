"""
horserace.py — direction vs vol/reaction, same multi-TF features, honest OOS IC.

Purged walk-forward LightGBM. Both heads train on the identical multi-resolution feature
frame; we compare pooled out-of-sample Spearman IC. Controls:
  - shuffled-target: permute y in train -> OOS IC must collapse to ~0 (guards against leakage
    / spurious fit).
  - single-feature anchors: IC of the 15m trend vs forward direction (the literal "15m uptrend
    denoises 1m" claim) and IC of HTF vol vs forward |return|.

Prior: vol/reaction IC clearly > 0; direction IC ~ 0. The horse race lets the data say it.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb

from multitf import features as F

OUT = Path(__file__).resolve().parent / "output"
HORIZON = 30
N_FOLDS = 6
LGB_PARAMS = dict(objective="regression", num_leaves=31, learning_rate=0.03,
                  n_estimators=300, feature_fraction=0.7, bagging_fraction=0.7,
                  bagging_freq=1, min_child_samples=200, lambda_l2=1.0,
                  verbosity=-1, n_jobs=-1)


def _ic(pred, y):
    m = np.isfinite(pred) & np.isfinite(y)
    if m.sum() < 30:
        return np.nan
    return float(stats.spearmanr(pred[m], y[m]).correlation)


def purged_wf(X, y, time_idx, horizon, n_folds, shuffle_train=False, seed=0):
    """Expanding purged walk-forward; returns pooled OOS predictions (NaN where not predicted)."""
    n = len(X)
    bounds = np.linspace(0, n, n_folds + 1).astype(int)
    oos = np.full(n, np.nan)
    rng = np.random.RandomState(seed)
    for i in range(1, n_folds):
        tr_end = bounds[i] - horizon            # purge: drop last `horizon` train rows
        te_lo, te_hi = bounds[i], bounds[i + 1]
        if tr_end < 500:
            continue
        Xtr, ytr = X[:tr_end], y[:tr_end]
        ok = np.isfinite(ytr) & np.isfinite(Xtr).all(axis=1)
        Xtr, ytr = Xtr[ok], ytr[ok]
        if shuffle_train:
            ytr = rng.permutation(ytr)
        if len(ytr) < 500:
            continue
        model = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed)
        model.fit(Xtr, ytr)
        Xte = X[te_lo:te_hi]
        pred = model.predict(Xte)
        oos[te_lo:te_hi] = pred
    return oos


def run(paths, instrument, label):
    print(f"\n### {label} ###  building multi-TF frame ...", flush=True)
    frame = F.build_frame(paths, instrument=instrument, decision="1min",
                          htf=("5min", "15min", "30min", "60min", "1D"), horizon=HORIZON)
    feat_cols = F.feature_columns(frame)
    # rows usable as features (need warmup); targets handled inside folds
    good = np.isfinite(frame[feat_cols].to_numpy()).all(axis=1)
    frame = frame[good].reset_index(drop=True)
    X = frame[feat_cols].to_numpy(dtype="float64")
    print(f"  {len(frame):,} bars | {len(feat_cols)} features ({instrument} 1m, HTF 5/15/30/60m+D)")

    rep = {"instrument": instrument, "n_bars": int(len(frame)), "n_features": len(feat_cols),
           "horizon_min": HORIZON}

    for head, ycol in (("direction", "y_ret"), ("vol_reaction", "y_absret"),
                       ("reaction_range", "y_range")):
        y = frame[ycol].to_numpy(dtype="float64")
        oos = purged_wf(X, y, frame.index.to_numpy(), HORIZON, N_FOLDS)
        oos_sh = purged_wf(X, y, frame.index.to_numpy(), HORIZON, N_FOLDS, shuffle_train=True)
        rep[head] = {"oos_ic": round(_ic(oos, y), 4),
                     "oos_ic_shuffled": round(_ic(oos_sh, y), 4)}
        print(f"  {head:15s}: OOS IC {rep[head]['oos_ic']:+.4f}   "
              f"(shuffled-target {rep[head]['oos_ic_shuffled']:+.4f})")

    # single-feature anchors (descriptive, full-sample)
    def feat_ic(col, ycol):
        if col not in frame.columns:
            return None
        return round(_ic(frame[col].to_numpy(), frame[ycol].to_numpy()), 4)
    rep["anchors"] = {
        "15m_trend_vs_fwd_direction": feat_ic("15min_mom20", "y_ret"),
        "30m_trend_vs_fwd_direction": feat_ic("30min_mom20", "y_ret"),
        "15m_vol_vs_fwd_absret": feat_ic("15min_rv20", "y_absret"),
        "ltf_natr_vs_fwd_absret": feat_ic("natr", "y_absret"),
    }
    print(f"  anchors: 15m-trend->dir {rep['anchors']['15m_trend_vs_fwd_direction']} | "
          f"15m-vol->|ret| {rep['anchors']['15m_vol_vs_fwd_absret']} | "
          f"natr->|ret| {rep['anchors']['ltf_natr_vs_fwd_absret']}")
    return rep


def main():
    OUT.mkdir(exist_ok=True)
    nq = sorted(glob.glob(r"NQ_ohlcv_1s_2025-09.parquet")
                + glob.glob(r"NQ_ohlcv_1s_2025-1*.parquet")
                + glob.glob(r"NQ_ohlcv_1s_2026-0*.parquet"))
    rep = run(nq, "NQ", "NQ 2025-09..2026-03")
    verdict = ("VOL/REACTION predictable, DIRECTION not"
               if (rep["vol_reaction"]["oos_ic"] > 0.05 and abs(rep["direction"]["oos_ic"]) < 0.03)
               else "see ICs")
    rep["verdict"] = verdict
    print(f"\n  VERDICT: {verdict}")
    (OUT / "horserace_nq.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"  wrote {OUT/'horserace_nq.json'}")


if __name__ == "__main__":
    main()
