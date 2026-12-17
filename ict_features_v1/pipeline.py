"""
pipeline.py — orchestrate the deterministic ICT feature core.

Two stages:
  1. timeframe_features(bars, ...) : assemble every single-asset module's output for one
     timeframe into a wide per-bar frame (with bar_open_et / bar_close_et / OHLC meta).
  2. build(...)                    : compute features for each timeframe, then map the
     higher-timeframe (HTF) features onto the lower-timeframe (LTF) decision grid with a
     STRICTLY-CAUSAL as-of join keyed on bar_close_et.

The as-of join is the load-bearing anti-look-ahead step. An LTF bar whose decision time
is its bar_close_et only ever sees an HTF bar that has ALREADY CLOSED (HTF bar_close_et
<= LTF bar_close_et). The in-progress HTF bar never leaks — this is exactly the failure
mode (using the not-yet-closed higher-timeframe bar) that silently inflates ICT/SMC
backtests. allow_exact_matches=True lets an HTF bar closing at the same instant be seen
(it is genuinely available then).

Output is written to a NEW file under ict_features_v1/output/ — no source file is touched.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ict_features_v1 import bars as B
from ict_features_v1 import swings as SW
from ict_features_v1 import structure as ST
from ict_features_v1 import imbalances as IM
from ict_features_v1 import liquidity as LQ
from ict_features_v1 import fib as FB
from ict_features_v1 import gaps as GP
from ict_features_v1 import sessions as SE
from ict_features_v1 import smt as SMT

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

_META_COLS = ["date_et", "bar_open_et", "bar_close_et",
              "open", "high", "low", "close", "volume", "n_sec"]

# default FVG active-window prune per timeframe (bars) — bounds memory, keeps intraday
_DEFAULT_MAX_AGE = {"1min": 480, "5min": 288, "15min": 192, "30min": 160}


def timeframe_features(bars: pd.DataFrame, instrument: str = "NQ", k: int = 2,
                       k_higher: int = 1, max_tier: int = 3, range_tier: int = 2,
                       ref_tier: int = 1, atr_len: int = 14, disp_mult: float = 1.5,
                       eps_ticks: float = 4.0, max_age: int | None = None) -> pd.DataFrame:
    """All single-asset ICT features for one timeframe, aligned 1:1 to `bars`."""
    tick = B.TICK.get(instrument, 0.25)
    high = bars["high"].to_numpy(dtype="float64")
    low = bars["low"].to_numpy(dtype="float64")

    sf = SW.swing_features(bars, k=k, k_higher=k_higher, max_tier=max_tier)
    piv = SW.swing_tiers(high, low, k=k, k_higher=k_higher, max_tier=max_tier)

    struct = ST.structure_features(bars, range_tier=range_tier, ref_tier=ref_tier,
                                   atr_len=atr_len, disp_mult=disp_mult, swing_feats=sf)
    imb = IM.imbalance_features(bars, max_age=max_age)
    liq = LQ.liquidity_features(bars, tick=tick, k=k, eps_ticks=eps_ticks,
                                swing_feats=sf, pivots=piv)
    fbf = FB.ote_features(bars, swing_feats=sf)
    gpf = GP.gap_features(bars)
    sef = SE.session_features(bars)

    meta = bars[[c for c in _META_COLS if c in bars.columns]].reset_index(drop=True)
    parts = [meta, sf, struct, imb, liq, fbf, gpf, sef]
    parts = [p.reset_index(drop=True) for p in parts]
    out = pd.concat(parts, axis=1)
    return out


def asof_merge_htf(ltf: pd.DataFrame, htf: pd.DataFrame, htf_freq: str) -> pd.DataFrame:
    """Attach HTF features to the LTF grid, causal as-of on bar_close_et (backward)."""
    drop = {"bar_close_et", "date_et", "n_sec"}  # redundant HTF meta
    feat_cols = [c for c in htf.columns if c not in drop]
    right = pd.concat([htf[["bar_close_et"]], htf[feat_cols].add_prefix(f"{htf_freq}_")],
                      axis=1).sort_values("bar_close_et").reset_index(drop=True)
    left = ltf.sort_values("bar_close_et").reset_index(drop=True)
    merged = pd.merge_asof(left, right, on="bar_close_et",
                           direction="backward", allow_exact_matches=True)
    return merged


def build(paths: str | Path | Iterable[str | Path], instrument: str = "NQ",
          decision_freq: str = "1min",
          htf_freqs: Iterable[str] = ("5min", "15min", "30min"),
          secondary_paths: str | Path | Iterable[str | Path] | None = None,
          secondary_name: str = "es",
          dates: Iterable | None = None, **params) -> pd.DataFrame:
    """End-to-end build of the ICT feature frame on the decision grid.

    `dates` optionally restricts to a set of ET dates (datetime.date). Returns the wide
    feature frame; does not write (use main() / to_parquet for that).
    """
    all_freqs = [decision_freq] + list(htf_freqs)
    tfs_bars = B.build_timeframes(paths, freqs=all_freqs)

    if dates is not None:
        dset = set(dates)
        tfs_bars = {f: d[d["date_et"].isin(dset)].reset_index(drop=True)
                    for f, d in tfs_bars.items()}

    tf_feats = {}
    for f, bdf in tfs_bars.items():
        ma = params.get("max_age", _DEFAULT_MAX_AGE.get(f))
        tf_feats[f] = timeframe_features(
            bdf, instrument=instrument, max_age=ma,
            **{k_: v for k_, v in params.items() if k_ != "max_age"})

    ltf = tf_feats[decision_freq]
    for f in htf_freqs:
        ltf = asof_merge_htf(ltf, tf_feats[f], f)

    # SMT on the decision grid (same timeframe both assets)
    if secondary_paths is not None:
        sec_bars = B.build_timeframes(secondary_paths, freqs=(decision_freq,))[decision_freq]
        if dates is not None:
            sec_bars = sec_bars[sec_bars["date_et"].isin(set(dates))].reset_index(drop=True)
        pri_bars = tfs_bars[decision_freq]
        smt = SMT.smt_features(pri_bars, sec_bars, k=params.get("k", 2),
                               primary_name=instrument.lower(), secondary_name=secondary_name)
        smt = smt.reset_index(drop=True)
        # ltf was sorted by bar_close_et inside asof; re-sort smt onto same order
        ltf = ltf.sort_values("bar_close_et").reset_index(drop=True)
        # align smt (same order as pri_bars == decision grid pre-sort) by bar_open_et
        key = tfs_bars[decision_freq][["bar_open_et"]].reset_index(drop=True)
        smt = pd.concat([key, smt], axis=1)
        ltf = ltf.merge(smt, on="bar_open_et", how="left")
    return ltf


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    nq_path = r"NQ_ohlcv_1s_2026-03.parquet"
    es_path = r"es_data\ES_ohlcv_1s_2026Q1.parquet"

    print("building NQ ICT features (1min grid, HTF 5/15/30, +ES SMT) for 2026-03 ...",
          flush=True)
    feats = build(nq_path, instrument="NQ", decision_freq="1min",
                  htf_freqs=("5min", "15min", "30min"),
                  secondary_paths=es_path, secondary_name="es")
    out = OUTPUT_DIR / "NQ_ict_1min_2026-03.parquet"
    feats.to_parquet(out, index=False)
    print(f"  wrote {out}")
    print(f"  shape {feats.shape}  ({feats.shape[1]} feature columns)")
    print(f"  dates {feats['date_et'].nunique()}  rows {len(feats):,}")
    # quick causal spot-check: HTF columns present & not all-NaN
    htf_cols = [c for c in feats.columns if c.startswith(("5min_", "15min_", "30min_"))]
    print(f"  HTF as-of columns: {len(htf_cols)}  e.g. {htf_cols[:3]}")
    print(f"  30min_structure_dir non-null: {feats['30min_structure_dir'].notna().mean():.1%}")
    smt_cols = [c for c in feats.columns if c.startswith("smt_")]
    print(f"  SMT columns: {smt_cols}")
    print(f"  smt_bear_event count on 1min grid: {int(feats['smt_bear_event'].sum())}")


if __name__ == "__main__":
    main()
