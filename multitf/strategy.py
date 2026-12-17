"""
strategy.py — turn the vol/reaction model into P&L: a VOLATILITY-CONDITIONED BREAKOUT.

Thesis: direction is unpredictable, but EXPANSION is (reaction-range OOS IC 0.73). A breakout
monetises magnitude without forecasting direction — it picks the side at the moment of the break.
So: only when the model's OUT-OF-SAMPLE predicted forward range is high (top trailing tercile),
take a Donchian breakout, bracket sized to the predicted range, time-stopped, flat by horizon.
Realistic 3-tick cost. Then the trade_gates battery judges it — no rooting for a pass.

The exit is a `bracket_label` defined for ANY (bar, dir), so the battery scores the breakout-
selected entries AND its random/vol-matched/time-matched nulls with the IDENTICAL exit — isolating
whether the breakout SELECTION (vol filter + Donchian timing) actually adds value.
Everything causal: pred_range is purged-walk-forward OOS; Donchian uses prior bars; entry at the
breakout bar's close; exit scans forward bars.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from multitf import features as F
from multitf import horserace as HR
from trade_gates import battery as TG

OUT = Path(__file__).resolve().parent / "output"
DECISION = "5min"
HORIZON_RANGE = 6
DON = 12
TIME_STOP = 6
TGT_MULT, STOP_MULT = 1.0, 0.7
TOP_Q = 0.66
TICK = {"NQ": 0.25, "ES": 0.25}
DOLLAR = {"NQ": 5.0, "ES": 12.5}


def make_bracket_label(frame, pred_range, instrument, cost_ticks=3.0):
    tick = TICK[instrument]
    close = frame["close"].to_numpy("float64")
    high = frame["high"].to_numpy("float64")
    low = frame["low"].to_numpy("float64")
    n = len(frame)

    def one(t, d):
        pr = pred_range[t]
        if not np.isfinite(pr) or pr <= 0:
            return np.nan
        entry = close[t]
        band = max(pr * entry, 4 * tick)          # pred_range is a fraction of price
        tgt = entry + d * TGT_MULT * band
        stp = entry - d * STOP_MULT * band
        end = min(t + TIME_STOP, n - 1)
        for j in range(t + 1, end + 1):
            ht = (high[j] >= tgt) if d == 1 else (low[j] <= tgt)
            hs = (low[j] <= stp) if d == 1 else (high[j] >= stp)
            if hs:
                return -abs(stp - entry) / tick - cost_ticks
            if ht:
                return abs(tgt - entry) / tick - cost_ticks
        return d * (close[end] - entry) / tick - cost_ticks

    def label(idxs, dirs):
        return np.array([one(int(t), int(dd)) for t, dd in zip(idxs, dirs)])
    return label


def select_breakouts(frame, pred_range, instrument):
    """Vol-filtered Donchian breakout entries (non-overlapping for the P&L total)."""
    close = frame["close"].to_numpy("float64")
    high = frame["high"].to_numpy("float64")
    low = frame["low"].to_numpy("float64")
    n = len(frame)
    don_hi = pd.Series(high).rolling(DON).max().shift(1).to_numpy()
    don_lo = pd.Series(low).rolling(DON).min().shift(1).to_numpy()
    thr = pd.Series(pred_range).rolling(2000, min_periods=500).quantile(TOP_Q).to_numpy()
    sess = frame["in_rth"].to_numpy() if "in_rth" in frame.columns else np.ones(n, bool)

    idx, dirs = [], []
    i = 0
    while i < n - 1:
        if (np.isfinite(pred_range[i]) and np.isfinite(thr[i]) and pred_range[i] >= thr[i]
                and sess[i] and np.isfinite(don_hi[i])):
            d = 1 if close[i] > don_hi[i] else (-1 if close[i] < don_lo[i] else 0)
            if d != 0:
                idx.append(i); dirs.append(d)
                i += TIME_STOP + 1            # avoid overlapping the P&L
                continue
        i += 1
    return np.array(idx, dtype="int64"), np.array(dirs, dtype="int64")


def run(paths, instrument, label):
    print(f"\n### {label} ### building 5m multi-TF frame ...", flush=True)
    frame = F.build_frame(paths, instrument=instrument, decision=DECISION,
                          htf=("15min", "30min", "60min", "1D"), horizon=HORIZON_RANGE)
    feat_cols = F.feature_columns(frame)
    good = np.isfinite(frame[feat_cols].to_numpy()).all(axis=1)
    frame = frame[good].reset_index(drop=True)
    X = frame[feat_cols].to_numpy("float64")
    print(f"  {len(frame):,} bars | OOS predicting forward range ...", flush=True)
    pred_range = HR.purged_wf(X, frame["y_range"].to_numpy("float64"),
                              frame.index.to_numpy(), HORIZON_RANGE, HR.N_FOLDS)

    bracket = make_bracket_label(frame, pred_range, instrument, cost_ticks=3.0)
    idx, dirs = select_breakouts(frame, pred_range, instrument)
    dol = DOLLAR[instrument]
    if len(idx) < 30:
        print(f"  only {len(idx)} trades"); return {"instrument": instrument, "n_trades": int(len(idx)),
                                                     "verdict": "TOO FEW TRADES"}
    net = bracket(idx, dirs)
    net = net[np.isfinite(net)]
    print(f"  trades {len(net)} | mean {net.mean():+.2f}t (${net.mean()*dol:+.0f}) "
          f"| total ${net.sum()*dol:+,.0f} | win {(net>0).mean()*100:.0f}% "
          f"| {len(net)/frame['date_et'].nunique():.1f}/day")

    rep = TG.run_battery(
        frame, idx, dirs, bracket, vol_col="natr", date_col="date_et",
        payer_hypothesis=("breakout monetises predicted expansion: when the model forecasts a large "
                          "range, momentum + stop-cascade flow pays the breakout direction"),
        cost_floor_ticks=3.0, n_trials=8, horizon=TIME_STOP, session_col="in_rth",
        nboot=1500, dollar_per_tick=dol)
    TG.print_scorecard(rep)
    rep["total_usd"] = round(float(net.sum() * dol), 2)
    return rep


def main():
    OUT.mkdir(exist_ok=True)
    nq = sorted(glob.glob(r"NQ_ohlcv_1s_2025-09.parquet")
                + glob.glob(r"NQ_ohlcv_1s_2025-1*.parquet")
                + glob.glob(r"NQ_ohlcv_1s_2026-0*.parquet"))
    rep = run(nq, "NQ", "NQ vol-conditioned breakout")
    (OUT / "strategy_volbreakout_nq.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\n  wrote {OUT/'strategy_volbreakout_nq.json'}")


if __name__ == "__main__":
    main()
