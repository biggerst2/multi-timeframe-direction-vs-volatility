"""
target_gate.py -- do we have a predictor that WORKS for volume, volatility or range?

Same gate for all three, so the numbers are comparable:

  target      log of the forward H-min quantity, on the 1-min decision grid
                range   (max high - min low)/close over (t, t+H]
                rv      sqrt(sum of squared 1-min log returns) over (t, t+H]
                volume  contracts traded over (t, t+H]
  null        LGB(clock + trailing level of the SAME quantity), i.e. everything you get
              from "what time is it" plus "how big has it been lately"
  residual    log target - null (OOS), then de-clocked per fold
  predictors  price context (42 multi-TF features) / book (30 MBO features) / both
  score       WITHIN-DAY daily IC (the unit that matters -- pooled IC also carries the
              day-level level), each with its OWN shuffled-target control

RTH, scheduled macro windows excluded, SWEEP months only.
Writes output/target_gate_nq_h{H}.json. Touches no existing file.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ict_features_v1 import bars as B
from multitf import features as F
from multitf.clock_gate import (OUT, SUF, SWEEP, HORIZON, N_FOLDS, LGB_PARAMS,
                                clock_curve, cluster_t, et_clock, event_mask, _ic)
from multitf.book_gate import RAW, load_book, purged_wf, report

from pathlib import Path
import lightgbm as lgb


def minute_volume() -> pd.DataFrame:
    """1-min front-month volume on the same grid the frame uses."""
    cache = OUT / "minute_volume.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    raw = B.load_ohlcv_1s([str(Path(".") / p) for p in SWEEP])
    fm = B.select_front_month(raw)
    m1 = B.resample_bars(fm, "1min")
    out = m1[["bar_open_et", "volume"]].copy()
    out["_utc"] = out.pop("bar_open_et").dt.tz_convert("UTC").dt.tz_localize(None)
    out.to_parquet(cache, index=False)
    return out


def trailing_block(x: np.ndarray, windows=(5, 20, 60)) -> np.ndarray:
    """Causal trailing levels of a quantity + ratios between them (log space)."""
    s = pd.Series(np.log(np.clip(x, 1e-9, None)))
    cols = [s.rolling(w, min_periods=max(3, w // 3)).mean() for w in windows]
    block = [s.shift(1)] + cols + [cols[0] - cols[-1], cols[1] - cols[-1],
                                   s.rolling(20, min_periods=7).std()]
    return np.column_stack([c.to_numpy() for c in block])


def null_and_residual(Xnull, ly, minute, n=None):
    """Purged walk-forward nonlinear null; returns its OOS prediction."""
    n = len(ly)
    bounds = np.linspace(0, n, N_FOLDS + 1).astype(int)
    pred = np.full(n, np.nan)
    for i in range(1, N_FOLDS):
        tr_end, te_lo, te_hi = bounds[i] - HORIZON, bounds[i], bounds[i + 1]
        if tr_end < 500:
            continue
        curve = clock_curve(minute[:tr_end][np.isfinite(ly[:tr_end])],
                            ly[:tr_end][np.isfinite(ly[:tr_end])])
        Xtr = np.column_stack([Xnull[:tr_end], curve[minute[:tr_end]]])
        Xte = np.column_stack([Xnull[te_lo:te_hi], curve[minute[te_lo:te_hi]]])
        ok = np.isfinite(ly[:tr_end])
        if ok.sum() < 500:
            continue
        m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=0)
        m.fit(Xtr[ok], ly[:tr_end][ok])
        pred[te_lo:te_hi] = m.predict(Xte)
    return pred


def main():
    frame = pd.read_parquet(OUT / f"clock_gate_frame{SUF}.parquet")
    price_cols = F.feature_columns(frame)
    ts_utc, et, minute = et_clock(frame)
    frame["_utc"] = ts_utc.dt.tz_localize(None).to_numpy()   # naive UTC on both sides
    vol = minute_volume()
    n0 = len(frame)
    frame = frame.merge(vol, on="_utc", how="left")
    assert len(frame) == n0, "minute_volume has duplicate minutes"
    print(f"volume joined on {frame['volume'].notna().mean():.1%} of bars", flush=True)
    day = frame["date_et"].astype(str).to_numpy()
    ev = event_mask(et)
    rth = (minute >= 570) & (minute < 960)

    # forward quantities over (t, t+H]
    close = frame["close"].to_numpy(dtype="float64")
    r1 = np.diff(np.log(close), prepend=np.nan)
    fwd_rv = (pd.Series(r1 ** 2).rolling(HORIZON).sum()
              .shift(-HORIZON).to_numpy()) ** 0.5
    v = frame["volume"].to_numpy(dtype="float64")
    fwd_vol = pd.Series(v).rolling(HORIZON).sum().shift(-HORIZON).to_numpy()
    targets = {"range": frame["y_range"].to_numpy(dtype="float64"),
               "rv": fwd_rv, "volume": fwd_vol}

    # trailing level of each quantity = its own persistence null input
    trail = {"range": trailing_block(((frame["high"] - frame["low"]) / close).to_numpy()),
             "rv": trailing_block(np.abs(r1)),
             "volume": trailing_block(v)}

    book = load_book(enrich=False)
    bar_close_utc = ts_utc + pd.Timedelta(minutes=1)
    Xp_all = frame[price_cols].to_numpy(dtype="float64")

    rep = {"horizon_min": HORIZON, "months": "SWEEP 2025-10,2025-11,2026-01,2026-02",
           "filters": "RTH, macro windows excluded, target de-clocked per fold",
           "score": "within-day daily IC vs own shuffled control"}

    for name, y_raw in targets.items():
        ly = np.log(np.clip(y_raw, 1e-9, None))
        ly[~np.isfinite(y_raw) | (y_raw <= 0)] = np.nan
        Xnull = trail[name]
        nullpred = null_and_residual(Xnull, ly, minute)
        resid = ly - nullpred

        keep = rth & ~ev & np.isfinite(resid)
        d = pd.DataFrame({"bar_close_utc": bar_close_utc[keep].to_numpy(),
                          "day": day[keep], "resid": resid[keep],
                          "minute": minute[keep]}).reset_index(drop=True)
        Xp = Xp_all[keep]
        merged = pd.merge_asof(d.sort_values("bar_close_utc"), book,
                               left_on="bar_close_utc", right_on="book_ts",
                               direction="backward", tolerance=pd.Timedelta("90s"))
        ok = merged["book_ts"].notna().to_numpy()
        merged, Xp = merged[ok].reset_index(drop=True), Xp[ok]
        yy = merged["resid"].to_numpy(dtype="float64")
        dd = merged["day"].to_numpy()
        mm = merged["minute"].to_numpy()
        Xb = merged[RAW].to_numpy(dtype="float64")

        icn, _ = _ic(nullpred[keep][ok], ly[keep][ok])
        sub = {"null_IC_on_raw_log_target": round(float(icn), 4), "n_bars": int(len(merged))}
        print(f"\n=== {name.upper()} (H={HORIZON}min) ===  clock+trailing null reaches "
              f"IC {icn:+.3f} on the raw target; scoring what it CANNOT explain",
              flush=True)
        rep[name] = sub
        for tag, X in (("price", Xp), ("book", Xb),
                       ("book+price", np.column_stack([Xb, Xp]))):
            pred, ycorr = purged_wf(X, yy, minute=mm)
            report(f"{name}:{tag}", pred, ycorr, dd, sub)
            pred_s, _ = purged_wf(X, yy, minute=mm, shuffle=True)
            report(f"{name}:{tag}_SHUFFLED", pred_s, ycorr, dd, sub)

    (OUT / f"target_gate_nq{SUF}.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nwrote {OUT / f'target_gate_nq{SUF}.json'}")


if __name__ == "__main__":
    main()
