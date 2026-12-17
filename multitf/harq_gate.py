"""
harq_gate.py -- do the seven 1-min features add to the deployed HAR-log sigma_fwd_5 forecaster?

Follow-up item 8d.2 of the range-predictor review. vol_scaling/output/NQ_sigma_fwd_harlog_full.parquet carries, per UTC
minute T (= the bar [T, T+60), information through T+60 s), the walk-forward HAR-log forecast
sigma_fwd_5 of total volatility over the next 5 minutes (TSRV_1s, FFF-deseasonalised, daily refit).

Target: log realised 5-min vol = log sqrt(sum of squared 1-min log returns over (t, t+5]) (the
target_gate convention; HAR's own fwd_var_real_5 reported beside as a check).
Nulls, each fit per purged fold on train rows only, nonlinear where more than one input:
  A  clock + trailing |r1| block                (target_gate's null)
  B  log sigma_fwd_5 alone (OLS rescale)        (the deployed forecaster as is)
  C  LGB(clock + trailing block + log sigma_fwd_5)
Then the ltf7 model on the de-clocked residual after B and after C, each with its own shuffle.
Unit: within-day daily Spearman IC over days, RTH ex-event, SWEEP months. Writes
output/harq_gate_nq_h5.json. Touches no existing file.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from multitf import features as F
from multitf.clock_gate import OUT, HORIZON, N_FOLDS, LGB_PARAMS, et_clock, event_mask, clock_curve
from multitf.book_gate import purged_wf, report
from multitf.target_gate import minute_volume, trailing_block, null_and_residual
import lightgbm as lgb

import os
TARGET = os.environ.get("HG_TARGET", "r1")   # r1 = sqrt(sum r1^2); tsrv = HAR's own fwd_var_real
TFS = ("5min", "15min", "30min", "60min", "1D")
SIG = r"vol_scaling\output\NQ_sigma_fwd_harlog_full.parquet"


def ols_null(x, ly, minute):
    """Per-fold OLS of ly on [1, x, clock]; OOS prediction (null B)."""
    n = len(ly)
    bounds = np.linspace(0, n, N_FOLDS + 1).astype(int)
    pred = np.full(n, np.nan)
    for i in range(1, N_FOLDS):
        tr_end, te_lo, te_hi = bounds[i] - HORIZON, bounds[i], bounds[i + 1]
        ok = np.isfinite(ly[:tr_end]) & np.isfinite(x[:tr_end])
        if ok.sum() < 500:
            continue
        curve = clock_curve(minute[:tr_end][ok], ly[:tr_end][ok])
        Xtr = np.column_stack([np.ones(ok.sum()), x[:tr_end][ok], curve[minute[:tr_end][ok]]])
        b = np.linalg.lstsq(Xtr, ly[:tr_end][ok], rcond=None)[0]
        Xte = np.column_stack([np.ones(te_hi - te_lo), x[te_lo:te_hi], curve[minute[te_lo:te_hi]]])
        pred[te_lo:te_hi] = Xte @ b
    return pred


def daily_ic(pred, y, day):
    m = np.isfinite(pred) & np.isfinite(y)
    out = []
    for g in np.unique(day[m]):
        gm = (day == g) & m
        if gm.sum() >= 60:
            c = stats.spearmanr(pred[gm], y[gm]).correlation
            if np.isfinite(c):
                out.append(c)
    a = np.array(out)
    return round(float(a.mean()), 4), round(float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))), 2), len(a)


def main():
    frame = pd.read_parquet(OUT / "clock_gate_frame_h5.parquet")
    price_cols = F.feature_columns(frame)
    ltf_cols = [c for c in price_cols if not c.startswith(TFS)]
    ts_utc, et, minute = et_clock(frame)
    frame["_utc"] = ts_utc.dt.tz_localize(None).to_numpy()
    n0 = len(frame)
    frame = frame.merge(minute_volume(), on="_utc", how="left")
    sig = pd.read_parquet(SIG, columns=[f"sigma_fwd_{HORIZON}", f"fwd_var_real_{HORIZON}"]).rename(columns={f"sigma_fwd_{HORIZON}": "sigma_fwd", f"fwd_var_real_{HORIZON}": "fwd_var_real"})
    sig.index = sig.index.tz_convert("UTC").tz_localize(None)
    sig = sig.rename_axis("_utc").reset_index()
    frame = frame.merge(sig, on="_utc", how="left")
    assert len(frame) == n0
    day = frame["date_et"].astype(str).to_numpy()
    ev = event_mask(et)
    rth = (minute >= 570) & (minute < 960)
    close = frame["close"].to_numpy(dtype="float64")
    r1 = np.diff(np.log(close), prepend=np.nan)
    fwd_rv = (pd.Series(r1 ** 2).rolling(HORIZON).sum().shift(-HORIZON).to_numpy()) ** 0.5
    ly = np.log(np.clip(fwd_rv, 1e-9, None))
    ly[~np.isfinite(fwd_rv) | (fwd_rv <= 0)] = np.nan
    if TARGET == "tsrv":
        vr = frame["fwd_var_real"].to_numpy(dtype="float64")
        ly = np.where(np.isfinite(vr) & (vr > 0), 0.5 * np.log(np.clip(vr * HORIZON, 1e-30, None)), np.nan)
    lsig = np.log(np.clip(frame["sigma_fwd"].to_numpy(dtype="float64"), 1e-12, None))
    lsig[~np.isfinite(frame["sigma_fwd"].to_numpy(dtype="float64"))] = np.nan
    lreal = 0.5 * np.log(np.clip(frame["fwd_var_real"].to_numpy(dtype="float64") * HORIZON, 1e-30, None))
    print(f"sigma_fwd_{HORIZON} present on {np.isfinite(lsig).mean():.1%} of frame bars, "
          f"{(np.isfinite(lsig) & rth).sum():,} RTH bars", flush=True)

    trail = trailing_block(np.abs(r1))
    nullA = null_and_residual(trail, ly, minute)
    nullB = ols_null(lsig, ly, minute)
    nullC = null_and_residual(np.column_stack([trail, lsig]), ly, minute)
    Xl = frame[ltf_cols].to_numpy(dtype="float64")

    keep = rth & ~ev & np.isfinite(ly) & np.isfinite(lsig) & np.isfinite(nullA) & np.isfinite(nullB) & np.isfinite(nullC)
    dd, mm = day[keep], minute[keep]
    rep = {"months": "SWEEP 2025-10,2025-11,2026-01,2026-02", "n_bars": int(keep.sum()),
           "n_days": int(len(np.unique(dd))), "target": TARGET, "horizon": HORIZON}
    print(f"\nRTH ex-event OOS bars: {keep.sum():,} over {len(np.unique(dd))} days\n")
    print("within-day daily IC of each predictor against the RAW log target:")
    for name, p in (("HAR sigma_fwd_5 (raw, no fit)", lsig), ("null A clock+trailing", nullA),
                    ("null B HAR rescaled", nullB), ("null C clock+trailing+HAR", nullC)):
        ic, t, nd = daily_ic(p[keep], ly[keep], dd)
        pooled = round(float(stats.spearmanr(p[keep], ly[keep]).correlation), 4)
        rep[f"raw:{name}"] = {"daily_ic": ic, "daily_t": t, "n_days": nd, "pooled_ic": pooled}
        print(f"  {name:32s} daily IC {ic:+.3f} t {t:+.1f} | pooled {pooled:+.3f}")
    ic, t, nd = daily_ic(lsig[keep], lreal[keep], dd)
    print(f"  (HAR vs its own TSRV target)      daily IC {ic:+.3f} t {t:+.1f}")
    rep["har_vs_own_target_daily_ic"] = ic

    print("\nltf7 on the de-clocked residual after each null (each with its own shuffle):")
    for nname, null in (("B_HAR", nullB), ("C_clock+trail+HAR", nullC), ("A_clock+trail", nullA)):
        resid = (ly - null)[keep]
        sub = {}
        for tag, sh in (("ltf7", False), ("ltf7_SHUFFLED", True)):
            pred, ycorr = purged_wf(Xl[keep], resid, minute=mm, shuffle=sh)
            report(f"after {nname}: {tag}", pred, ycorr, dd, sub)
        rep[f"residual_after_{nname}"] = sub

    # encompassing on the raw target: HAR + ltf7-OOS-prediction (day-clustered)
    from multitf.clock_gate import cluster_t
    pred_l, _ = purged_wf(Xl[keep], (ly - nullC)[keep], minute=mm)
    m = np.isfinite(pred_l)
    _, tt, nd = cluster_t(np.column_stack([nullC[keep][m], pred_l[m]]), ly[keep][m], dd[m])
    rep["encompassing_t_ltf7_given_nullC"] = round(float(tt[2]), 2)
    print(f"\nencompassing on raw target: t(ltf7 | null C) {tt[2]:+.2f}, t(null C | ltf7) {tt[1]:+.2f} over {nd} days")
    (OUT / f"harq_gate_nq_h{HORIZON}_{TARGET}.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"wrote {OUT / f'harq_gate_nq_h{HORIZON}_{TARGET}.json'}")


if __name__ == "__main__":
    main()
