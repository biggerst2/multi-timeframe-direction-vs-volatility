"""
clock_gate.py -- does the range head beat the CLOCK, and is the residual just an event?

The reaction head's OOS IC +0.73 (horserace.py) is measured against the raw forward
30-min range. Open and close are always big, so a model that has only learned the
diurnal shape scores a huge IC while knowing nothing. This script measures the head
against the right benchmark and strips the scheduled calendar:

  rung 0  clock          : per-minute-of-day mean of log(forward range), fit on TRAIN
                           rows only inside each purged fold (causal climatology).
  rung 1  clock+persist  : clock + trailing vol level (OLS on train: rv20 / natr / 60m).
  head    LGB on the same 42 multi-TF features, trained on the RESIDUAL target
                           (log range - baseline), i.e. it may only earn IC for range
                           the benchmark cannot explain.

Scheduled macro releases (scripts/macro_calendar.csv: FOMC, CPI, NFP, PCE, PPI, ISM,
retail sales, GDP) are known to everyone in advance, so they are flagged and reported
separately: bar t is "event" if a release falls in [t-60min, t+30min] (the anticipation
hour plus the forward window).

Split: SWEEP months only (2025-10, 2025-11, 2026-01, 2026-02) per
PREREG_DATA_SPLIT_2026-09-05.md. CONFIRM months stay unspent.

Writes output/clock_gate_nq.json. Touches no existing file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb

from multitf import features as F

OUT = Path(__file__).resolve().parent / "output"
CAL = Path(r"scripts\macro_calendar.csv")
SWEEP = ["NQ_ohlcv_1s_2025-10.parquet", "NQ_ohlcv_1s_2025-11.parquet",
         "NQ_ohlcv_1s_2026-01.parquet", "NQ_ohlcv_1s_2026-02.parquet"]
HORIZON = int(os.environ.get("CG_HORIZON", "30"))
SUF = f"_h{HORIZON}"
N_FOLDS = 6
SMOOTH_MIN = 5                  # +/- minutes of smoothing on the clock climatology
EV_BEFORE, EV_AFTER = 60, 30    # minutes around a scheduled release
LGB_PARAMS = dict(objective="regression", num_leaves=31, learning_rate=0.03,
                  n_estimators=300, feature_fraction=0.7, bagging_fraction=0.7,
                  bagging_freq=1, min_child_samples=200, lambda_l2=1.0,
                  verbosity=-1, n_jobs=-1)


def _ic(pred, y, mask=None):
    m = np.isfinite(pred) & np.isfinite(y)
    if mask is not None:
        m = m & mask
    if m.sum() < 200:
        return float("nan"), int(m.sum())
    return float(stats.spearmanr(pred[m], y[m]).correlation), int(m.sum())


def clock_curve(minute, ly, smooth=SMOOTH_MIN):
    """Per-minute-of-day mean of ly, circularly smoothed. Returns a length-1440 array."""
    s = pd.Series(ly).groupby(pd.Series(minute)).mean()
    curve = pd.Series(np.nan, index=np.arange(1440), dtype="float64")
    curve.loc[s.index] = s.values
    ext = pd.concat([curve, curve, curve])                      # circular pad
    sm = ext.rolling(2 * smooth + 1, center=True, min_periods=1).mean()
    out = sm.iloc[1440:2880].to_numpy()
    return np.where(np.isfinite(out), out, float(np.nanmean(ly)))


def ols(X, y):
    Xd = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    return beta


def cluster_t(X, y, groups):
    """OLS with day-clustered SE. X excludes the intercept. Returns beta, t, n_clusters."""
    Xd = np.column_stack([np.ones(len(X)), X])
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    beta = XtX_inv @ (Xd.T @ y)
    resid = y - Xd @ beta
    meat = np.zeros((Xd.shape[1], Xd.shape[1]))
    for g in np.unique(groups):
        m = groups == g
        u = Xd[m].T @ resid[m]
        meat += np.outer(u, u)
    V = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    return beta, beta / se, int(len(np.unique(groups)))


def et_clock(frame):
    """features.tf_context copies meta with .values, which DROPS the tz -- the stored
    bar_open_et is therefore UTC wall time, not ET. Recover the real instants here.
    Returns (utc timestamps, ET timestamps, ET minute-of-day)."""
    ts = pd.to_datetime(frame["bar_open_et"])
    ts_utc = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
    et = ts_utc.dt.tz_convert("America/New_York")
    return ts_utc, et, (et.dt.hour * 60 + et.dt.minute).to_numpy()


def event_mask(et_ts) -> np.ndarray:
    cal = pd.read_csv(CAL)
    ts = pd.to_datetime(cal["date"] + " " + cal["time_et"]).dt.tz_localize(
        "America/New_York", nonexistent="shift_forward", ambiguous="NaT").dropna()
    t = pd.Series(et_ts)
    assert t.dt.tz is not None, "event_mask needs tz-aware ET timestamps"
    tv = t.dt.tz_convert("UTC").astype("int64").to_numpy()
    mask = np.zeros(len(t), dtype=bool)
    for e in ts:
        lo = (e - pd.Timedelta(minutes=EV_BEFORE)).value
        hi = (e + pd.Timedelta(minutes=EV_AFTER)).value
        mask |= (tv >= lo) & (tv <= hi)
    return mask


def main():
    OUT.mkdir(exist_ok=True)
    cache = OUT / f"clock_gate_frame{SUF}.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
        feat_cols = F.feature_columns(frame)
        print(f"loaded cached frame {cache.name}", flush=True)
    else:
        paths = [str(Path(".") / p) for p in SWEEP]
        print("building frame (SWEEP months only) ...", flush=True)
        frame = F.build_frame(paths, instrument="NQ", decision="1min",
                              htf=("5min", "15min", "30min", "60min", "1D"), horizon=HORIZON)
        feat_cols = F.feature_columns(frame)
        good = np.isfinite(frame[feat_cols].to_numpy()).all(axis=1) & (frame["y_range"] > 0)
        frame = frame[good].reset_index(drop=True)
        frame.to_parquet(cache, index=False)

    X = frame[feat_cols].to_numpy(dtype="float64")
    ly = np.log(frame["y_range"].to_numpy(dtype="float64"))
    _, et, minute = et_clock(frame)
    hour = et.dt.hour.to_numpy()
    day = frame["date_et"].astype(str).to_numpy()
    ev = event_mask(et)
    rth = (minute >= 570) & (minute < 960)          # 09:30-16:00 ET
    n = len(frame)
    print(f"  {n:,} bars | {len(feat_cols)} features | {len(np.unique(day))} days | "
          f"event bars {ev.mean():.1%} | RTH {rth.mean():.1%}", flush=True)

    pers_cols = [c for c in ("rv20", "natr", "60min_rv20", "60min_natr")
                 if c in frame.columns]
    P = np.log(np.clip(frame[pers_cols].to_numpy(dtype="float64"), 1e-9, None))

    # rung 3: a NONLINEAR vol-only null -- clock + trailing vol at every timeframe, no
    # trend / range-position / context. If the 42-feature model adds nothing over this,
    # the "pocket" was just vol clustering the linear baseline could not bend to.
    vol_idx = [j for j, c in enumerate(feat_cols)
               if c.endswith("rv20") or c.endswith("natr")]
    print(f"  vol-only null uses {len(vol_idx)} features + clock", flush=True)

    bounds = np.linspace(0, n, N_FOLDS + 1).astype(int)
    nanv = lambda: np.full(n, np.nan)
    clock_hat, pers_hat = nanv(), nanv()
    pred_raw, pred_r0, pred_r1 = nanv(), nanv(), nanv()
    pred_r0_sh, pred_r1_sh = nanv(), nanv()
    pred_volnull, pred_full = nanv(), nanv()
    rng = np.random.RandomState(0)

    for i in range(1, N_FOLDS):
        tr_end = bounds[i] - HORIZON
        te_lo, te_hi = bounds[i], bounds[i + 1]
        if tr_end < 500:
            continue
        tr, te = slice(0, tr_end), slice(te_lo, te_hi)
        curve = clock_curve(minute[tr], ly[tr])
        c_tr, c_te = curve[minute[tr]], curve[minute[te]]
        clock_hat[te] = c_te

        b = ols(np.column_stack([c_tr, P[tr]]), ly[tr])
        p_tr = np.column_stack([np.ones(tr_end), c_tr, P[tr]]) @ b
        pers_hat[te] = np.column_stack([np.ones(te_hi - te_lo), c_te, P[te]]) @ b

        for tgt, out, sh in ((ly[tr], pred_raw, False),
                             (ly[tr] - c_tr, pred_r0, False),
                             (ly[tr] - p_tr, pred_r1, False),
                             (ly[tr] - c_tr, pred_r0_sh, True),
                             (ly[tr] - p_tr, pred_r1_sh, True)):
            yy = rng.permutation(tgt) if sh else tgt
            m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=0)
            m.fit(X[tr], yy)
            out[te] = m.predict(X[te])

        # rung 3: nonlinear vol-only null vs the full context model, both given the clock
        Xv_tr = np.column_stack([X[tr][:, vol_idx], c_tr])
        Xv_te = np.column_stack([X[te][:, vol_idx], c_te])
        Xf_tr = np.column_stack([X[tr], c_tr])
        Xf_te = np.column_stack([X[te], c_te])
        for Xtr_, Xte_, out in ((Xv_tr, Xv_te, pred_volnull), (Xf_tr, Xf_te, pred_full)):
            m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=0)
            m.fit(Xtr_, ly[tr])
            out[te] = m.predict(Xte_)
        print(f"  fold {i}/{N_FOLDS - 1} done (train {tr_end:,} / test {te_hi - te_lo:,})",
              flush=True)

    res0 = ly - clock_hat
    res1 = ly - pers_hat
    rep = {"n_bars": int(n), "n_days": int(len(np.unique(day))),
           "months": "SWEEP 2025-10,2025-11,2026-01,2026-02", "horizon_min": HORIZON,
           "event_window_min": [EV_BEFORE, EV_AFTER],
           "event_bar_share": round(float(ev.mean()), 4)}

    def block(name, mask):
        d = {}
        d["clock_vs_raw_IC"], d["n"] = _ic(clock_hat, ly, mask)
        d["model_raw_vs_raw_IC"], _ = _ic(pred_raw, ly, mask)
        fin = mask & np.isfinite(res0) & np.isfinite(ly)
        d["clock_R2_on_logrange"] = round(float(
            1 - np.nanvar(res0[fin]) / np.nanvar(ly[fin])), 4)
        d["persist_R2_on_logrange"] = round(float(
            1 - np.nanvar(res1[fin]) / np.nanvar(ly[fin])), 4)
        d["POCKET_ic_vs_clock_residual"], _ = _ic(pred_r0, res0, mask)
        d["POCKET_ic_vs_clock_residual_shuffled"], _ = _ic(pred_r0_sh, res0, mask)
        d["POCKET_ic_vs_persist_residual"], _ = _ic(pred_r1, res1, mask)
        d["POCKET_ic_vs_persist_residual_shuffled"], _ = _ic(pred_r1_sh, res1, mask)

        # rung 2 is the one that decides "pocket or not": honest day-level statistics
        m2 = mask & np.isfinite(pred_r1) & np.isfinite(res1)
        if m2.sum() > 1000:
            _, t2, nd2 = cluster_t(pred_r1[m2].reshape(-1, 1), res1[m2], day[m2])
            d["rung2_t_dayclustered"] = round(float(t2[1]), 2)
            per_day = []
            for g in np.unique(day[m2]):
                gm = day[m2] == g
                if gm.sum() >= 60:
                    c = stats.spearmanr(pred_r1[m2][gm], res1[m2][gm]).correlation
                    if np.isfinite(c):
                        per_day.append(c)
            if len(per_day) >= 10:
                pd_arr = np.array(per_day)
                d["rung2_daily_ic_mean"] = round(float(pd_arr.mean()), 4)
                d["rung2_daily_ic_t"] = round(float(pd_arr.mean() /
                                                    (pd_arr.std(ddof=1) / np.sqrt(len(pd_arr)))), 2)
                d["rung2_daily_ic_pos_share"] = round(float((pd_arr > 0).mean()), 3)
                d["rung2_n_days"] = int(len(pd_arr))
            q2 = pd.qcut(pd.Series(pred_r1[m2]), 10, labels=False, duplicates="drop").to_numpy()
            d["rung2_top_decile_vs_baseline_pct"] = round(float(
                (np.exp(np.mean(res1[m2][q2 == np.nanmax(q2)])) - 1) * 100), 1)
            d["rung2_bottom_decile_vs_baseline_pct"] = round(float(
                (np.exp(np.mean(res1[m2][q2 == 0])) - 1) * 100), 1)

        # rung 3: does the 42-feature context model add over the nonlinear vol-only null?
        m3 = mask & np.isfinite(pred_volnull) & np.isfinite(pred_full) & np.isfinite(ly)
        if m3.sum() > 1000:
            d["rung3_volnull_IC"], _ = _ic(pred_volnull, ly, mask)
            d["rung3_full_IC"], _ = _ic(pred_full, ly, mask)
            beta3, t3, nd3 = cluster_t(np.column_stack([pred_volnull[m3], pred_full[m3]]),
                                       ly[m3], day[m3])
            d["rung3_t_full_over_volnull"] = round(float(t3[2]), 2)
            d["rung3_t_volnull"] = round(float(t3[1]), 2)
            # partial IC: both sides orthogonalised against the vol-only null
            A = np.column_stack([np.ones(m3.sum()), pred_volnull[m3]])
            rf = pred_full[m3] - A @ np.linalg.lstsq(A, pred_full[m3], rcond=None)[0]
            rl = ly[m3] - A @ np.linalg.lstsq(A, ly[m3], rcond=None)[0]
            d["rung3_partial_IC"] = round(float(stats.spearmanr(rf, rl).correlation), 4)
            for k in ("rung3_volnull_IC", "rung3_full_IC"):
                d[k] = round(d[k], 4)

        m = mask & np.isfinite(pred_r0) & np.isfinite(res0)
        if m.sum() > 1000:
            beta, t, ndays = cluster_t(np.column_stack([clock_hat[m], pred_raw[m]]),
                                       ly[m], day[m])
            d["encompassing_c_model"] = round(float(beta[2]), 4)
            d["encompassing_t_model_dayclustered"] = round(float(t[2]), 2)
            d["encompassing_t_clock_dayclustered"] = round(float(t[1]), 2)
            d["n_days_cluster"] = ndays
            q = pd.qcut(pd.Series(pred_r0[m]), 10, labels=False, duplicates="drop")
            q = q.to_numpy()
            d["top_decile_range_vs_clock_pct"] = round(float(
                (np.exp(np.mean(res0[m][q == np.nanmax(q)])) - 1) * 100), 1)
            d["bottom_decile_range_vs_clock_pct"] = round(float(
                (np.exp(np.mean(res0[m][q == 0])) - 1) * 100), 1)
        for k in ("clock_vs_raw_IC", "model_raw_vs_raw_IC", "POCKET_ic_vs_clock_residual",
                  "POCKET_ic_vs_clock_residual_shuffled", "POCKET_ic_vs_persist_residual",
                  "POCKET_ic_vs_persist_residual_shuffled"):
            if d.get(k) is not None and np.isfinite(d[k]):
                d[k] = round(d[k], 4)
        rep[name] = d
        print(f"\n[{name}] n={d['n']:,}")
        print(f"  clock alone -> raw range IC {d['clock_vs_raw_IC']:+.3f} "
              f"(clock R2 {d['clock_R2_on_logrange']:.3f}, "
              f"+persistence {d['persist_R2_on_logrange']:.3f})")
        print(f"  model -> raw range IC       {d['model_raw_vs_raw_IC']:+.3f}"
              f"   <- the 0.73-style number")
        print(f"  POCKET vs clock residual    {d['POCKET_ic_vs_clock_residual']:+.3f} "
              f"(shuffled {d['POCKET_ic_vs_clock_residual_shuffled']:+.3f})")
        print(f"  POCKET vs clock+persist res {d['POCKET_ic_vs_persist_residual']:+.3f} "
              f"(shuffled {d['POCKET_ic_vs_persist_residual_shuffled']:+.3f})")
        if "rung2_daily_ic_t" in d:
            print(f"    rung2 day-clustered t {d['rung2_t_dayclustered']:+.2f} | daily IC "
                  f"{d['rung2_daily_ic_mean']:+.3f} t {d['rung2_daily_ic_t']:+.2f} over "
                  f"{d['rung2_n_days']} days ({d['rung2_daily_ic_pos_share']:.0%} positive) | "
                  f"top decile {d['rung2_top_decile_vs_baseline_pct']:+.1f}% vs baseline, "
                  f"bottom {d['rung2_bottom_decile_vs_baseline_pct']:+.1f}%")
        if "rung3_partial_IC" in d:
            print(f"    rung3 vol-only null IC {d['rung3_volnull_IC']:+.3f} vs full "
                  f"{d['rung3_full_IC']:+.3f} | partial IC {d['rung3_partial_IC']:+.3f} | "
                  f"t(full | null, day-clustered) {d['rung3_t_full_over_volnull']:+.2f}")
        if "encompassing_t_model_dayclustered" in d:
            print(f"  encompassing c_model t(day-clustered) "
                  f"{d['encompassing_t_model_dayclustered']:+.2f} over {d['n_days_cluster']} days"
                  f" | top decile {d['top_decile_range_vs_clock_pct']:+.1f}% vs clock, "
                  f"bottom {d['bottom_decile_range_vs_clock_pct']:+.1f}%")

    block("all_hours", np.ones(n, dtype=bool))
    block("rth_ex_event", rth & ~ev)
    block("rth_event_only", rth & ev)
    block("overnight_ex_event", ~rth & ~ev)

    hourly = []
    for h in range(24):
        m = (hour == h) & ~ev
        ic, cnt = _ic(pred_r0, res0, m)
        if cnt > 500:
            hourly.append({"hour_et": int(h), "ic_resid": round(ic, 3), "n": cnt})
    rep["hourly_residual_ic_ex_event"] = hourly
    print("\nresidual IC by ET hour (ex-event): " +
          " ".join(f"{r['hour_et']:02d}:{r['ic_resid']:+.2f}" for r in hourly))

    dump = pd.DataFrame({"day": day, "minute": minute, "hour": hour, "event": ev, "rth": rth,
                         "ly": ly, "clock_hat": clock_hat, "pers_hat": pers_hat,
                         "pred_raw": pred_raw, "pred_r0": pred_r0, "pred_r1": pred_r1,
                         "pred_r0_sh": pred_r0_sh, "pred_r1_sh": pred_r1_sh,
                         "pred_volnull": pred_volnull, "pred_full": pred_full})
    dump.to_parquet(OUT / f"clock_gate_oos{SUF}.parquet", index=False)

    (OUT / f"clock_gate_nq{SUF}.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nwrote {OUT / f'clock_gate_nq{SUF}.json'} and clock_gate_oos.parquet")


if __name__ == "__main__":
    main()
