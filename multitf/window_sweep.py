"""
window_sweep.py -- windows of HIGH PREDICTED VOLUME, then a direction sweep inside them.

Design note 2026-09-08: find windows of high predicted volume, then sweep them.

Step 1 (the window finder, from family_gate): OOS prediction of the de-clocked residual of
log forward 5-min volume after the clock + trailing-volume null, from the seven 1-min features
(ltf). Top decile of that prediction = WINDOW; bottom decile and all bars = controls.

Step 2 (the sweep, SWEEP months only, not evidence): inside each window set, does anything
predict the SIGN of the forward return at 5 / 15 / 30 min? Predictor sets: price (42), ltf (7),
book levels (30 MBO), book enriched (150), book+price. Two training modes: trained on all RTH
ex-event bars and scored in the window, or trained on window bars only. Every model has its
own shuffled-target control. Unit: within-day daily Spearman IC over days (>= 20 window bars
per day) + pooled IC + day-clustered t. Anchors without a model: window drift in ticks, and
reversal/continuation after a fall (mom5 < 0) or from the range bottom (rngpos <= 0.15).

Writes output/window_sweep_nq_h5.json. Touches no existing file.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from multitf import features as F
from multitf.clock_gate import OUT, HORIZON, et_clock, event_mask, cluster_t
from multitf.book_gate import RAW, load_book, purged_wf
from multitf.target_gate import minute_volume, trailing_block, null_and_residual

assert HORIZON == 5, "run with CG_HORIZON=5 (the window finder is the H=5 volume model)"
TICK = 0.25
DIR_H = (5, 15, 30)
TFS = ("5min", "15min", "30min", "60min", "1D")
MIN_BARS_DAY = 20


def daily_ic(pred, y, day, min_bars=MIN_BARS_DAY):
    m = np.isfinite(pred) & np.isfinite(y)
    out = []
    for g in np.unique(day[m]):
        gm = (day == g) & m
        if gm.sum() >= min_bars:
            c = stats.spearmanr(pred[gm], y[gm]).correlation
            if np.isfinite(c):
                out.append(c)
    a = np.array(out)
    if len(a) < 8:
        return {"daily_ic": float("nan"), "daily_t": float("nan"), "n_days": int(len(a))}
    return {"daily_ic": round(float(a.mean()), 4),
            "daily_t": round(float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))), 2),
            "pos_share": round(float((a > 0).mean()), 3), "n_days": int(len(a))}


def score(pred, y, day):
    m = np.isfinite(pred) & np.isfinite(y)
    d = {"n": int(m.sum())}
    if m.sum() < 200:
        return d
    d["pooled_ic"] = round(float(stats.spearmanr(pred[m], y[m]).correlation), 4)
    _, t, _ = cluster_t(pred[m].reshape(-1, 1), y[m], day[m])
    d["t_day"] = round(float(t[1]), 2)
    d.update(daily_ic(pred, y, day))
    return d


def anchor(y_ticks, cond, day, label):
    """Mean signed forward return in ticks where cond holds, day-clustered t."""
    m = np.isfinite(y_ticks) & cond
    if m.sum() < 100:
        return {label: {"n": int(m.sum())}}
    _, t, nd = cluster_t(np.zeros((m.sum(), 0)), y_ticks[m], day[m])
    return {label: {"mean_ticks": round(float(y_ticks[m].mean()), 3), "t_day": round(float(t[0]), 2),
                    "n": int(m.sum()), "n_days": nd}}


def main():
    frame = pd.read_parquet(OUT / "clock_gate_frame_h5.parquet")
    price_cols = F.feature_columns(frame)
    ltf_cols = [c for c in price_cols if not c.startswith(TFS)]
    ts_utc, et, minute = et_clock(frame)
    frame["_utc"] = ts_utc.dt.tz_localize(None).to_numpy()
    n0 = len(frame)
    frame = frame.merge(minute_volume(), on="_utc", how="left")
    assert len(frame) == n0
    day = frame["date_et"].astype(str).to_numpy()
    ev = event_mask(et)
    rth = (minute >= 570) & (minute < 960)
    close = frame["close"].to_numpy(dtype="float64")
    logc = np.log(close)
    v = frame["volume"].to_numpy(dtype="float64")
    gap_min = np.diff(frame["_utc"].to_numpy().astype("datetime64[m]").astype("int64"),
                      prepend=0)

    # ---- step 1: the window finder (volume residual, ltf model, OOS) ----
    fwd_vol = pd.Series(v).rolling(HORIZON).sum().shift(-HORIZON).to_numpy()
    ly = np.log(np.clip(fwd_vol, 1e-9, None))
    ly[~np.isfinite(fwd_vol) | (fwd_vol <= 0)] = np.nan
    resid = ly - null_and_residual(trailing_block(v), ly, minute)
    keep = rth & ~ev & np.isfinite(resid)
    Xl = frame[ltf_cols].to_numpy(dtype="float64")[keep]
    pred_vol, _ = purged_wf(Xl, resid[keep], minute=minute[keep])
    print(f"window finder: {keep.sum():,} RTH ex-event bars, OOS predictions on "
          f"{np.isfinite(pred_vol).sum():,}", flush=True)

    # ---- direction targets on the kept rows ----
    idx = np.where(keep)[0]
    cum = np.cumsum(gap_min > 5)
    ydir, yticks = {}, {}
    for H in DIR_H:
        end = idx + H
        ok = end < n0
        ok &= cum[np.minimum(end, n0 - 1)] == cum[idx]     # no session gap inside the window
        yy = np.full(len(idx), np.nan)
        yt = np.full(len(idx), np.nan)
        yy[ok] = logc[end[ok]] - logc[idx[ok]]
        yt[ok] = (close[end[ok]] - close[idx[ok]]) / TICK
        ydir[H], yticks[H] = yy, yt

    # ---- book join ----
    bar_close_utc = (ts_utc + pd.Timedelta(minutes=1))[keep].to_numpy()
    d = pd.DataFrame({"bar_close_utc": bar_close_utc, "row": np.arange(len(idx))})
    book = load_book(enrich=True)
    merged = pd.merge_asof(d.sort_values("bar_close_utc"), book, left_on="bar_close_utc",
                           right_on="book_ts", direction="backward", tolerance=pd.Timedelta("90s"))
    merged = merged.sort_values("row").reset_index(drop=True)
    sel = merged["book_ts"].notna().to_numpy() & np.isfinite(pred_vol)
    print(f"book joined + OOS window prediction on {sel.mean():.1%} of bars", flush=True)
    bl_cols = [c for c in RAW if c in merged.columns]
    ba_cols = [c for c in merged.columns if c not in ("bar_close_utc", "row", "book_ts")
               and np.isfinite(merged[c].to_numpy(dtype="float64")).any()]
    Xsets = {"price42": frame[price_cols].to_numpy(dtype="float64")[keep][sel],
             "ltf7": Xl[sel],
             "book_lvl30": merged[bl_cols].to_numpy(dtype="float64")[sel],
             "book_all": merged[ba_cols].to_numpy(dtype="float64")[sel]}
    Xsets["book+price"] = np.column_stack([Xsets["book_lvl30"], Xsets["price42"]])
    pv, dd, mm = pred_vol[sel], day[keep][sel], minute[keep][sel]
    mom5 = frame["mom5"].to_numpy(dtype="float64")[keep][sel]
    rngpos = frame["rngpos"].to_numpy(dtype="float64")[keep][sel]
    q90, q10 = np.nanpercentile(pv, 90), np.nanpercentile(pv, 10)
    windows = {"TOP10_predvol": pv >= q90, "BOT10_predvol": pv <= q10,
               "ALL": np.ones(len(pv), bool)}
    rep = {"months": "SWEEP 2025-10,2025-11,2026-01,2026-02",
           "window_finder": "ltf7 -> de-clocked log fwd 5-min volume residual (OOS)",
           "n_bars": int(sel.sum()), "n_days": int(len(np.unique(dd))),
           "window_sizes": {k: int(w.sum()) for k, w in windows.items()},
           "predictor_sets": {k: X.shape[1] for k, X in Xsets.items()}, "sweep_multiplicity": 0}

    for H in DIR_H:
        y, yt = ydir[H][sel], yticks[H][sel]
        rep[f"H{H}"] = {}
        print(f"\n=== DIRECTION H={H} min (signed fwd return; daily IC = within-day, "
              f">= {MIN_BARS_DAY} bars/day) ===", flush=True)
        for wname, w in windows.items():
            a = {}
            a.update(anchor(yt, w, dd, "drift"))
            a.update(anchor(yt, w & (mom5 < 0), dd, "after_fall(mom5<0)"))
            a.update(anchor(yt, w & (mom5 > 0), dd, "after_rise(mom5>0)"))
            a.update(anchor(yt, w & (rngpos <= 0.15), dd, "at_range_bottom"))
            a.update(anchor(yt, w & (rngpos >= 0.85), dd, "at_range_top"))
            absr = float(np.nanmean(np.abs(yt[w & np.isfinite(yt)])))
            a["mean_abs_move_ticks"] = round(absr, 2)
            rep[f"H{H}"][f"anchors:{wname}"] = a
            print(f"  [{wname:14s}] |move| {absr:5.1f} tk | " + " | ".join(
                f"{k} {v_.get('mean_ticks', float('nan')):+.2f}tk t{v_.get('t_day', float('nan')):+.1f}"
                for k, v_ in a.items() if isinstance(v_, dict)), flush=True)
        for mode in ("train_all", "train_window"):
            for xname, X in Xsets.items():
                for shuffle in (False, True):
                    tag = f"{mode}:{xname}{'_SHUFFLED' if shuffle else ''}"
                    if mode == "train_all":
                        pred, ycorr = purged_wf(X, y, minute=mm, shuffle=shuffle)
                        res = {wn: score(pred[w], ycorr[w], dd[w]) for wn, w in windows.items()}
                    else:
                        res = {}
                        for wn in ("TOP10_predvol", "BOT10_predvol"):
                            w = windows[wn]
                            p_, y_ = purged_wf(X[w], y[w], minute=mm[w], shuffle=shuffle)
                            res[wn] = score(p_, y_, dd[w])
                    rep[f"H{H}"][tag] = res
                    rep["sweep_multiplicity"] += 0 if shuffle else len(res)
                    print(f"  {tag:34s} " + " | ".join(
                        f"{wn[:5]} IC {r.get('pooled_ic', float('nan')):+.3f} "
                        f"d{r.get('daily_ic', float('nan')):+.3f} t{r.get('daily_t', float('nan')):+.1f}"
                        for wn, r in res.items()), flush=True)

    (OUT / "window_sweep_nq_h5.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nsweep multiplicity (model x window cells, shuffles excluded): "
          f"{rep['sweep_multiplicity']}")
    print(f"wrote {OUT / 'window_sweep_nq_h5.json'}")


if __name__ == "__main__":
    main()
