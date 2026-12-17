"""
book_gate.py -- rung 4: did the BOOK know about the unexplained range in advance?

clock_gate.py showed that the reaction head's IC +0.73 is almost entirely the clock plus
trailing volatility: a nonlinear clock+vol null alone reaches IC +0.76 on the same bars.
What is left is the interesting part -- windows that are big without the calendar or the
recent vol level explaining them.

This script asks whether the order book saw those windows coming. Target is the OOS
residual of the nonlinear vol-only null (log forward 30-min range minus null prediction,
from multitf/output/clock_gate_oos.parquet). Predictors are the 30 causally audited MBO
features (nq_mbo_features/output/mbo_features_YYYYMMDD.parquet, 1 Hz, RTH), as-of joined
on the DECISION bar's close (bar_open + 60s) so nothing from the target window leaks in.

Scheduled macro releases are excluded (same window as clock_gate: [-60min, +30min]).
Split: SWEEP months only (2025-10, 2025-11, 2026-01, 2026-02).

Writes output/book_gate_nq.json. Touches no existing file.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb

from multitf import features as F
from multitf.clock_gate import (OUT, SUF, LGB_PARAMS, HORIZON, N_FOLDS, cluster_t,
                                clock_curve, et_clock, event_mask, _ic)

FEATDIR = Path(r"nq_mbo_features\output")
SWEEP_PREFIX = ("202510", "202511", "202601", "202602")
RAW = ['cancel_rate_10s', 'cancel_rate_60s', 'fleeting_ratio_10s', 'fleeting_ratio_60s',
       'median_lifetime_bid', 'median_lifetime_ask', 'lifetime_asymmetry',
       'order_to_trade_ratio', 'modification_rate', 'fill_rate',
       'mean_modifications_per_order', 'iceberg_refill_count_bid',
       'iceberg_refill_count_ask', 'iceberg_asymmetry', 'iceberg_volume_fraction',
       'absorption_ratio', 'large_cancel_ratio', 'deep_cancel_ratio',
       'cancel_cluster_score', 'depth_flash_count', 'vpin_mbo', 'aggressive_buy_ratio',
       'aggressive_sell_ratio', 'aggression_persistence', 'large_trade_fraction',
       'quote_refresh_rate', 'quote_refresh_rate_change', 'spread_widening_velocity',
       'depth_depletion_rate', 'bbo_presence_ratio']


def load_book(enrich: bool = True) -> pd.DataFrame:
    """1 Hz MBO bank, optionally enriched with causal within-day derivations.

    Per raw feature x (all strictly backward-looking, so a row at second s uses only
    data up to s -- the bank itself is causally audited):
      x          level at the decision second
      x_d60      x - mean(x, last 60s)            setup forming, fast
      x_d300     mean(x,60s) - mean(x,300s)       setup forming, slow
      x_s60      std(x, last 60s)                 book instability
      x_z        (x - expanding day mean)/std     unusual vs THIS day's own norm

    Only rows on a minute boundary survive (the decision grid), so the wide frame stays
    small; the rolling windows are computed on the full 1 Hz stream first.
    """
    files = [f for f in sorted(glob.glob(str(FEATDIR / "mbo_features_*.parquet")))
             if os.path.basename(f).replace("mbo_features_", "")[:6] in SWEEP_PREFIX]
    print(f"book days in SWEEP months: {len(files)}", flush=True)
    out = []
    for f in files:
        d = pd.read_parquet(f).sort_values("timestamp_ns").reset_index(drop=True)
        d["book_ts"] = pd.to_datetime(d["timestamp_ns"], utc=True)
        if not enrich:
            out.append(d[["book_ts"] + RAW])
            continue
        x = d[RAW].astype("float64")
        m60 = x.rolling(60, min_periods=20).mean()
        m300 = x.rolling(300, min_periods=60).mean()
        s60 = x.rolling(60, min_periods=20).std()
        em = x.expanding(min_periods=120).mean()
        es = x.expanding(min_periods=120).std()
        parts = {"": x, "_d60": x - m60, "_d300": m60 - m300, "_s60": s60,
                 "_z": (x - em) / es.replace(0, np.nan)}
        wide = pd.concat([p.add_suffix(sfx) for sfx, p in parts.items()], axis=1)
        wide["book_ts"] = d["book_ts"].values
        out.append(wide[wide["book_ts"].dt.second == 0].reset_index(drop=True))
    df = pd.concat(out, ignore_index=True).sort_values("book_ts").reset_index(drop=True)
    df["book_ts"] = pd.to_datetime(df["book_ts"], utc=True)
    for c in df.columns:
        if c != "book_ts":
            df[c] = df[c].astype("float32")
    print(f"  book frame {df.shape[0]:,} x {df.shape[1] - 1} "
          f"({'enriched' if enrich else 'levels only'})", flush=True)
    return df


FAMILIES = {"level": [""], "traj only": ["_d60", "_d300"], "dayz only": ["_z"],
            "level+traj": ["", "_d60", "_d300"],
            "level+traj+instab": ["", "_d60", "_d300", "_s60"],
            "ALL(+dayz)": ["", "_d60", "_d300", "_s60", "_z"]}


def purged_wf(X, y, minute=None, n_folds=N_FOLDS, purge=HORIZON, shuffle=False, seed=0):
    """Expanding purged walk-forward. If `minute` is given the target is de-clocked per
    fold (its own time-of-day mean, estimated on train rows only) -- the null model's
    leftover diurnal shape would otherwise hand every feature-driven model a within-day
    correlation for free. Returns (oos predictions, de-clocked target)."""
    n = len(X)
    bounds = np.linspace(0, n, n_folds + 1).astype(int)
    oos, ycorr = np.full(n, np.nan), np.full(n, np.nan)
    rng = np.random.RandomState(seed)
    for i in range(1, n_folds):
        tr_end, te_lo, te_hi = bounds[i] - purge, bounds[i], bounds[i + 1]
        if tr_end < 500:
            continue
        ytr_full, yte_full = y[:tr_end].copy(), y[te_lo:te_hi].copy()
        if minute is not None:
            curve = clock_curve(minute[:tr_end][np.isfinite(ytr_full)],
                                ytr_full[np.isfinite(ytr_full)])
            ytr_full = ytr_full - curve[minute[:tr_end]]
            yte_full = yte_full - curve[minute[te_lo:te_hi]]
        ycorr[te_lo:te_hi] = yte_full
        ok = np.isfinite(ytr_full)            # LightGBM handles NaN features natively;
        Xtr, ytr = X[:tr_end][ok], ytr_full[ok]   # dropping rows would bias the sample
        if len(ytr) < 500:
            continue
        if shuffle:
            ytr = rng.permutation(ytr)
        m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed)
        m.fit(Xtr, ytr)
        oos[te_lo:te_hi] = m.predict(X[te_lo:te_hi])
    return oos, ycorr


def report(tag, pred, y, day, rep, extra=None):
    m = np.isfinite(pred) & np.isfinite(y)
    ic, n = _ic(pred, y, m)
    d = {"ic": round(float(ic), 4), "n": n}
    if m.sum() > 1000:
        _, t, nd = cluster_t(pred[m].reshape(-1, 1), y[m], day[m])
        d["t_dayclustered"] = round(float(t[1]), 2)
        per_day = []
        for g in np.unique(day[m]):
            gm = day[m] == g
            if gm.sum() >= 60:
                c = stats.spearmanr(pred[m][gm], y[m][gm]).correlation
                if np.isfinite(c):
                    per_day.append(c)
        if len(per_day) >= 10:
            a = np.array(per_day)
            d["daily_ic_mean"] = round(float(a.mean()), 4)
            d["daily_ic_t"] = round(float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a)))), 2)
            d["daily_ic_pos_share"] = round(float((a > 0).mean()), 3)
            d["n_days"] = len(a)
        q = pd.qcut(pd.Series(pred[m]), 10, labels=False, duplicates="drop").to_numpy()
        d["top_decile_vs_null_pct"] = round(float(
            (np.exp(np.mean(y[m][q == np.nanmax(q)])) - 1) * 100), 1)
        d["bottom_decile_vs_null_pct"] = round(float(
            (np.exp(np.mean(y[m][q == 0])) - 1) * 100), 1)
    if extra:
        d.update(extra)
    rep[tag] = d
    line = f"  {tag:22s} IC {d['ic']:+.4f}  n={d['n']:,}"
    if "t_dayclustered" in d:
        line += (f" | t(day) {d['t_dayclustered']:+.2f} | daily IC {d['daily_ic_mean']:+.3f}"
                 f" t {d['daily_ic_t']:+.2f} over {d['n_days']}d"
                 f" ({d['daily_ic_pos_share']:.0%} pos) | deciles "
                 f"{d['top_decile_vs_null_pct']:+.1f}% / {d['bottom_decile_vs_null_pct']:+.1f}%")
    print(line, flush=True)
    return d


def main():
    frame = pd.read_parquet(OUT / f"clock_gate_frame{SUF}.parquet")
    oos = pd.read_parquet(OUT / f"clock_gate_oos{SUF}.parquet")
    assert len(frame) == len(oos), "frame/oos dump out of sync -- rerun clock_gate"
    price_cols = F.feature_columns(frame)

    ts_utc, et, minute_et = et_clock(frame)
    bar_close_utc = ts_utc + pd.Timedelta(minutes=1)   # decision bar closes 1 min later
    ev = event_mask(et)
    keep = oos["rth"].to_numpy() & ~ev & np.isfinite(oos["pred_volnull"].to_numpy())
    df = pd.DataFrame({
        "bar_close_utc": bar_close_utc[keep].to_numpy(),
        "day": oos["day"].to_numpy()[keep],
        "resid": (oos["ly"].to_numpy() - oos["pred_volnull"].to_numpy())[keep],
    }).reset_index(drop=True)
    Xp = frame[price_cols].to_numpy(dtype="float64")[keep]
    print(f"decision bars (RTH, ex-event, OOS): {len(df):,} over "
          f"{df['day'].nunique()} days", flush=True)

    book = load_book(enrich=True)
    merged = pd.merge_asof(df.sort_values("bar_close_utc"), book,
                           left_on="bar_close_utc", right_on="book_ts",
                           direction="backward", tolerance=pd.Timedelta("90s"))
    ok = merged["book_ts"].notna().to_numpy()
    lag = (merged["bar_close_utc"] - merged["book_ts"]).dt.total_seconds()
    print(f"book joined on {ok.mean():.1%} of bars | as-of lag median "
          f"{lag[ok].median():.0f}s max {lag[ok].max():.0f}s (0 = same second, never future)",
          flush=True)

    merged, Xp = merged[ok].reset_index(drop=True), Xp[ok]
    dead = [c for c in merged.columns if c not in ("bar_close_utc", "day", "resid", "book_ts")
            and not np.isfinite(merged[c].to_numpy(dtype="float64")).any()]
    if dead:
        print(f"  dropping {len(dead)} all-NaN book columns: {dead[:4]}{' ...' if len(dead) > 4 else ''}")
        merged = merged.drop(columns=dead)
    y = merged["resid"].to_numpy(dtype="float64")
    day = merged["day"].to_numpy()

    rep = {"n_bars": int(len(merged)), "n_days": int(merged["day"].nunique()),
           "months": "SWEEP 2025-10,2025-11,2026-01,2026-02", "horizon_min": HORIZON,
           "target": f"log fwd {HORIZON}min range MINUS nonlinear clock+vol null (OOS)",
           "filters": "RTH, scheduled macro windows excluded, target de-clocked per fold"}
    print(f"\nTARGET = {HORIZON}-min range the clock and trailing vol could NOT explain")
    print("  (daily IC = within-day ranking skill; pooled IC also carries day-level level)")

    _et = pd.to_datetime(merged["bar_close_utc"]).dt.tz_convert("America/New_York")
    minute = (_et.dt.hour * 60 + _et.dt.minute).to_numpy()

    def run(tag, X, shuffle=False):
        pred, ycorr = purged_wf(X, y, minute=minute, shuffle=shuffle)
        d = report(tag, pred, ycorr, day, rep, extra={"n_features": X.shape[1]})
        return d, pred, ycorr

    best_tag, best_t, Xb_best = None, -9e9, None
    for fam, sfx in FAMILIES.items():
        cols = [c + s_ for s_ in sfx for c in RAW if (c + s_) in merged.columns]
        Xb = merged[cols].to_numpy(dtype="float64")
        d, _, _ = run(f"book:{fam}", Xb)
        if d.get("daily_ic_t", -9e9) > best_t:
            best_tag, best_t, Xb_best = fam, d.get("daily_ic_t", -9e9), Xb
    print(f"  -> best book family by within-day t: {best_tag}")
    rep["best_book_family"] = best_tag

    Xc = np.column_stack([Xb_best, Xp])
    print()
    print("  each model against its OWN shuffled-target control:")
    _, pb, ycorr = run("book_BEST", Xb_best)
    run("book_BEST_SHUFFLED", Xb_best, shuffle=True)
    _, pp, _ = run("price_only", Xp)
    run("price_only_SHUFFLED", Xp, shuffle=True)
    run("book+price", Xc)
    run("book+price_SHUFFLED", Xc, shuffle=True)

    m = np.isfinite(pb) & np.isfinite(pp) & np.isfinite(ycorr)
    if m.sum() > 1000:
        _, t, nd = cluster_t(np.column_stack([pp[m], pb[m]]), ycorr[m], day[m])
        rep["encompassing_book_over_price"] = {
            "t_book_given_price": round(float(t[2]), 2),
            "t_price_given_book": round(float(t[1]), 2), "n_days": nd}
        print(f"  encompassing on de-clocked residual: t(book | price) {t[2]:+.2f}, "
              f"t(price | book) {t[1]:+.2f} over {nd} days")

    (OUT / f"book_gate_nq{SUF}.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nwrote {OUT / f'book_gate_nq{SUF}.json'}")


if __name__ == "__main__":
    main()
