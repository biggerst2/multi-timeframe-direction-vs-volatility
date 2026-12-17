"""
group_sweep.py -- grouping x barrier-setup sweep inside high-predicted-volume windows, with a
max-statistic permutation null so that noise cannot look like a find.

Design note 2026-09-08: keep sweeping. Design review the same day: barrier target, causal grouping axes,
null = permuted group labels with the max statistic over the whole sweep.

Universe: RTH ex-event bars in the top 20 % (and top 10 %) of the OOS predicted 5-min volume
residual (ltf7 model), SWEEP months, book-joined rows only (one universe for every axis).
Targets (binary, entry at the open of bar t+1+delay, delay 0/1/3, barrier k = 20/40 ticks, cap
15/30 bars): y_up = +k touched before -k; y_cont = touched in the direction of mom5 (continuation).
Grouping axes (all causal at bar t): range position, mom5 tercile, time of day, elapsed run length
of the window, book aggression imbalance tercile, depth depletion tercile, cancel-rate tercile,
post-release decay (30-120 min after a scheduled release), day vol tercile; plus 2-way combos.
Cell statistic: z = (p - 0.5) / day-clustered se; ticks = 2 (p - 0.5) k.
Null: for each of 200 permutations, every axis label vector is shuffled WITHIN DAY (combos rebuilt
from the shuffled axes), every cell recomputed, the max |z| over the whole sweep recorded. A cell is
a find only if its |z| exceeds the null's max-|z| distribution (family-wise p).

Not evidence (sweep months). Writes output/group_sweep_nq_h5.json. Touches no existing file.
"""
from __future__ import annotations

import json
import itertools

import numpy as np
import pandas as pd

from multitf import features as F
from multitf.clock_gate import OUT, HORIZON, CAL, et_clock, event_mask
from multitf.book_gate import load_book, purged_wf
from multitf.target_gate import minute_volume, trailing_block, null_and_residual
from multitf.mde_table import barrier, TICK

assert HORIZON == 5
TFS = ("5min", "15min", "30min", "60min", "1D")
KS, CAPS, DELAYS = (20, 40), (15, 30), (0, 1, 3)
N_PERM = 200
MIN_CELL = 150
SEED = 20260908


def minutes_since_release(et_ts):
    cal = pd.read_csv(CAL)
    rel = pd.to_datetime(cal["date"] + " " + cal["time_et"]).dt.tz_localize(
        "America/New_York", nonexistent="shift_forward", ambiguous="NaT").dropna()
    rel = np.sort(rel.dt.tz_convert("UTC").astype("int64").to_numpy())
    t = pd.Series(et_ts).dt.tz_convert("UTC").astype("int64").to_numpy()
    j = np.searchsorted(rel, t, side="right") - 1
    out = np.full(len(t), np.inf)
    ok = j >= 0
    out[ok] = (t[ok] - rel[j[ok]]) / 60e9
    return out


def terciles(x):
    q1, q2 = np.nanpercentile(x, [33.3, 66.7])
    g = np.where(x <= q1, 0, np.where(x <= q2, 1, 2)).astype(np.int8)
    g[~np.isfinite(x)] = -1
    return g


def cell_stats(y, g, day_i, n_groups):
    """p, day-clustered se, n per group for binary y (NaN allowed). Vectorised with bincount."""
    m = np.isfinite(y) & (g >= 0)
    gg, yy, dd = g[m], y[m], day_i[m]
    n = np.bincount(gg, minlength=n_groups).astype(float)
    s = np.bincount(gg, weights=yy, minlength=n_groups)
    p = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    r = yy - p[gg]
    key = dd * n_groups + gg
    cs = np.bincount(key, weights=r, minlength=(dd.max() + 1) * n_groups)
    cs2 = (cs ** 2).reshape(-1, n_groups).sum(axis=0)
    se = np.where(n > 0, np.sqrt(cs2) / np.maximum(n, 1), np.nan)
    return p, se, n


def main():
    rng = np.random.RandomState(SEED)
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
    open_ = frame["open"].to_numpy(dtype="float64")
    high = frame["high"].to_numpy(dtype="float64")
    low = frame["low"].to_numpy(dtype="float64")
    v = frame["volume"].to_numpy(dtype="float64")
    gap_min = np.diff(frame["_utc"].to_numpy().astype("datetime64[m]").astype("int64"), prepend=0)
    cum = np.cumsum(gap_min > 5)

    fwd_vol = pd.Series(v).rolling(HORIZON).sum().shift(-HORIZON).to_numpy()
    ly = np.log(np.clip(fwd_vol, 1e-9, None))
    ly[~np.isfinite(fwd_vol) | (fwd_vol <= 0)] = np.nan
    resid = ly - null_and_residual(trailing_block(v), ly, minute)
    keep = rth & ~ev & np.isfinite(resid)
    Xl = frame[ltf_cols].to_numpy(dtype="float64")[keep]
    pv_k, _ = purged_wf(Xl, resid[keep], minute=minute[keep])
    idx_k = np.where(keep)[0]
    fin = np.isfinite(pv_k)
    idx, pv = idx_k[fin], pv_k[fin]

    # elapsed run length of "in window" (top 20 %) up to and including bar t, causal
    thr20, thr10 = np.nanpercentile(pv, 80), np.nanpercentile(pv, 90)
    inwin = pv >= thr20
    run = np.zeros(len(idx), dtype=int)
    for i in range(len(idx)):
        if inwin[i]:
            prev = i - 1
            contiguous = prev >= 0 and idx[i] - idx[prev] == 1 and cum[idx[i]] == cum[idx[prev]]
            run[i] = run[prev] + 1 if contiguous and inwin[prev] else 1

    # book join
    bar_close_utc = (ts_utc + pd.Timedelta(minutes=1)).to_numpy()[idx]
    d = pd.DataFrame({"bar_close_utc": bar_close_utc, "row": np.arange(len(idx))})
    book = load_book(enrich=False)
    merged = pd.merge_asof(d.sort_values("bar_close_utc"), book, left_on="bar_close_utc",
                           right_on="book_ts", direction="backward", tolerance=pd.Timedelta("90s"))
    merged = merged.sort_values("row").reset_index(drop=True)
    hasbook = merged["book_ts"].notna().to_numpy()

    # targets for every (delay, k, cap)
    targets = {}
    for dl, k, cap in itertools.product(DELAYS, KS, CAPS):
        targets[(dl, k, cap)] = barrier(open_, high, low, cum, np.minimum(idx + dl, n0 - 1), k, cap)
    mom5 = frame["mom5"].to_numpy(dtype="float64")[idx]
    rngpos = frame["rngpos"].to_numpy(dtype="float64")[idx]
    since = minutes_since_release(et)[idx]
    dayvol = frame["1D_rv20"].to_numpy(dtype="float64")[idx]
    min_t = minute[idx]
    aggr = (merged["aggressive_buy_ratio"] - merged["aggressive_sell_ratio"]).to_numpy(dtype="float64")
    depl = merged["depth_depletion_rate"].to_numpy(dtype="float64")
    canc = merged["cancel_rate_60s"].to_numpy(dtype="float64")
    persist = merged["aggression_persistence"].to_numpy(dtype="float64")

    axes_all = {
        "rngpos": (np.where(rngpos <= 0.15, 0, np.where(rngpos >= 0.85, 2, 1)).astype(np.int8),
                   ["bottom", "mid", "top"]),
        "mom5": (terciles(mom5), ["down", "flat", "up"]),
        "tod": (np.where(min_t < 630, 0, np.where(min_t >= 900, 2, 1)).astype(np.int8),
                ["09:30-10:30", "10:30-15:00", "15:00-16:00"]),
        "run": (np.where(run <= 1, 0, np.where(run <= 3, 1, 2)).astype(np.int8),
                ["first bar", "run 2-3", "run >=4"]),
        "aggr": (terciles(aggr), ["sell-heavy", "balanced", "buy-heavy"]),
        "deplete": (terciles(depl), ["low", "mid", "high"]),
        "cancel": (terciles(canc), ["low", "mid", "high"]),
        "persist": (terciles(persist), ["low", "mid", "high"]),
        "postrel": (np.where((since > 30) & (since <= 120), 1, 0).astype(np.int8),
                    ["no release", "30-120 min after release"]),
        "dayvol": (terciles(dayvol), ["low", "mid", "high"]),
    }
    combos = [("rngpos", "aggr"), ("mom5", "aggr"), ("rngpos", "tod"), ("mom5", "deplete"),
              ("rngpos", "persist"), ("run", "aggr"), ("tod", "aggr"), ("mom5", "persist")]

    day_all = day[idx]
    rep = {"months": "SWEEP 2025-10,2025-11,2026-01,2026-02", "n_perm": N_PERM, "universes": {}}
    for uname, umask in (("TOP20", inwin & hasbook), ("TOP10", (pv >= thr10) & hasbook)):
        u = np.where(umask)[0]
        day_u = day_all[u]
        day_i = pd.factorize(day_u)[0]
        n_days = int(day_i.max() + 1)
        axes = {a: (g[u], names) for a, (g, names) in axes_all.items()}
        tg = {key: y[u] for key, y in targets.items()}
        m5 = mom5[u]

        def build_cells(axes_):
            """List of (axis name, label vector, n_groups, group names)."""
            cells = [(a, g, len(names), names) for a, (g, names) in axes_.items()]
            for a, b in combos:
                ga, na = axes_[a]; gb, nb = axes_[b]
                g = np.where((ga >= 0) & (gb >= 0), ga * len(nb) + gb, -1).astype(np.int16)
                cells.append((f"{a}x{b}", g, len(na) * len(nb),
                              [f"{x}|{y_}" for x in na for y_ in nb]))
            return cells

        def sweep(axes_, record):
            zmax = 0.0
            rows = []
            for (dl, k, cap), y in tg.items():
                variants = {"up": y}
                yc = np.where(m5 > 0, y, np.where(m5 < 0, 1 - y, np.nan))
                variants["cont"] = yc
                for tname, yy in variants.items():
                    for aname, g, ng, names in build_cells(axes_):
                        p, se, n = cell_stats(yy, g, day_i, ng)
                        ok = (n >= MIN_CELL) & (se > 0)
                        z = np.where(ok, (p - 0.5) / np.where(se > 0, se, np.nan), np.nan)
                        if ok.any():
                            zmax = max(zmax, float(np.nanmax(np.abs(z))))
                        if record:
                            for gi in np.where(ok)[0]:
                                rows.append({"delay": dl, "k": k, "cap": cap, "target": tname,
                                             "axis": aname, "group": names[gi], "n": int(n[gi]),
                                             "p": round(float(p[gi]), 4), "se": round(float(se[gi]), 4),
                                             "z": round(float(z[gi]), 2),
                                             "ticks": round(float(2 * (p[gi] - 0.5) * k), 2)})
            return zmax, rows

        zmax_obs, rows = sweep(axes, record=True)
        print(f"\n[{uname}] {len(u):,} bars, {n_days} days, {len(rows):,} cells | observed max |z| "
              f"{zmax_obs:.2f}", flush=True)
        null = np.empty(N_PERM)
        for pi in range(N_PERM):
            perm_axes = {}
            order = np.arange(len(u))
            # shuffle within day: permute positions inside each day block
            for dval in range(n_days):
                pos = np.where(day_i == dval)[0]
                order[pos] = rng.permutation(pos)
            for a, (g, names) in axes.items():
                perm_axes[a] = (g[order], names)
            null[pi], _ = sweep(perm_axes, record=False)
            if pi % 50 == 49:
                print(f"  perm {pi + 1}/{N_PERM}: null max|z| so far median {np.median(null[:pi + 1]):.2f} "
                      f"95% {np.percentile(null[:pi + 1], 95):.2f}", flush=True)
        fwer_p = float((null >= zmax_obs).mean())
        rows.sort(key=lambda r: -abs(r["z"]))
        top = rows[:15]
        for r in top:
            r["fwer_p"] = round(float((null >= abs(r["z"])).mean()), 3)
        print(f"  null max|z|: median {np.median(null):.2f}, 95 % {np.percentile(null, 95):.2f}, "
              f"max {null.max():.2f} | observed {zmax_obs:.2f} -> family-wise p = {fwer_p:.3f}")
        for r in top:
            print(f"    z {r['z']:+5.2f} fwer_p {r['fwer_p']:.3f} | {r['target']:4s} d{r['delay']} k{r['k']} "
                  f"cap{r['cap']} | {r['axis']:16s} {r['group']:28s} n {r['n']:5d} p {r['p']:.3f} "
                  f"({r['ticks']:+.1f} tk)")
        rep["universes"][uname] = {"n_bars": int(len(u)), "n_days": n_days, "n_cells": len(rows),
                                   "zmax_observed": round(zmax_obs, 3), "fwer_p": fwer_p,
                                   "null_max_z": {"median": round(float(np.median(null)), 3),
                                                  "p95": round(float(np.percentile(null, 95)), 3),
                                                  "max": round(float(null.max()), 3)},
                                   "top15": top}
    (OUT / "group_sweep_nq_h5.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nwrote {OUT / 'group_sweep_nq_h5.json'}")


if __name__ == "__main__":
    main()
