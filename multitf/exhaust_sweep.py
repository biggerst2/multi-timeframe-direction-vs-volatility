"""
exhaust_sweep.py -- INTRA-EPISODE grammar inside high-predicted-volume windows: liquidation take /
continuation ride, judged with a max-statistic permutation null.

group_sweep.py (0 of 2,988 cells) conditioned on the state AT the window's first bar. This script
conditions on what has happened INSIDE the episode so far -- the representation a "liquidation take"
or a "continuation ride" actually needs.

Episode: a causal run of consecutive RTH ex-event bars whose OOS predicted 5-min volume residual is
in the top 20 %. Decision bars: every bar t with at least one elapsed bar in the episode (run >= 2).
Intra-episode state at t (all causal):
  move      signed move since the episode's first tradable open (open of start+1) to close t, ticks;
            axis = |move| tercile; direction used to orient the targets
  accel     |last 1-min return| / mean |return| of the 3 bars before -> tercile (accelerating / fading)
  elapsed   bars since the episode started: 2-3 / 4-6 / >= 7
  persist   book aggression_persistence at t minus at episode start -> tercile (exhaustion)
  align     book aggression imbalance sign vs move sign: against / neutral / with
  deplete   depth_depletion_rate at t minus at start -> tercile
  delivered realised 1-min range sum since start / episode-start predicted residual -> tercile
Targets (binary, entry at the open of t+1, barrier k = 20/40 ticks, cap 15/30 bars):
  y_rev  = barrier AGAINST the move touched first (liquidation take / reversion)
  y_cont = barrier WITH the move touched first (continuation ride)   [= 1 - y_rev on resolved bars]
So one target per (k, cap) suffices; a cell's sign says reversion (p_rev > 0.5) or continuation.
Cell statistic: z = (p_rev - 0.5) / day-clustered se. Null: 200 within-day permutations of every
axis label vector, max |z| over the whole sweep.

Not evidence (sweep months). Writes output/exhaust_sweep_nq_h5.json. Touches no existing file.
"""
from __future__ import annotations

import json
import itertools

import numpy as np
import pandas as pd

from multitf import features as F
from multitf.clock_gate import OUT, HORIZON, et_clock, event_mask
from multitf.book_gate import load_book, purged_wf
from multitf.target_gate import minute_volume, trailing_block, null_and_residual
from multitf.mde_table import barrier, TICK
from multitf.group_sweep import terciles, cell_stats

assert HORIZON == 5
TFS = ("5min", "15min", "30min", "60min", "1D")
KS, CAPS = (20, 40), (15, 30)
N_PERM = 200
MIN_CELL = 120
SEED = 20260909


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
    close = frame["close"].to_numpy(dtype="float64")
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

    # episodes (causal run counter) and the episode start index per bar
    inwin = pv >= np.nanpercentile(pv, 80)
    run = np.zeros(len(idx), dtype=int)
    start = np.full(len(idx), -1)
    for i in range(len(idx)):
        if inwin[i]:
            prev = i - 1
            contiguous = prev >= 0 and idx[i] - idx[prev] == 1 and cum[idx[i]] == cum[idx[prev]]
            if contiguous and inwin[prev]:
                run[i], start[i] = run[prev] + 1, start[prev]
            else:
                run[i], start[i] = 1, i
    dec = np.where(run >= 2)[0]
    print(f"episodes: {int((run == 1).sum()):,} starts, {len(dec):,} decision bars with run >= 2 "
          f"(max run {run.max()})", flush=True)

    # book join on all OOS bars (levels), then read at t and at the episode start
    bar_close_utc = (ts_utc + pd.Timedelta(minutes=1)).to_numpy()[idx]
    d = pd.DataFrame({"bar_close_utc": bar_close_utc, "row": np.arange(len(idx))})
    book = load_book(enrich=False)
    merged = pd.merge_asof(d.sort_values("bar_close_utc"), book, left_on="bar_close_utc",
                           right_on="book_ts", direction="backward", tolerance=pd.Timedelta("90s"))
    merged = merged.sort_values("row").reset_index(drop=True)
    hasbook = merged["book_ts"].notna().to_numpy()
    persist_all = merged["aggression_persistence"].to_numpy(dtype="float64")
    depl_all = merged["depth_depletion_rate"].to_numpy(dtype="float64")
    aggr_all = (merged["aggressive_buy_ratio"] - merged["aggressive_sell_ratio"]).to_numpy(dtype="float64")

    # intra-episode state at the decision bars
    gi, gs = idx[dec], idx[start[dec]]                 # global row of t and of the episode start
    ref_open = open_[np.minimum(gs + 1, n0 - 1)]
    move = (close[gi] - ref_open) / TICK
    r1 = np.diff(np.log(close), prepend=np.nan)
    ar = np.abs(r1)
    prior3 = (ar[np.maximum(gi - 1, 0)] + ar[np.maximum(gi - 2, 0)] + ar[np.maximum(gi - 3, 0)]) / 3
    accel = ar[gi] / np.where(prior3 > 0, prior3, np.nan)
    elapsed = run[dec]
    rng1 = (high - low) / TICK
    delivered = np.array([rng1[s + 1:t + 1].sum() for s, t in zip(gs, gi)]) / np.exp(pv[start[dec]])
    d_persist = persist_all[dec] - persist_all[start[dec]]
    d_depl = depl_all[dec] - depl_all[start[dec]]
    sgn = np.sign(move)
    align = np.where(np.abs(aggr_all[dec]) < 0.02, 1,
                     np.where(np.sign(aggr_all[dec]) == sgn, 2, 0)).astype(np.int8)
    ok = hasbook[dec] & (sgn != 0) & np.isfinite(d_persist)
    u = dec[ok]
    move, accel, elapsed, delivered = move[ok], accel[ok], elapsed[ok], delivered[ok]
    d_persist, d_depl, align, sgn = d_persist[ok], d_depl[ok], align[ok], sgn[ok]
    day_u = day[idx[u]]
    day_i = pd.factorize(day_u)[0]
    n_days = int(day_i.max() + 1)
    print(f"decision bars with book + nonzero move: {len(u):,} over {n_days} days | "
          f"|move| median {np.median(np.abs(move)):.0f} tk, p90 {np.percentile(np.abs(move), 90):.0f} tk",
          flush=True)

    axes = {
        "absmove": (terciles(np.abs(move)), ["small", "mid", "large"]),
        "accel": (terciles(accel), ["fading", "steady", "accelerating"]),
        "elapsed": (np.where(elapsed <= 3, 0, np.where(elapsed <= 6, 1, 2)).astype(np.int8),
                    ["2-3", "4-6", ">=7"]),
        "persist": (terciles(d_persist), ["persistence fell", "flat", "persistence rose"]),
        "align": (align, ["book against move", "neutral", "book with move"]),
        "deplete": (terciles(d_depl), ["depletion fell", "flat", "depletion rose"]),
        "delivered": (terciles(delivered), ["under-delivered", "as predicted", "over-delivered"]),
        "side": (np.where(sgn > 0, 1, 0).astype(np.int8), ["move down", "move up"]),
    }
    combos = [("absmove", "persist"), ("absmove", "accel"), ("absmove", "align"),
              ("elapsed", "persist"), ("absmove", "delivered"), ("accel", "align"),
              ("absmove", "side"), ("persist", "align")]

    # targets: y_rev = barrier against the move touched first
    targets = {}
    for k, cap in itertools.product(KS, CAPS):
        y_up = barrier(open_, high, low, cum, idx[u], k, cap)
        targets[(k, cap)] = np.where(sgn > 0, 1 - y_up, y_up)     # against the move

    def build_cells(axes_):
        cells = [(a, g, len(names), names) for a, (g, names) in axes_.items()]
        for a, b in combos:
            ga, na = axes_[a]
            gb, nb = axes_[b]
            g = np.where((ga >= 0) & (gb >= 0), ga * len(nb) + gb, -1).astype(np.int16)
            cells.append((f"{a}x{b}", g, len(na) * len(nb), [f"{x}|{y_}" for x in na for y_ in nb]))
        return cells

    def sweep(axes_, record):
        zmax, rows = 0.0, []
        for (k, cap), y in targets.items():
            for aname, g, ng, names in build_cells(axes_):
                p, se, n = cell_stats(y, g, day_i, ng)
                okc = (n >= MIN_CELL) & (se > 0)
                z = np.where(okc, (p - 0.5) / np.where(se > 0, se, np.nan), np.nan)
                if okc.any():
                    zmax = max(zmax, float(np.nanmax(np.abs(z))))
                if record:
                    for j in np.where(okc)[0]:
                        rows.append({"k": k, "cap": cap, "axis": aname, "group": names[j], "n": int(n[j]),
                                     "p_rev": round(float(p[j]), 4), "se": round(float(se[j]), 4),
                                     "z": round(float(z[j]), 2),
                                     "ticks_rev": round(float(2 * (p[j] - 0.5) * k), 2)})
        return zmax, rows

    zmax_obs, rows = sweep(axes, record=True)
    print(f"\n{len(rows):,} cells | observed max |z| {zmax_obs:.2f}", flush=True)
    # unconditional anchor: reversion probability overall and by |move| tercile
    for (k, cap), y in targets.items():
        p, se, n = cell_stats(y, axes["absmove"][0], day_i, 3)
        pa, sa, na = cell_stats(y, np.zeros(len(y), dtype=np.int8), day_i, 1)
        print(f"  k{k} cap{cap}: p_rev all {pa[0]:.3f} (se {sa[0]:.3f}, n {int(na[0])}) | by |move| "
              + " ".join(f"{nm} {p[j]:.3f}" for j, nm in enumerate(["small", "mid", "large"])), flush=True)
    null = np.empty(N_PERM)
    for pi in range(N_PERM):
        order = np.arange(len(u))
        for dval in range(n_days):
            pos = np.where(day_i == dval)[0]
            order[pos] = rng.permutation(pos)
        null[pi], _ = sweep({a: (g[order], nm) for a, (g, nm) in axes.items()}, record=False)
    fwer_p = float((null >= zmax_obs).mean())
    rows.sort(key=lambda r: -abs(r["z"]))
    for r in rows[:15]:
        r["fwer_p"] = round(float((null >= abs(r["z"])).mean()), 3)
    print(f"  null max|z|: median {np.median(null):.2f}, 95 % {np.percentile(null, 95):.2f}, "
          f"max {null.max():.2f} | observed {zmax_obs:.2f} -> family-wise p = {fwer_p:.3f}")
    for r in rows[:15]:
        print(f"    z {r['z']:+5.2f} fwer_p {r['fwer_p']:.3f} | k{r['k']} cap{r['cap']} | {r['axis']:18s} "
              f"{r['group']:36s} n {r['n']:5d} p_rev {r['p_rev']:.3f} ({r['ticks_rev']:+.1f} tk)")
    rep = {"months": "SWEEP 2025-10,2025-11,2026-01,2026-02", "n_decision_bars": int(len(u)),
           "n_days": n_days, "n_cells": len(rows), "zmax_observed": round(zmax_obs, 3),
           "fwer_p": fwer_p, "null_max_z": {"median": round(float(np.median(null)), 3),
                                            "p95": round(float(np.percentile(null, 95)), 3),
                                            "max": round(float(null.max()), 3)},
           "top15": rows[:15]}
    (OUT / "exhaust_sweep_nq_h5.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nwrote {OUT / 'exhaust_sweep_nq_h5.json'}")


if __name__ == "__main__":
    main()
