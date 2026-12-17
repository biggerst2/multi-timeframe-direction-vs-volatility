"""
context_sweep.py -- CONTEXT around the short bursts: the slow state the burst sits in.

Design note 2026-09-09: bursts may be short, but they need context to work. group_sweep (state at the
burst's first bar, 0/2,988) and exhaust_sweep (state inside the burst, 0/234) used fast state only.
This sweep conditions the same barrier targets on the SLOW state, all causal at the burst's start:

  daypos     position of the close in TODAY's range so far (low..high up to t): bottom/mid/top
  fromopen   (close - today's open) / day ATR (20-day mean daily range): down / flat / up terciles
  htf_trend  60-min EMA slope sign x 1D EMA slope sign: both down / mixed / both up
  mom30      30-min momentum tercile
  nburst     bursts already seen today: 0 / 1-3 / >= 4
  since      minutes since the previous burst today: none / <= 15 / > 15
  prevfate   what the previous burst today did: reversed / no previous / continued
             (continued = the 5-min move after its start had the same sign as its opening 1-min move)
  gap        (today's open - previous close) / day ATR: down / flat / up terciles
  vwap       (close - session VWAP so far) / day ATR terciles
  side       sign of the burst's own opening move (mom5 at t): down / up

Decision bars: the FIRST bar of every burst (run == 1, top 20 % predicted volume, RTH ex-event).
Targets: barrier k = 20/40 ticks, cap 15/30, entry next open; p_rev = barrier AGAINST the opening
move (mom5 sign) touched first. Cells: each axis, each axis x side, and eight context pairs.
Null: 200 within-day permutations of every axis label, max |z| over the sweep. Day-level axes
(gap) additionally get a between-day permutation p for their own cells.

Not evidence (sweep months). Writes output/context_sweep_nq_h5.json. Touches no existing file.
"""
from __future__ import annotations

import json
import itertools

import numpy as np
import pandas as pd

from multitf import features as F
from multitf.clock_gate import OUT, HORIZON, et_clock, event_mask
from multitf.book_gate import purged_wf
from multitf.target_gate import minute_volume, trailing_block, null_and_residual
from multitf.mde_table import barrier, TICK
from multitf.group_sweep import terciles, cell_stats

assert HORIZON == 5
TFS = ("5min", "15min", "30min", "60min", "1D")
KS, CAPS = (20, 40), (15, 30)
N_PERM = 200
MIN_CELL = 100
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

    # ---- slow state on the full frame (causal cumulative per ET date) ----
    df = pd.DataFrame({"day": day, "rth": rth, "close": close, "high": high, "low": low,
                       "vol": v, "minute": minute})
    g = df.groupby("day", sort=False)
    day_hi = g["high"].cummax().to_numpy()
    day_lo = g["low"].cummin().to_numpy()
    # today's RTH open = first RTH bar's open; previous close = last bar of the previous ET date
    rth_open = pd.Series(np.where(rth, open_, np.nan)).groupby(day).transform("first").to_numpy()
    prev_close = pd.Series(close).groupby(day).last()
    prev_close = prev_close.shift(1).reindex(day).to_numpy()
    # session VWAP so far (RTH bars only, cumulative)
    pv_ = np.where(rth, close * v, 0.0)
    vv_ = np.where(rth, v, 0.0)
    cpv = pd.Series(pv_).groupby(day).cumsum().to_numpy()
    cvv = pd.Series(vv_).groupby(day).cumsum().to_numpy()
    vwap = np.where(cvv > 0, cpv / np.maximum(cvv, 1e-9), np.nan)
    # day ATR: mean of the previous 20 ET dates' full-day range (causal: shifted by one day)
    drange = (g["high"].max() - g["low"].min())
    atr_d = drange.shift(1).rolling(20, min_periods=10).mean().reindex(day).to_numpy()

    # ---- window finder ----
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
    inwin = pv >= np.nanpercentile(pv, 80)
    run = np.zeros(len(idx), dtype=int)
    for i in range(len(idx)):
        if inwin[i]:
            prev = i - 1
            contiguous = prev >= 0 and idx[i] - idx[prev] == 1 and cum[idx[i]] == cum[idx[prev]]
            run[i] = run[prev] + 1 if contiguous and inwin[prev] else 1
    starts = np.where(run == 1)[0]
    gi = idx[starts]
    mom5 = frame["mom5"].to_numpy(dtype="float64")[gi]
    sgn = np.sign(mom5)

    # ---- today's burst history at each start (causal: previous starts only) ----
    d_st = day[gi]
    nburst = np.zeros(len(gi), dtype=int)
    since = np.full(len(gi), np.inf)
    prevfate = np.full(len(gi), 1, dtype=np.int8)        # 1 = no previous burst
    fate = np.full(len(gi), np.nan)                      # this burst's own fate (for the NEXT one)
    for j in range(len(gi)):
        t0 = gi[j]
        e = min(t0 + 5, n0 - 1)
        mv = close[e] - open_[min(t0 + 1, n0 - 1)]
        fate[j] = 1.0 if np.sign(mv) == sgn[j] and sgn[j] != 0 else 0.0
        if j > 0 and d_st[j - 1] == d_st[j]:
            k = j - 1
            nburst[j] = nburst[k] + 1
            since[j] = gi[j] - gi[k]
            if gi[j] - gi[k] >= 6:                       # previous fate resolved before this start
                prevfate[j] = 2 if fate[k] == 1.0 else 0
            else:
                prevfate[j] = prevfate[k]

    daypos = np.where(day_hi[gi] > day_lo[gi],
                      (close[gi] - day_lo[gi]) / np.maximum(day_hi[gi] - day_lo[gi], 1e-9), np.nan)
    fromopen = (close[gi] - rth_open[gi]) / atr_d[gi]
    gapx = (rth_open[gi] - prev_close[gi]) / atr_d[gi]
    vwapx = (close[gi] - vwap[gi]) / atr_d[gi]
    s60 = np.sign(frame["60min_emaslope"].to_numpy(dtype="float64")[gi])
    s1d = np.sign(frame["1D_emaslope"].to_numpy(dtype="float64")[gi])
    htf = np.where((s60 < 0) & (s1d < 0), 0, np.where((s60 > 0) & (s1d > 0), 2, 1)).astype(np.int8)
    mom30 = frame["30min_mom5"].to_numpy(dtype="float64")[gi]      # 5 x 30-min bars = 2.5 h? no: mom5 on 30-min TF
    mom30 = frame["mom20"].to_numpy(dtype="float64")[gi] if "30min_mom5" not in frame.columns else mom30

    ok = (sgn != 0) & np.isfinite(daypos) & np.isfinite(fromopen) & np.isfinite(atr_d[gi])
    u = starts[ok]
    print(f"burst starts: {len(starts):,}; with context + nonzero opening move: {len(u):,} over "
          f"{len(np.unique(day[idx[u]]))} days", flush=True)
    sel = ok
    axes = {
        "daypos": (np.where(daypos[sel] <= 0.2, 0, np.where(daypos[sel] >= 0.8, 2, 1)).astype(np.int8),
                   ["day bottom", "day mid", "day top"]),
        "fromopen": (terciles(fromopen[sel]), ["below open", "near open", "above open"]),
        "htf_trend": (htf[sel], ["60m+1D down", "mixed", "60m+1D up"]),
        "mom30": (terciles(mom30[sel]), ["down", "flat", "up"]),
        "nburst": (np.where(nburst[sel] == 0, 0, np.where(nburst[sel] <= 3, 1, 2)).astype(np.int8),
                   ["first today", "1-3 before", ">=4 before"]),
        "since": (np.where(~np.isfinite(since[sel]), 0, np.where(since[sel] <= 15, 1, 2)).astype(np.int8),
                  ["no previous", "<=15 min", ">15 min"]),
        "prevfate": (prevfate[sel], ["prev reversed", "no previous", "prev continued"]),
        "gap": (terciles(gapx[sel]), ["gap down", "flat", "gap up"]),
        "vwap": (terciles(vwapx[sel]), ["below vwap", "at vwap", "above vwap"]),
        "side": (np.where(sgn[sel] > 0, 1, 0).astype(np.int8), ["opens down", "opens up"]),
    }
    combos = [(a, "side") for a in axes if a != "side"] + [
        ("daypos", "htf_trend"), ("daypos", "fromopen"), ("htf_trend", "mom30"), ("nburst", "prevfate"),
        ("daypos", "vwap"), ("gap", "fromopen"), ("since", "prevfate"), ("htf_trend", "vwap")]
    dd = day[idx[u]]
    day_i = pd.factorize(dd)[0]
    n_days = int(day_i.max() + 1)
    sg = sgn[sel]
    targets = {}
    for k, cap in itertools.product(KS, CAPS):
        y_up = barrier(open_, high, low, cum, idx[u], k, cap)
        targets[(k, cap)] = np.where(sg > 0, 1 - y_up, y_up)      # against the opening move

    def build_cells(axes_):
        cells = [(a, g_, len(nm), nm) for a, (g_, nm) in axes_.items()]
        for a, b in combos:
            ga, na = axes_[a]
            gb, nb = axes_[b]
            g_ = np.where((ga >= 0) & (gb >= 0), ga * len(nb) + gb, -1).astype(np.int16)
            cells.append((f"{a}x{b}", g_, len(na) * len(nb), [f"{x}|{y_}" for x in na for y_ in nb]))
        return cells

    def sweep(axes_, record):
        zmax, rows = 0.0, []
        for (k, cap), y in targets.items():
            for aname, g_, ng, names in build_cells(axes_):
                p, se, n = cell_stats(y, g_, day_i, ng)
                okc = (n >= MIN_CELL) & (se > 0)
                z = np.where(okc, (p - 0.5) / np.where(se > 0, se, np.nan), np.nan)
                if okc.any():
                    zmax = max(zmax, float(np.nanmax(np.abs(z))))
                if record:
                    for j in np.where(okc)[0]:
                        rows.append({"k": k, "cap": cap, "axis": aname, "group": names[j], "n": int(n[j]),
                                     "p_rev": round(float(p[j]), 4), "se": round(float(se[j]), 4),
                                     "z": round(float(z[j]), 2), "ticks_rev": round(float(2 * (p[j] - 0.5) * k), 2)})
        return zmax, rows

    zmax_obs, rows = sweep(axes, record=True)
    print(f"{len(rows):,} cells | observed max |z| {zmax_obs:.2f}", flush=True)
    for (k, cap), y in targets.items():
        pa, sa, na = cell_stats(y, np.zeros(len(y), dtype=np.int8), day_i, 1)
        print(f"  k{k} cap{cap}: p_rev all bursts {pa[0]:.3f} (se {sa[0]:.3f}, n {int(na[0])})", flush=True)
    null = np.empty(N_PERM)
    for pi in range(N_PERM):
        order = np.arange(len(u))
        for dval in range(n_days):
            pos = np.where(day_i == dval)[0]
            order[pos] = rng.permutation(pos)
        null[pi], _ = sweep({a: (g_[order], nm) for a, (g_, nm) in axes.items()}, record=False)
    fwer_p = float((null >= zmax_obs).mean())
    rows.sort(key=lambda r: -abs(r["z"]))
    for r in rows[:15]:
        r["fwer_p"] = round(float((null >= abs(r["z"])).mean()), 3)
    print(f"  null max|z|: median {np.median(null):.2f}, 95 % {np.percentile(null, 95):.2f}, "
          f"max {null.max():.2f} | observed {zmax_obs:.2f} -> family-wise p = {fwer_p:.3f}")
    for r in rows[:15]:
        print(f"    z {r['z']:+5.2f} fwer_p {r['fwer_p']:.3f} | k{r['k']} cap{r['cap']} | {r['axis']:20s} "
              f"{r['group']:34s} n {r['n']:5d} p_rev {r['p_rev']:.3f} ({r['ticks_rev']:+.1f} tk)")
    # between-day permutation for the day-level axis (gap): its own cells
    gap_rows = [r for r in rows if r["axis"] == "gap"]
    if gap_rows:
        best = max(gap_rows, key=lambda r: abs(r["z"]))
        dl = pd.Series(axes["gap"][0]).groupby(dd).first()
        k_, cap_ = best["k"], best["cap"]
        y = targets[(k_, cap_)]
        gi_ = ["gap down", "flat", "gap up"].index(best["group"])
        m = np.isfinite(y)
        obs = y[m & (axes["gap"][0] == gi_)].mean()
        nl = []
        r2 = np.random.RandomState(1)
        for _ in range(2000):
            pl = r2.permutation(dl.values)
            s_ = set(dl.index[pl == gi_])
            nl.append(y[m & np.isin(dd, list(s_))].mean())
        nl = np.array(nl)
        pb = float((np.abs(nl - 0.5) >= abs(obs - 0.5)).mean())
        print(f"  day-level axis 'gap', best cell {best['group']} k{k_} cap{cap_}: p_rev {obs:.3f}, "
              f"between-day permutation p = {pb:.3f}")
        best["between_day_p"] = pb
    rep = {"months": "SWEEP 2025-10,2025-11,2026-01,2026-02", "n_bursts": int(len(u)), "n_days": n_days,
           "n_cells": len(rows), "zmax_observed": round(zmax_obs, 3), "fwer_p": fwer_p,
           "null_max_z": {"median": round(float(np.median(null)), 3), "p95": round(float(np.percentile(null, 95)), 3),
                          "max": round(float(null.max()), 3)}, "top15": rows[:15]}
    (OUT / "context_sweep_nq_h5.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nwrote {OUT / 'context_sweep_nq_h5.json'}")


if __name__ == "__main__":
    main()
