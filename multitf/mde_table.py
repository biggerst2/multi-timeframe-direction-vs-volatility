"""
mde_table.py -- minimum detectable effect inside high-predicted-volume windows, BEFORE any sweep.

Design review 2026-09-08: slicing 46 days into grouping x setup x lattice cells
leaves a minimum detectable effect far above any plausible edge; measure that first, and use a
sign-free barrier target (P(+k ticks touched before -k)) which carries more power than mean drift.

Per window set (top 20/10/5 % of the OOS predicted 5-min volume residual, bottom 10 %, all RTH
ex-event bars) and per barrier k in ticks with a time cap, this script reports:
  n bars, n days, p_up (touch +k before -k; ambiguous same-bar touches dropped, no touch inside
  the cap dropped), the day-clustered standard error of p_up, and the MDE at day-t 2.5 expressed
  in probability and in expected ticks of a +/-k bet (2 * MDE_p * k), for a cell that holds the
  whole window and for cells that split it 3 / 5 / 15 ways (se scales with sqrt(cells)).
Entry reference = the NEXT bar's open (kills the bid-ask bounce of a close at a range extreme).
Mean signed drift (ticks) with its clustered se is reported beside, for comparison.
Cost assumption printed, not measured: 2 ticks per round trip (1 tick spread + $4.68).

SWEEP months only, not evidence. Writes output/mde_table_nq_h5.json. Touches no existing file.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from multitf import features as F
from multitf.clock_gate import OUT, HORIZON, et_clock, event_mask
from multitf.book_gate import purged_wf
from multitf.target_gate import minute_volume, trailing_block, null_and_residual

assert HORIZON == 5
TICK = 0.25
KS = (10, 20, 40)
CAPS = (15, 30)
CELLS = (1, 3, 5, 15)
RT_COST_TICKS = 2.0
TFS = ("5min", "15min", "30min", "60min", "1D")
T_CRIT = 2.5


def cluster_se(y, day):
    """Standard error of the mean with day clusters (Liang-Zeger with a constant regressor)."""
    n = len(y)
    r = y - y.mean()
    s = pd.Series(r).groupby(pd.Series(day)).sum().to_numpy()
    return float(np.sqrt((s ** 2).sum()) / n)


def barrier(open_, high, low, cum, idx, k_ticks, cap):
    """For decision rows idx: +1 if open[idx+1]+k touched before -k inside cap bars starting at
    bar idx+1, 0 if -k first, NaN if both in the same bar, no touch, or a session gap."""
    n = len(open_)
    ref_i = idx + 1
    ok = ref_i < n
    ref = np.where(ok, open_[np.minimum(ref_i, n - 1)], np.nan)
    up_b, dn_b = ref + k_ticks * TICK, ref - k_ticks * TICK
    out = np.full(len(idx), np.nan)
    done = ~ok
    for j in range(cap):
        i = ref_i + j
        valid = ~done & (i < n)
        if not valid.any():
            break
        ii = np.minimum(i, n - 1)
        same_sess = cum[ii] == cum[idx]
        valid &= same_sess
        done |= ~same_sess & ~done          # gap: leave NaN
        hi_hit = valid & (high[ii] >= up_b)
        lo_hit = valid & (low[ii] <= dn_b)
        both = hi_hit & lo_hit
        out[hi_hit & ~both] = 1.0
        out[lo_hit & ~both] = 0.0
        done |= hi_hit | lo_hit
    return out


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
    pv, _ = purged_wf(Xl, resid[keep], minute=minute[keep])
    idx_all = np.where(keep)[0]
    fin = np.isfinite(pv)
    idx, pv, dd = idx_all[fin], pv[fin], day[keep][fin]
    print(f"window finder OOS on {len(idx):,} RTH ex-event bars, {len(np.unique(dd))} days", flush=True)

    q = {p: np.nanpercentile(pv, p) for p in (80, 90, 95, 10)}
    windows = {"TOP20": pv >= q[80], "TOP10": pv >= q[90], "TOP5": pv >= q[95],
               "BOT10": pv <= q[10], "ALL": np.ones(len(pv), bool)}
    drift = {}
    for H in (5, 15, 30):
        end = idx + H
        ok = (end < n0) & (cum[np.minimum(end, n0 - 1)] == cum[idx])
        d_ = np.full(len(idx), np.nan)
        d_[ok] = (close[end[ok]] - open_[np.minimum(idx[ok] + 1, n0 - 1)]) / TICK
        drift[H] = d_

    rep = {"months": "SWEEP 2025-10,2025-11,2026-01,2026-02", "n_days": int(len(np.unique(dd))),
           "entry": "next bar open", "rt_cost_ticks_assumed": RT_COST_TICKS, "t_crit": T_CRIT,
           "cells": list(CELLS), "windows": {}}
    print(f"\nMDE at day-t {T_CRIT}; cost assumption {RT_COST_TICKS} ticks/RT (not measured). "
          f"'MDE tk' = expected ticks of a +/-k bet detectable = 2*MDE_p*k.\n")
    hdr = f"{'window':6s} {'k':>3s} {'cap':>3s} {'n':>6s} {'days':>4s} {'p_up':>6s} {'se':>6s} " + \
          " ".join(f"{'MDEtk/' + str(c):>9s}" for c in CELLS) + "   drift5 se5  drift15 se15  drift30 se30"
    print(hdr)
    for wname, w in windows.items():
        rep["windows"][wname] = {"n_bars": int(w.sum()), "n_days": int(len(np.unique(dd[w]))), "k": {}}
        dr = {}
        for H in (5, 15, 30):
            m = w & np.isfinite(drift[H])
            dr[H] = (float(drift[H][m].mean()), cluster_se(drift[H][m], dd[m]), int(m.sum()))
        rep["windows"][wname]["drift_ticks"] = {str(H): {"mean": round(a, 2), "se_day": round(b, 2), "n": c}
                                                for H, (a, b, c) in dr.items()}
        for k in KS:
            for cap in CAPS:
                y = barrier(open_, high, low, cum, idx, k, cap)
                m = w & np.isfinite(y)
                if m.sum() < 100:
                    continue
                p, se = float(y[m].mean()), cluster_se(y[m], dd[m])
                mde = {c: round(2 * T_CRIT * se * np.sqrt(c) * k, 1) for c in CELLS}
                rep["windows"][wname]["k"][f"k{k}_cap{cap}"] = {
                    "n": int(m.sum()), "days": int(len(np.unique(dd[m]))), "p_up": round(p, 4),
                    "se_day": round(se, 4), "mde_p_1cell": round(T_CRIT * se, 4),
                    "mde_ticks_by_cells": mde,
                    "resolved_share": round(float(np.isfinite(y[w]).mean()), 3)}
                line = (f"{wname:6s} {k:3d} {cap:3d} {m.sum():6d} {len(np.unique(dd[m])):4d} {p:6.3f} {se:6.3f} "
                        + " ".join(f"{mde[c]:9.1f}" for c in CELLS))
                if cap == CAPS[0] and k == KS[0]:
                    line += "   " + "  ".join(f"{dr[H][0]:+6.1f} {dr[H][1]:4.1f}" for H in (5, 15, 30))
                print(line, flush=True)
        print()

    (OUT / "mde_table_nq_h5.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"wrote {OUT / 'mde_table_nq_h5.json'}")


if __name__ == "__main__":
    main()
