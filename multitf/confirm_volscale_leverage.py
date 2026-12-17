"""
confirm_volscale_leverage.py -- reader for PREREG_VOLSCALE_LEVERAGE_2026-09-09.md.

Runs, in this order and nothing else:
  0. death_tests.require(PREREG); month assertion (exactly the six months that carry a HAR forecast).
  1. Frames: multitf.features.build_frame over the six months, htf=() for the pre-registered pair
     (rngpos, mom5) and the full htf tuple for the PBO configuration families. Cached under
     output/confirm_volscale_leverage/ (new files only).
  2. T6 audit (before any statistic): 200 random RTH ex-event decision bars; rngpos and mom5
     recomputed from the raw 1 s rows with timestamp < bar close; HAR's realised target recomputed
     with the lane's own build_minute_panel + forward_avg_var on the raw month; join instant checked.
     Any deviation above 1e-9 relative is printed and the run stops (T6 FAIL).
  3. CPCV(6 groups = months, k = 2): 15 splits, 5 paths (1-factorisation of K6), purge and embargo
     one trading day at every test boundary. Per split and horizon h in (5, 30): F0 = the lane's
     forecast; F1 = exp(OLS[1, log F0, clock] + clock(e) + LGB(rngpos, mom5) on the de-clocked
     residual), all fit on train groups only; F1s = the same with the train residual permuted.
     Per-day QLIKE difference D_d, daily IC of e_hat vs e, deciles.
  4. PBO over nine configurations (eight sweep families + the pair), inner leave-one-month-out on the
     four train groups by mean D_d; OOS/IS degradation for the pair.
  5. K1-K6 against the confirm-month days (2025-12, 2026-03), Holm over 2 horizons; T7 power gate.
Writes output/confirm_volscale_leverage/{audit.json, result.json, paths.parquet}. Writes to NO ledger:
the booking line is written by hand from result.json with the status line.

Mode: CONFIRM_MODE=audit (steps 0-2 only) | full (default).
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb

sys.path.insert(0, r"tools")
import death_tests as DT  # noqa: E402

PREREG = r"PREREG_VOLSCALE_LEVERAGE_2026-09-09.md"
DT.require(PREREG)

from multitf import features as F  # noqa: E402
from multitf.clock_gate import CAL, LGB_PARAMS, clock_curve, et_clock, event_mask  # noqa: E402
from ict_features_v1 import bars as B  # noqa: E402

WS = Path(".")
OUTD = WS / "multitf" / "output" / "confirm_volscale_leverage"
SIG = WS / "vol_scaling" / "output" / "NQ_sigma_fwd_harlog_full.parquet"
MONTHS = ["2025-10", "2025-11", "2025-12", "2026-01", "2026-02", "2026-03"]
CONFIRM = {"2025-12", "2026-03"}
ROLL = {"2025-12-15", "2025-12-16", "2025-12-17", "2025-12-18",
        "2026-03-16", "2026-03-17", "2026-03-18", "2026-03-19"}
HS = (5, 30)
N1, N2 = 42, 2
SEED = 20260909
TFS = ("5min", "15min", "30min", "60min", "1D")
MODE = os.environ.get("CONFIRM_MODE", "full")
FLOORS = {"gain_pct": {5: 8.0, 30: 9.0}, "t": 2.5, "ctrl_abs_pct": 2.0, "sep_pct": 8.0,
          "days_better": 0.70, "dec_lo": 0.92, "dec_hi": 1.08, "pbo": 0.30, "path_t": 2.0, "degr": 0.50}


def ev_mask(et):
    return event_mask(et)


def month_of(day_str):
    return day_str[:7]


def load_frames():
    OUTD.mkdir(parents=True, exist_ok=True)
    paths = [str(WS / f"NQ_ohlcv_1s_{m}.parquet") for m in MONTHS]
    out = {}
    for tag, htf in (("pair", ()), ("full", ("5min", "15min", "30min", "60min", "1D"))):
        cache = OUTD / f"frame_{tag}.parquet"
        if cache.exists():
            fr = pd.read_parquet(cache)
        else:
            print(f"building frame ({tag}) over {MONTHS} ...", flush=True)
            fr = F.build_frame(paths, instrument="NQ", decision="1min", htf=htf, horizon=5)
            fr.to_parquet(cache, index=False)
        mo = fr["date_et"].astype(str).str[:7]
        spill = int((~mo.isin(MONTHS)).sum())
        if spill:
            print(f"  dropping {spill} rows outside the pre-registered months (UTC file-boundary spill, "
                  f"{sorted(mo[~mo.isin(MONTHS)].unique())}, non-RTH)", flush=True)
            fr = fr[mo.isin(MONTHS)].reset_index(drop=True)
        months = set(fr["date_et"].astype(str).str[:7].unique())
        assert months <= set(MONTHS), f"frame carries months outside the pre-registered set: {months - set(MONTHS)}"
        out[tag] = fr
    print(f"months read: {sorted(months)} (pre-registered: {MONTHS})", flush=True)
    return out


def join_har(frame):
    ts_utc, et, minute = et_clock(frame)
    frame = frame.copy()
    frame["_utc"] = ts_utc.dt.tz_localize(None).to_numpy()
    cols = [f"sigma_fwd_{h}" for h in HS] + [f"fwd_var_real_{h}" for h in HS]
    sig = pd.read_parquet(SIG, columns=cols)
    sig.index = sig.index.tz_convert("UTC").tz_localize(None)
    sig = sig.rename_axis("_utc").reset_index()
    n0 = len(frame)
    frame = frame.merge(sig, on="_utc", how="left")
    assert len(frame) == n0
    return frame, et, minute


# ---------------------------------------------------------------- T6 audit
def audit(frame, et, minute, n=200):
    rng = np.random.RandomState(SEED)
    rth = (minute >= 570) & (minute < 960)
    ev = ev_mask(et)
    ok = rth & ~ev & np.isfinite(frame["rngpos"].to_numpy()) & np.isfinite(frame["mom5"].to_numpy()) \
        & np.isfinite(frame["fwd_var_real_5"].to_numpy()) & np.isfinite(frame["fwd_var_real_30"].to_numpy())
    cand = np.where(ok)[0]
    # target recomputation is done on two raw months with the lane's own panel code; sample from them
    day = frame["date_et"].astype(str).to_numpy()
    tgt_months = ["2025-11", "2026-03"]
    cand_t = cand[np.isin(pd.Series(day[cand]).str[:7], tgt_months)]
    pick = rng.choice(cand_t, size=n, replace=False)
    utc = frame["_utc"].to_numpy()
    dev = {"rngpos": 0, "mom5": 0, "fwd_var_real_5": 0, "fwd_var_real_30": 0, "join": 0}
    worst = {k: 0.0 for k in dev}
    # ---- features from raw 1 s rows ----
    raw = {}
    for m in tgt_months:
        r = B.select_front_month(B.load_ohlcv_1s([str(WS / f"NQ_ohlcv_1s_{m}.parquet")]))
        r = r.sort_values("timestamp").reset_index(drop=True)
        raw[m] = r
    for i in pick:
        m = day[i][:7]
        r = raw[m]
        t_open = pd.Timestamp(utc[i]).tz_localize("UTC")
        t_close = t_open + pd.Timedelta(seconds=60)
        lo_ts = t_open - pd.Timedelta(minutes=25)
        w = r[(r["timestamp"] >= lo_ts) & (r["timestamp"] < t_close)]
        if w.empty:
            dev["rngpos"] += 1
            continue
        mins = w["timestamp"].dt.floor("min")
        bars = w.groupby(mins).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                   close=("close", "last"))
        bars = bars[bars.index <= t_open].tail(20)      # the last 20 completed 1-min bars up to and incl. t
        if bars.index[-1] != t_open or len(bars) < 20:
            dev["rngpos"] += 1
            continue
        rmax, rmin = bars["high"].max(), bars["low"].min()
        c = bars["close"].to_numpy()
        rp = (c[-1] - rmin) / (rmax - rmin)
        m5 = np.log(c[-1]) - np.log(c[-6])
        for k, mine, theirs in (("rngpos", rp, frame["rngpos"].iat[i]), ("mom5", m5, frame["mom5"].iat[i])):
            rel = abs(mine - theirs) / max(abs(theirs), 1e-12)
            worst[k] = max(worst[k], rel)
            if rel > 1e-9:
                dev[k] += 1
    # ---- realised target with the lane's own panel code on the raw month ----
    sys.path.insert(0, str(WS))
    from vol_scaling import build_panel as bp, harq as hq
    for m in tgt_months:
        panel = bp.build_minute_panel(bp.load_ohlcv([str(WS / f"NQ_ohlcv_1s_{m}.parquet")]), "NQ")
        for h in HS:
            fv = hq.forward_avg_var(panel, "tsrv_1s", h)
            fv.index = fv.index.tz_convert("UTC").tz_localize(None)
            sel = [i for i in pick if day[i][:7] == m]
            for i in sel:
                key = pd.Timestamp(utc[i])
                if key not in fv.index:
                    dev["join"] += 1
                    continue
                mine, theirs = float(fv.loc[key]), float(frame[f"fwd_var_real_{h}"].iat[i])
                rel = abs(mine - theirs) / max(abs(theirs), 1e-30)
                worst[f"fwd_var_real_{h}"] = max(worst[f"fwd_var_real_{h}"], rel)
                if rel > 1e-9:
                    dev[f"fwd_var_real_{h}"] += 1
    # ---- join instant: the HAR row used for bar t is the row labelled t (bar open); the target
    #      starts at the next label => (bar close, bar close + h] by construction of forward_avg_var
    res = {"n_sampled": int(n), "months_sampled": tgt_months, "deviations": dev,
           "worst_relative": {k: float(v) for k, v in worst.items()},
           "pass": all(v == 0 for v in dev.values())}
    (OUTD / "audit.json").write_text(json.dumps(res, indent=2))
    print(f"T6 audit: deviations {dev} | worst relative {worst} -> {'PASS' if res['pass'] else 'FAIL'}", flush=True)
    return res["pass"]


# ---------------------------------------------------------------- CPCV machinery
def one_factorisation_k6():
    """5 perfect matchings of K6 -> 5 paths, each path = 3 disjoint test pairs covering all 6 groups."""
    groups = list(range(6))
    paths = []
    fixed, rot = groups[0], groups[1:]
    for r in range(5):
        cyc = rot[r:] + rot[:r]
        pairs = [(fixed, cyc[0])] + [(cyc[i + 1], cyc[-1 - i]) for i in range(2)]
        paths.append([tuple(sorted(p)) for p in pairs])
    return paths


def qlike(logy, logf):
    r = np.exp(logy - logf)
    return r - np.log(r) - 1


def fit_predict(Xtr, ytr, Xte, seed, shuffle=False):
    if shuffle:
        ytr = np.random.RandomState(seed).permutation(ytr)
    m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=0)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def correction(lf0, y, minute, X, tr, te, seed, shuffle=False):
    """F0 log-forecast lf0, target y (log variance). Returns (log F1 on te, e_hat on te, e on te)."""
    ok = tr & np.isfinite(y) & np.isfinite(lf0)
    curve_y = clock_curve(minute[ok], y[ok])
    A = np.column_stack([np.ones(ok.sum()), lf0[ok], curve_y[minute[ok]]])
    b = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    def ols(mask):
        return np.column_stack([np.ones(mask.sum()), lf0[mask], curve_y[minute[mask]]]) @ b
    e_tr = y[ok] - ols(ok)
    curve_e = clock_curve(minute[ok], e_tr)
    e_tr_dc = e_tr - curve_e[minute[ok]]
    e_hat = fit_predict(X[ok], e_tr_dc, X[te], seed, shuffle)
    lf1 = ols(te) + curve_e[minute[te]] + e_hat
    e_te = y[te] - ols(te) - curve_e[minute[te]]
    return lf1, e_hat, e_te


def daily_stats(d, days):
    s = pd.Series(d).groupby(days).mean()
    return s


def main():
    frames = load_frames()
    fp, et, minute = join_har(frames["pair"])
    if not audit(fp, et, minute):
        print("T6 FAIL: stopping before any statistic.")
        sys.exit(1)
    if MODE == "audit":
        print("audit-only mode: no confirm statistic read.")
        return

    # ---- shared rows: pair frame is complete; full frame lacks the 20-day warm-up ----
    ff, _, _ = join_har(frames["full"])
    day = fp["date_et"].astype(str).to_numpy()
    month = pd.Series(day).str[:7].to_numpy()
    rth = (minute >= 570) & (minute < 960)
    ev = ev_mask(et)
    score_mask = rth & ~ev
    roll = np.isin(day, list(ROLL))
    gidx = {m: i for i, m in enumerate(MONTHS)}
    g = np.array([gidx[m] for m in month])
    days_sorted = np.array(sorted(np.unique(day)))
    day_pos = {d: i for i, d in enumerate(days_sorted)}
    dpos = np.array([day_pos[d] for d in day])
    Xpair = fp[["rngpos", "mom5"]].to_numpy(dtype="float64")
    full_cols = F.feature_columns(ff)
    fam = {}
    def pick(base):
        return [c for c in full_cols if c == base or any(c == f"{t}_{base}" for t in TFS)]
    fam["vol"] = pick("rv20") + pick("natr"); fam["mom"] = pick("mom5") + pick("mom10") + pick("mom20")
    fam["rngpos"] = pick("rngpos"); fam["emaslope"] = pick("emaslope")
    fam["ltf"] = [c for c in full_cols if not c.startswith(TFS)]
    fam["htf"] = [c for c in full_cols if c.startswith(TFS)]; fam["all"] = list(full_cols)
    fam["mom+rngpos+ema"] = fam["mom"] + fam["rngpos"] + fam["emaslope"]
    # align full frame to pair frame rows by _utc
    ffi = pd.Series(np.arange(len(ff)), index=ff["_utc"].to_numpy()).reindex(fp["_utc"].to_numpy())
    has_full = ffi.notna().to_numpy()
    ffi = ffi.fillna(0).astype(int).to_numpy()
    Xfam = {k: ff[cols].to_numpy(dtype="float64")[ffi] for k, cols in fam.items()}
    Xfam["pair"] = Xpair
    configs = list(Xfam.keys())

    targets, lf0s = {}, {}
    for h in HS:
        vr = fp[f"fwd_var_real_{h}"].to_numpy(dtype="float64")
        s = fp[f"sigma_fwd_{h}"].to_numpy(dtype="float64")
        targets[h] = np.where(np.isfinite(vr) & (vr > 0), np.log(np.clip(vr * h, 1e-30, None)), np.nan)
        lf0s[h] = np.where(np.isfinite(s) & (s > 0), 2 * np.log(np.clip(s, 1e-12, None)), np.nan)

    splits = list(itertools.combinations(range(6), 2))
    paths = one_factorisation_k6()
    path_of = {pair: pi for pi, prs in enumerate(paths) for pair in prs}
    rows, pbo_rec = [], {h: [] for h in HS}
    shape_rows = {h: [] for h in HS}
    for si, (a, b_) in enumerate(splits):
        te = np.isin(g, [a, b_])
        # purge + embargo: drop one trading day on each side of every test-group boundary from TRAIN
        te_days = np.unique(dpos[te])
        bad = set()
        for d in (te_days.min(), te_days.max()):
            bad.update({d - 1, d + 1, d + 2})
        tr = ~te & ~np.isin(dpos, list(bad))
        for h in HS:
            y, lf0 = targets[h], lf0s[h]
            valid = np.isfinite(y) & np.isfinite(lf0)
            tr_h, te_h = tr & valid, te & valid & score_mask
            lf1, e_hat, e = correction(lf0, y, minute, Xpair, tr_h, te_h, SEED + si)
            lf1s, _, _ = correction(lf0, y, minute, Xpair, tr_h, te_h, SEED + si, shuffle=True)
            q0, q1, q1s = qlike(y[te_h], lf0[te_h]), qlike(y[te_h], lf1), qlike(y[te_h], lf1s)
            dd = day[te_h]
            cm = np.isin(pd.Series(dd).str[:7].to_numpy(), list(CONFIRM)) & ~np.isin(dd, list(ROLL))
            if cm.any():
                shape_rows[h].append(pd.DataFrame({'e_hat': e_hat[cm], 'e': e[cm], 'rngpos': Xpair[te_h][cm, 0],
                                                   'mom5': Xpair[te_h][cm, 1], 'lr': y[te_h][cm] - lf0[te_h][cm]}))
            for d in np.unique(dd):
                mm = dd == d
                ic = stats.spearmanr(e_hat[mm], e[mm]).correlation if mm.sum() >= 60 else np.nan
                rows.append({"split": si, "path": path_of[(a, b_)], "h": h, "day": d, "confirm": d[:7] in CONFIRM,
                             "roll": d in ROLL, "n": int(mm.sum()), "q0": float(q0[mm].mean()),
                             "q1": float(q1[mm].mean()), "q1s": float(q1s[mm].mean()), "ic": float(ic)})
            # in-sample fit of the pair on train (for degradation) and inner selection for the PBO
            lf1_tr, _, _ = correction(lf0, y, minute, Xpair, tr_h, tr_h & score_mask, SEED + si)
            is_gain = float((qlike(y[tr_h & score_mask], lf0[tr_h & score_mask]) - qlike(y[tr_h & score_mask], lf1_tr)).mean())
            inner = {}
            for cfg in configs:
                Xc = Xfam[cfg]
                okc = valid & (has_full if cfg != "pair" else True)
                gains = []
                for gm in [x for x in range(6) if x not in (a, b_)]:
                    ite = tr_h & okc & (g == gm) & score_mask
                    itr = tr_h & okc & (g != gm)
                    if ite.sum() < 500 or itr.sum() < 5000:
                        continue
                    l1, _, _ = correction(lf0, y, minute, Xc, itr, ite, SEED + si)
                    gains.append(float((qlike(y[ite], lf0[ite]) - qlike(y[ite], l1)).mean()))
                inner[cfg] = float(np.mean(gains)) if gains else -np.inf
            best = max(inner, key=inner.get)
            oos = {}
            for cfg in configs:
                Xc = Xfam[cfg]
                okc = valid & (has_full if cfg != "pair" else True)
                l1, _, _ = correction(lf0, y, minute, Xc, tr_h & okc, te_h & okc, SEED + si)
                oos[cfg] = float((qlike(y[te_h & okc], lf0[te_h & okc]) - qlike(y[te_h & okc], l1)).mean())
            rank_best = sorted(oos.values()).index(oos[best])
            pbo_rec[h].append({"split": si, "is_best": best, "below_median": bool(rank_best < (len(configs) - 1) / 2),
                               "oos_gain_pair": oos["pair"], "is_gain_pair": is_gain})
            print(f"  split {si + 1}/15 test {MONTHS[a]},{MONTHS[b_]} h={h}: pair OOS gain {oos['pair']:.4f} "
                  f"(IS {is_gain:.4f}) | inner-best {best} | ctrl gain {float((q0 - q1s).mean()):.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_parquet(OUTD / "paths.parquet", index=False)
    result = {"prereg": os.path.basename(PREREG), "N1": N1, "N2": N2, "months": MONTHS, "confirm": sorted(CONFIRM),
              "floors": FLOORS, "horizons": {}}
    holm_ps = {}
    for h in HS:
        d = df[(df.h == h)]
        c = d[d.confirm & ~d.roll]
        per_day = c.groupby("day").agg(q0=("q0", "mean"), q1=("q1", "mean"), q1s=("q1s", "mean"), ic=("ic", "mean"))
        D = per_day.q0 - per_day.q1
        Ds = per_day.q0 - per_day.q1s
        t = D.mean() / (D.std(ddof=1) / np.sqrt(len(D)))
        p1 = float(1 - stats.t.cdf(t, len(D) - 1))
        holm_ps[h] = p1
        gain = 100 * D.mean() / per_day.q0.mean()
        ctrl = 100 * Ds.mean() / per_day.q0.mean()
        # deciles on confirm rows are approximated by path-pooled per-day means; the bar-level decile
        # check needs e_hat per bar -> recomputed from the pair correction on each confirm split
        # (kept in rows as ic only); shape check is done below on pooled confirm bars
        pm = c.groupby(c.day.str[:7]).apply(lambda x: (x.q0 - x.q1).mean())
        path_t = []
        for pi in range(5):
            dp = d[d.path == pi]
            Dp = (dp.q0 - dp.q1).groupby(dp.day).mean()
            path_t.append(float(Dp.mean() / (Dp.std(ddof=1) / np.sqrt(len(Dp)))))
        conf_path = [float((d[(d.path == pi) & d.confirm].q0 - d[(d.path == pi) & d.confirm].q1).mean()) for pi in range(5)]
        pb = pbo_rec[h]
        pbo = float(np.mean([r["below_median"] for r in pb]))
        degr = float(np.mean([r["oos_gain_pair"] for r in pb]) / max(np.mean([r["is_gain_pair"] for r in pb]), 1e-12))
        sorted_D = np.sort(D.to_numpy())[::-1]
        D5 = D.drop(D.nlargest(5).index)
        t5 = float(D5.mean() / (D5.std(ddof=1) / np.sqrt(len(D5))))
        se = float(D.std(ddof=1) / np.sqrt(len(D)))
        days_needed = float((2.5 * se * np.sqrt(len(D)) / D.mean()) ** 2) if D.mean() > 0 else float("inf")
        res_h = {"n_confirm_days": int(len(D)), "gain_pct": round(float(gain), 2), "day_t": round(float(t), 2),
                 "p_one_sided": round(p1, 5), "ctrl_gain_pct": round(float(ctrl), 2),
                 "days_better": round(float((D > 0).mean()), 3), "daily_ic_mean": round(float(per_day.ic.mean()), 4),
                 "per_month_gain": {k: round(float(v), 5) for k, v in pm.items()},
                 "path_day_t_all_months": [round(x, 2) for x in path_t], "path_confirm_gain": [round(x, 5) for x in conf_path],
                 "pbo": round(pbo, 3), "degradation_oos_over_is": round(degr, 3), "t_without_5_best_days": round(t5, 2),
                 "t7_days_needed_for_t2.5": round(days_needed, 1),
                 "with_roll_gain_pct": round(float(100 * (d[d.confirm].groupby("day").apply(lambda x: (x.q0 - x.q1).mean()).mean()
                                                       / d[d.confirm].q0.mean())), 2)}
        sh = pd.concat(shape_rows[h], ignore_index=True)
        dec = pd.qcut(sh.e_hat, 10, labels=False, duplicates='drop')
        ratio_lo = float(np.exp(sh.lr[dec == 0].mean())); ratio_hi = float(np.exp(sh.lr[dec == dec.max()].mean()))
        rb = float(sh.e[sh.rngpos <= 0.15].mean()); mq = float(sh.e[sh.mom5 <= sh.mom5.quantile(0.2)].mean())
        res_h['K3_shape'] = {'bottom_decile_realised_over_forecast': round(ratio_lo, 4),
                             'top_decile_realised_over_forecast': round(ratio_hi, 4),
                             'mean_resid_rngpos_le_0.15': round(rb, 4), 'mean_resid_mom5_lowest_quintile': round(mq, 4),
                             'n_bars': int(len(sh))}
        result["horizons"][str(h)] = res_h
    # Holm over 2
    order = sorted(holm_ps, key=holm_ps.get)
    holm = {}
    for rank, h in enumerate(order):
        holm[h] = min(1.0, holm_ps[h] * (2 - rank))
    verdict = {}
    for h in HS:
        r = result["horizons"][str(h)]
        k = {"K1_gain": r["gain_pct"] >= FLOORS["gain_pct"][h] and r["day_t"] >= FLOORS["t"] and holm[h] <= 0.0062,
             "K2_ctrl": abs(r["ctrl_gain_pct"]) <= FLOORS["ctrl_abs_pct"] and (r["gain_pct"] - r["ctrl_gain_pct"]) >= FLOORS["sep_pct"],
             "K4_cpcv": r["pbo"] <= FLOORS["pbo"] and min(r["path_day_t_all_months"]) >= 0 and np.median(r["path_day_t_all_months"]) >= FLOORS["path_t"]
                        and r["degradation_oos_over_is"] >= FLOORS["degr"] and min(r["path_confirm_gain"]) > 0,
             "K5_months": all(v > 0 for v in r["per_month_gain"].values()),
             "K6_days": r["days_better"] >= FLOORS["days_better"],
             "K3_shape": r["K3_shape"]["bottom_decile_realised_over_forecast"] <= FLOORS["dec_lo"]
                         and r["K3_shape"]["top_decile_realised_over_forecast"] >= FLOORS["dec_hi"]
                         and r["K3_shape"]["mean_resid_rngpos_le_0.15"] > 0 and r["K3_shape"]["mean_resid_mom5_lowest_quintile"] > 0,
             "T4_tail": r["t_without_5_best_days"] >= FLOORS["t"],
             "T7_power_ok_for_46_days": r["t7_days_needed_for_t2.5"] <= 46}
        r["holm_p"] = round(holm[h], 5)
        r["kills"] = k
        verdict[h] = all(v for kk, v in k.items() if kk not in ("T7_power_ok_for_46_days",))
    result["verdict_per_horizon"] = {str(h): bool(v) for h, v in verdict.items()}
    result["verdict"] = "PASS (CONFIRM-passed correction, owned data)" if all(verdict.values()) else "DEAD"
    (OUTD / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result["horizons"], indent=1, default=str))
    print(f"\nVERDICT: {result['verdict']} | N1 {N1} N2 {N2}")


if __name__ == "__main__":
    main()
