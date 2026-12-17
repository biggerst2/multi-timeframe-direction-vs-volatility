"""
battery.py — run the full good-trade gate battery on a candidate and return a verdict.

Usage:
    from trade_gates import battery as TG
    from trade_gates import controls as C
    label = C.fixed_horizon_label(bars, horizon=12, cost_ticks=1.5)
    rep = TG.run_battery(
        bars, trade_idx, trade_dir, label,
        vol_col="sigma_fwd_60", date_col="date_et",
        payer_hypothesis="vol risk premium: option sellers pay me to bear overnight gap risk",
        cost_floor_ticks=3.0, n_trials=12, session_col="in_session")

A candidate PASSES only if every HARD gate passes. The verdict is conjunctive on purpose:
a real edge clears all of them; a phantom fails at least one (usually vol-matched or cost).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ict_features_v1.stats_gates import (cscv_pbo, deflated_sharpe, bh_fdr,
                                         per_trade_sharpe)
from trade_gates import controls as C


def _tstat(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return 0.0, 1.0, len(x)
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    return float(t), float(stats.t.sf(t, len(x) - 1)), len(x)


def run_battery(bars: pd.DataFrame, trade_idx, trade_dir, label_fn, *,
                vol_col: str, date_col: str = "date_et",
                payer_hypothesis: str, cost_floor_ticks: float = 3.0,
                n_trials: int = 1, horizon: int = 12,
                session_col: str | None = None,
                config_labels=None, seed: int = 0, nboot: int = 2000,
                dollar_per_tick: float = 5.0) -> dict:
    # ---- gate 1: nameable payer (hard requirement, not automatable) ----
    if not isinstance(payer_hypothesis, str) or len(payer_hypothesis.strip()) < 12:
        raise ValueError("payer_hypothesis required: name who systematically pays you and why "
                         "(>=12 chars). If you can't, you don't have a trade.")

    rng = np.random.RandomState(seed)
    trade_idx = np.asarray(trade_idx, dtype="int64")
    trade_dir = np.asarray(trade_dir, dtype="int64")
    net = label_fn(trade_idx, trade_dir)
    ok = np.isfinite(net)
    trade_idx, trade_dir, net = trade_idx[ok], trade_dir[ok], net[ok]
    dates = bars[date_col].to_numpy()[trade_idx]
    if "bar_open_et" in bars.columns:
        period = pd.PeriodIndex(
            pd.to_datetime(bars["bar_open_et"].to_numpy()[trade_idx]), freq="M").astype(str)
    else:
        period = np.array([str(d) for d in dates])  # opaque fallback
    pool = C.eligible_pool(bars, horizon, session_col)

    rep = {"payer_hypothesis": payer_hypothesis.strip(), "n_trades": int(len(net)),
           "mean_net_ticks": round(float(np.nanmean(net)), 2),
           "median_net_ticks": round(float(np.nanmedian(net)), 2),
           "usd_per_trade": round(float(np.nanmean(net)) * dollar_per_tick, 2),
           "pct_positive": round(float((net > 0).mean()), 3)}
    t, p, n = _tstat(net)
    rep["t_stat"] = round(t, 2); rep["p_one_sided"] = round(p, 4)

    # ---- gate 2: cost floor ----
    rep["G_cost"] = {"mean_net": rep["mean_net_ticks"], "cost_floor": cost_floor_ticks,
                     "t": round(t, 2),
                     "pass": bool(np.nanmean(net) > cost_floor_ticks and t > 2)}

    # ---- gate 3: random-entry null ----
    rnd = C.random_control(label_fn, pool, len(net), trade_dir, rng, nboot)
    rep["G_random"] = {"real": rep["mean_net_ticks"], "null_mean": round(float(rnd.mean()), 2),
                       "p": round(float(np.mean(rnd >= np.nanmean(net))), 4),
                       "pass": bool(np.mean(rnd >= np.nanmean(net)) < 0.05)}

    # ---- gate 4: time-of-day-matched null ----
    if "bar_open_et" in bars.columns:
        tm = C.time_matched_control(label_fn, bars, trade_idx, trade_dir, pool, rng, nboot)
        rep["G_time_matched"] = {"null_mean": round(float(tm.mean()), 2),
                                 "p": round(float(np.mean(tm >= np.nanmean(net))), 4),
                                 "pass": bool(np.mean(tm >= np.nanmean(net)) < 0.05)}

    # ---- gate 5: VOL-STATE-matched null (headline: edge vs regime beta) ----
    vm = C.vol_matched_control(label_fn, bars, trade_idx, trade_dir, pool, vol_col, rng,
                               nbuckets=5, nboot=nboot)
    rep["G_vol_matched"] = {"null_mean": round(float(vm.mean()), 2),
                            "real": rep["mean_net_ticks"],
                            "p": round(float(np.mean(vm >= np.nanmean(net))), 4),
                            "pass": bool(np.mean(vm >= np.nanmean(net)) < 0.05),
                            "note": "does candidate beat same-vol-state, same-side random entries?"}

    # ---- gate 6: concentration / fragility ----
    dfd = pd.DataFrame({"date": dates, "net": net})
    perday = dfd.groupby("date")["net"].sum().sort_values(ascending=False)
    total = net.sum()
    days = dfd["date"].unique()
    by_day = {d: dfd[dfd.date == d]["net"].to_numpy() for d in days}
    boot = np.array([np.concatenate([by_day[d] for d in rng.choice(days, len(days), replace=True)]).mean()
                     for _ in range(nboot)])
    top5_share = float(perday.iloc[:5].sum() / total) if total != 0 else np.nan
    drop5 = float(dfd[~dfd.date.isin(set(perday.index[:5]))]["net"].mean())
    ci_lo = float(np.percentile(boot, 2.5))
    rep["G_concentration"] = {
        "n_days": int(len(days)), "top5_day_share": round(top5_share, 3),
        "mean_drop_top5": round(drop5, 2),
        "dayblock_boot_CI95": [round(ci_lo, 2), round(float(np.percentile(boot, 97.5)), 2)],
        "pass": bool(ci_lo > 0 and drop5 > 0 and (not np.isfinite(top5_share) or top5_share < 0.6))}

    # ---- gate 7: per-period stability ----
    dfd["period"] = period
    pm = dfd.groupby("period")["net"].mean()
    rep["G_stability"] = {"periods_positive": int((pm > 0).sum()), "n_periods": int(pm.shape[0]),
                          "worst_period": round(float(pm.min()), 2),
                          "pass": bool((pm > 0).mean() >= 0.6)}

    # ---- gate 8: deflated Sharpe (researcher DoF) ----
    if config_labels is not None:
        fam_sr = [per_trade_sharpe(net[np.asarray(config_labels) == c])
                  for c in np.unique(config_labels)]
        sr_trials = np.array(fam_sr)
        n_eff_trials = max(n_trials, len(sr_trials))
    else:
        sr_trials = np.array([per_trade_sharpe(net)])
        n_eff_trials = n_trials
    # deflate against a null spread scaled by the declared trial count
    if len(sr_trials) < 2:
        sr_trials = np.array([0.0, per_trade_sharpe(net)] + [0.0] * max(0, n_eff_trials - 2))
    d = deflated_sharpe(net, sr_trials)
    rep["G_dsr"] = {"sharpe": round(d["sr"], 3), "sr0": round(d["sr0"], 3),
                    "dsr": None if not np.isfinite(d["dsr"]) else round(d["dsr"], 3),
                    "n_trials_declared": n_trials, "pass": bool(d["significant"])}

    # ---- optional gate 9: PBO + BH-FDR across a config family ----
    if config_labels is not None:
        cfgs = np.unique(config_labels)
        # PBO with calendar-month blocks x config means
        months = period
        mset = sorted(set(months))
        if len(mset) % 2 == 1:
            mset = mset[:-1]
        perf = np.full((len(mset), len(cfgs)), np.nan)
        for bi, m in enumerate(mset):
            for ci, c in enumerate(cfgs):
                v = net[(months == m) & (np.asarray(config_labels)[ok] == c)] if len(config_labels) == len(ok) else net[(months == m)]
                if len(v):
                    perf[bi, ci] = np.nanmean(v)
        pbo = cscv_pbo(perf)
        rep["G_pbo"] = {"pbo": None if not np.isfinite(pbo["pbo"]) else round(pbo["pbo"], 3),
                        "pass": bool(np.isfinite(pbo["pbo"]) and pbo["pbo"] < 0.5)}
        pv = np.array([_tstat(net[np.asarray(config_labels) == c])[1] for c in cfgs])
        rep["G_fdr"] = {"pass": bool(bh_fdr(pv, 0.10).any())}

    # ---- sizing-to-uncertainty (output, not a gate) ----
    sr = per_trade_sharpe(net)
    se_sr = (1 + 0.5 * sr**2) / np.sqrt(max(len(net), 2))     # Lo (2002) Sharpe SE
    sr_lb = sr - 1.96 * se_sr
    rep["sizing"] = {"per_trade_sharpe": round(float(sr), 3),
                     "sharpe_se": round(float(se_sr), 3),
                     "sharpe_95lb": round(float(sr_lb), 3),
                     "frac_kelly_on_lower_bound": round(float(max(sr_lb, 0.0) / max(sr, 1e-9)), 3),
                     "note": "size on the 95% lower-bound Sharpe, not the point estimate (Wiecki R^2<0.025)"}

    # ---- verdict ----
    hard = [k for k in rep if k.startswith("G_")]
    passed = sum(rep[k]["pass"] for k in hard)
    rep["gates_passed"] = f"{passed}/{len(hard)}"
    rep["verdict"] = "GOOD TRADE (edge survives)" if passed == len(hard) else f"REJECT ({passed}/{len(hard)})"
    rep["hard_gates"] = hard
    return rep


def print_scorecard(rep: dict) -> None:
    print(f"\n=== TRADE-GATE SCORECARD ===")
    print(f"  payer: {rep['payer_hypothesis']}")
    print(f"  {rep['n_trades']} trades | mean {rep['mean_net_ticks']:+}t (${rep['usd_per_trade']}/trade) "
          f"median {rep['median_net_ticks']:+}t | {rep['pct_positive']*100:.0f}% pos | t={rep['t_stat']}")
    for g in rep["hard_gates"]:
        body = {k: v for k, v in rep[g].items() if k != "pass"}
        print(f"  {'PASS' if rep[g]['pass'] else 'FAIL'}  {g}: {body}")
    s = rep["sizing"]
    print(f"  sizing: Sharpe {s['per_trade_sharpe']} (95% lb {s['sharpe_95lb']}) -> "
          f"frac-Kelly {s['frac_kelly_on_lower_bound']}")
    print(f"  VERDICT: {rep['verdict']}")
