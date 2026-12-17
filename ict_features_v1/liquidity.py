"""
liquidity.py — liquidity pools and SWEEP CANDIDATES (ICT section C).

Pools (C1/C4) — where stops rest, enumerated as candidate levels:
  - Prior-day high/low (PDH/PDL)            : prior ET date's full-session extremes
  - Prior-RTH high/low (PRDH/PRDL)          : prior date's 09:30-16:00 ET extremes
  - Last confirmed swing high/low           : BSL above / SSL below (from swings.py)
  - Equal highs / equal lows                : >=2 confirmed pivots within eps ticks
                                              (a visible stacked stop cluster)

Sweep candidate (C2) — DECISION-TIME ONLY:
  A sweep is doctrinally "wick through a pool then close back inside, then reverse".
  The reversal is only knowable in the future, so the live feature is the CANDIDATE:
      sweep of a high pool L:  high[t] > L  AND  close[t] < L   (wicked above, closed below)
      sweep of a low pool  L:  low[t]  < L  AND  close[t] > L
  We deliberately do NOT compute the forward-resolved "sweep vs run" label here — that
  is exactly where hindsight bias enters. Resolution belongs to label construction on a
  sealed holdout, never to a live input.

Draw-on-liquidity (C3) proxies are emitted as distances to the nearest opposing pool;
DOL *target selection* is discretionary (flagged) so we expose competing proxies, not a
single hard-coded "the draw".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ict_features_v1 import swings as SW

RTH_START = pd.Timestamp("09:30").time()
RTH_END = pd.Timestamp("16:00").time()


# --------------------------------------------------------------------------- #
# session-derived levels (prior day / prior RTH / running intraday)
# --------------------------------------------------------------------------- #
def session_levels(bars: pd.DataFrame) -> pd.DataFrame:
    """PDH/PDL, PRDH/PRDL (prior RTH), and running intraday high/low.

    Prior-day levels are known from the first bar of the current date (causal).
    Running intraday high/low is the cumulative max/min within date_et up to t.
    Requires columns: date_et, bar_open_et, high, low.
    """
    out = pd.DataFrame(index=bars.index)
    dates = bars["date_et"]
    all_dates = pd.Index(sorted(bars["date_et"].unique()))

    # prior full-day H/L (every date has bars, so the index already spans all dates)
    day = bars.groupby("date_et").agg(dh=("high", "max"), dl=("low", "min"))
    prior = day.reindex(all_dates).shift(1)
    out["pdh"] = dates.map(prior["dh"]).to_numpy()
    out["pdl"] = dates.map(prior["dl"]).to_numpy()

    # prior RTH H/L. Reindex to ALL dates BEFORE shifting so the prior-RTH value for a
    # date depends only on PRIOR dates — never on whether the current date's own RTH
    # bars are present yet (that dependence was a look-ahead the causality test caught).
    tod = bars["bar_open_et"].dt.time
    rth_mask = (tod >= RTH_START) & (tod < RTH_END)
    rth = bars[rth_mask].groupby("date_et").agg(rh=("high", "max"), rl=("low", "min"))
    rth_prior = rth.reindex(all_dates).shift(1)
    out["prdh"] = dates.map(rth_prior["rh"]).to_numpy()
    out["prdl"] = dates.map(rth_prior["rl"]).to_numpy()

    # running intraday extremes (developing, causal)
    out["sess_run_high"] = bars.groupby("date_et")["high"].cummax().to_numpy()
    out["sess_run_low"] = bars.groupby("date_et")["low"].cummin().to_numpy()
    return out


# --------------------------------------------------------------------------- #
# equal highs / lows (clustered confirmed pivots within eps)
# --------------------------------------------------------------------------- #
def equal_levels(bars: pd.DataFrame, pivots: pd.DataFrame, eps: float,
                 lookback: int = 20) -> pd.DataFrame:
    """Per-bar last equal-high / equal-low level + cluster size, carried forward.

    When a confirmed swing high lands within `eps` of one of the previous `lookback`
    confirmed swing highs, that price is an equal-high pool (visible stop cluster).
    Becomes visible at the confirmation bar (causal). eps is in price points.
    """
    n = len(bars)
    eqh_level = np.full(n, np.nan); eql_level = np.full(n, np.nan)
    eqh_count = np.zeros(n, dtype="int32"); eql_count = np.zeros(n, dtype="int32")

    for side, lvl_arr, cnt_arr in (("H", eqh_level, eqh_count),
                                   ("L", eql_level, eql_count)):
        sub = pivots[(pivots["side"] == side) & (pivots["tier"] == 1)]
        sub = sub.sort_values("confirm_idx", kind="mergesort")
        prices = sub["price"].to_numpy(dtype="float64")
        confs = sub["confirm_idx"].to_numpy()
        recent: list[float] = []
        events = []  # (confirm_idx, level, count)
        for p, conf in zip(prices, confs):
            near = [q for q in recent[-lookback:] if abs(q - p) <= eps]
            if near:
                events.append((int(conf), float(p), len(near) + 1))
            recent.append(float(p))
        # carry each cluster level forward from its confirmation bar
        for conf, lvl, cnt in events:
            if conf < n:
                lvl_arr[conf:] = lvl
                cnt_arr[conf:] = cnt

    out = pd.DataFrame(index=bars.index)
    out["eqh_level"] = eqh_level
    out["eql_level"] = eql_level
    out["eqh_count"] = eqh_count
    out["eql_count"] = eql_count
    return out


# --------------------------------------------------------------------------- #
# sweep candidates + draw distances
# --------------------------------------------------------------------------- #
def _sweep_high(high, close, level):
    return np.isfinite(level) & (high > level) & (close < level)


def _sweep_low(low, close, level):
    return np.isfinite(level) & (low < level) & (close > level)


def liquidity_features(bars: pd.DataFrame, tick: float = 0.25, k: int = 2,
                       eps_ticks: float = 4.0, swing_feats: pd.DataFrame | None = None,
                       pivots: pd.DataFrame | None = None) -> pd.DataFrame:
    """Assemble pools, detect sweep candidates, emit draw-on-liquidity distances."""
    high = bars["high"].to_numpy(dtype="float64")
    low = bars["low"].to_numpy(dtype="float64")
    close = bars["close"].to_numpy(dtype="float64")

    if pivots is None:
        pivots = SW.swing_tiers(high, low, k=k, max_tier=1)
    if swing_feats is None:
        swing_feats = SW.swing_features(bars, k=k, max_tier=1)

    sl = session_levels(bars)
    el = equal_levels(bars, pivots, eps=eps_ticks * tick)

    sw_hi = swing_feats["swing_high_t1_price"].to_numpy(dtype="float64")
    sw_lo = swing_feats["swing_low_t1_price"].to_numpy(dtype="float64")

    # pool dictionaries: name -> (level_array, side)  side 'H'=BSL above, 'L'=SSL below
    high_pools = {
        "pdh": sl["pdh"].to_numpy(), "prdh": sl["prdh"].to_numpy(),
        "swing_high": sw_hi, "eqh": el["eqh_level"].to_numpy(),
    }
    low_pools = {
        "pdl": sl["pdl"].to_numpy(), "prdl": sl["prdl"].to_numpy(),
        "swing_low": sw_lo, "eql": el["eql_level"].to_numpy(),
    }

    out = pd.DataFrame(index=bars.index)
    out = pd.concat([out, sl, el], axis=1)

    sweep_hi_any = np.zeros(len(bars), bool)
    sweep_lo_any = np.zeros(len(bars), bool)
    for name, lvl in high_pools.items():
        s = _sweep_high(high, close, lvl)
        out[f"swept_{name}"] = s
        sweep_hi_any |= s
    for name, lvl in low_pools.items():
        s = _sweep_low(low, close, lvl)
        out[f"swept_{name}"] = s
        sweep_lo_any |= s
    out["sweep_high_any"] = sweep_hi_any   # wicked a BSL pool and closed back below
    out["sweep_low_any"] = sweep_lo_any

    # draw-on-liquidity proxies: nearest opposing pool above / below current close
    high_stack = np.vstack([v for v in high_pools.values()]).astype("float64")
    low_stack = np.vstack([v for v in low_pools.values()]).astype("float64")
    above = np.where(high_stack > close[None, :], high_stack, np.nan)
    below = np.where(low_stack < close[None, :], low_stack, np.nan)
    with np.errstate(invalid="ignore"):
        nearest_bsl = np.nanmin(np.where(np.isnan(above), np.inf, above), axis=0)
        nearest_ssl = np.nanmax(np.where(np.isnan(below), -np.inf, below), axis=0)
    nearest_bsl[~np.isfinite(nearest_bsl)] = np.nan
    nearest_ssl[~np.isfinite(nearest_ssl)] = np.nan
    out["nearest_bsl"] = nearest_bsl
    out["nearest_ssl"] = nearest_ssl
    out["dist_to_bsl"] = nearest_bsl - close       # >0, draw above
    out["dist_to_ssl"] = close - nearest_ssl       # >0, draw below
    out["n_bsl_above"] = np.sum(np.isfinite(above), axis=0).astype("int32")
    out["n_ssl_below"] = np.sum(np.isfinite(below), axis=0).astype("int32")
    return out


# --------------------------------------------------------------------------- #
# smoke test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from ict_features_v1 import bars as B

    tf = B.build_timeframes(r"NQ_ohlcv_1s_2026-03.parquet", freqs=("5min",))
    bars5 = tf["5min"]
    feats = liquidity_features(bars5, tick=0.25, k=2, eps_ticks=4.0)
    print("rows", len(feats))
    for c in ["swept_pdh", "swept_pdl", "swept_swing_high", "swept_swing_low",
              "swept_eqh", "swept_eql", "sweep_high_any", "sweep_low_any"]:
        print(f"  {c:18s}: {int(feats[c].sum())}")
    print("  pdh non-null:", f"{feats['pdh'].notna().mean():.1%}")
    print("  mean n_bsl_above / n_ssl_below:",
          f"{feats['n_bsl_above'].mean():.2f} / {feats['n_ssl_below'].mean():.2f}")
    print("  median dist_to_bsl / dist_to_ssl (pts):",
          f"{feats['dist_to_bsl'].median():.1f} / {feats['dist_to_ssl'].median():.1f}")
    print("  equal-high clusters seen:", int((feats['eqh_count'] > 0).any()),
          "max cluster:", int(feats['eqh_count'].max()))
