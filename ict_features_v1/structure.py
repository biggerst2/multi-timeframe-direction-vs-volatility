"""
structure.py — dealing range / premium-discount and the BOS / MSS / CISD events.

All features are causal (computable at each bar's close) and the discrete events
are *one-shot* (a given reference level fires at most once, on the bar that first
breaks it) so they don't repeat every bar while price holds beyond the level.

Concepts (ICT B2/B3/E2, F1):
  - Dealing range (F1): [last confirmed swing low, last confirmed swing high] of a
    chosen tier. Equilibrium = midpoint. premium = close>EQ (sell zone),
    discount = close<EQ (buy zone). range_pos in [0,1] is the normalised location.
  - BOS (B2): close beyond the active reference swing extreme *in the trend
    direction* (continuation). Emitted as body-close and wick variants.
  - MSS/CHoCH (B3): the first break of the *opposing* reference extreme (reversal).
    MSS = displacement-confirmed; CHoCH = the soft (no-displacement) version. The
    only fuzzy parameter, displacement, is an explicit ATR multiple.
  - CISD (E2): close beyond the OPEN of the first candle of the most recent opposing
    delivery leg. Reference is unambiguous (a leg-start open), so it is the most
    objective reversal trigger.

Displacement is measured against an ATR baseline built from the PRIOR `atr_len`
bars (shifted by one) so a big bar never inflates its own baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ict_features_v1 import swings as SW


# --------------------------------------------------------------------------- #
# ATR baseline (causal, excludes current bar)
# --------------------------------------------------------------------------- #
def atr_prior(bars: pd.DataFrame, length: int = 14) -> pd.Series:
    """Simple-MA ATR over the PRIOR `length` bars (shifted by 1). NaN during warmup."""
    high = bars["high"].to_numpy(dtype="float64")
    low = bars["low"].to_numpy(dtype="float64")
    close = bars["close"].to_numpy(dtype="float64")
    prev_close = np.concatenate(([np.nan], close[:-1]))
    tr = np.maximum.reduce([
        high - low,
        np.abs(high - prev_close),
        np.abs(low - prev_close),
    ])
    tr_s = pd.Series(tr, index=bars.index)
    return tr_s.rolling(length, min_periods=length).mean().shift(1)


# --------------------------------------------------------------------------- #
# dealing range / premium-discount
# --------------------------------------------------------------------------- #
def dealing_range_features(bars: pd.DataFrame, swing_feats: pd.DataFrame,
                           tier: int = 2) -> pd.DataFrame:
    close = bars["close"].to_numpy(dtype="float64")
    hi = swing_feats[f"swing_high_t{tier}_price"].to_numpy(dtype="float64")
    lo = swing_feats[f"swing_low_t{tier}_price"].to_numpy(dtype="float64")

    valid = np.isfinite(hi) & np.isfinite(lo) & (hi > lo)
    eq = np.where(valid, (hi + lo) / 2.0, np.nan)
    width = np.where(valid, hi - lo, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        range_pos = np.where(valid, (close - lo) / width, np.nan)
        eq_dist = np.where(valid, (close - eq) / width, np.nan)  # signed, in range-widths
    pd_state = np.where(~valid, np.nan,
                        np.where(close > eq, 1.0, np.where(close < eq, -1.0, 0.0)))

    out = pd.DataFrame(index=bars.index)
    out[f"range_high_t{tier}"] = hi
    out[f"range_low_t{tier}"] = lo
    out[f"range_eq_t{tier}"] = eq
    out[f"range_width_t{tier}"] = width
    out[f"range_pos_t{tier}"] = range_pos          # 0=at low, 1=at high
    out[f"range_eq_dist_t{tier}"] = eq_dist         # signed distance from EQ
    out[f"pd_state_t{tier}"] = pd_state             # +1 premium, -1 discount
    out[f"range_valid_t{tier}"] = valid
    return out


# --------------------------------------------------------------------------- #
# BOS / MSS / CHoCH automaton (one-shot, causal)
# --------------------------------------------------------------------------- #
def structure_events(bars: pd.DataFrame, swing_feats: pd.DataFrame,
                     atr_series: pd.Series, disp_mult: float = 1.5,
                     ref_tier: int = 1) -> pd.DataFrame:
    """Standard SMC market-structure automaton.

    Reference high = last confirmed tier-`ref_tier` swing high (already causal);
    reference low = last confirmed swing low. A close beyond the reference is a
    break: a continuation break (BOS) if it agrees with the current structure
    direction, a reversal break (MSS/CHoCH) if it opposes it. Each reference level
    fires once. MSS is split into displacement-confirmed (mss_*) vs soft choch_*.
    """
    n = len(bars)
    close = bars["close"].to_numpy(dtype="float64")
    high = bars["high"].to_numpy(dtype="float64")
    low = bars["low"].to_numpy(dtype="float64")
    rng = (high - low)
    ref_hi = swing_feats[f"swing_high_t{ref_tier}_price"].to_numpy(dtype="float64")
    ref_lo = swing_feats[f"swing_low_t{ref_tier}_price"].to_numpy(dtype="float64")
    atr = atr_series.to_numpy(dtype="float64")

    with np.errstate(invalid="ignore", divide="ignore"):
        disp_atr = np.where(np.isfinite(atr) & (atr > 0), rng / atr, np.nan)
    is_disp = np.isfinite(disp_atr) & (disp_atr >= disp_mult)

    structure_dir = np.zeros(n, dtype="int8")
    bos_up = np.zeros(n, bool); bos_dn = np.zeros(n, bool)
    bos_up_wick = np.zeros(n, bool); bos_dn_wick = np.zeros(n, bool)
    mss_up = np.zeros(n, bool); mss_dn = np.zeros(n, bool)
    choch_up = np.zeros(n, bool); choch_dn = np.zeros(n, bool)

    d = 0
    last_up_lvl = np.nan   # last reference-high level already broken upward
    last_dn_lvl = np.nan
    last_up_wick = np.nan
    last_dn_wick = np.nan
    for t in range(n):
        rh = ref_hi[t]
        rl = ref_lo[t]
        # body-close breaks (the doctrinal "close beyond")
        if np.isfinite(rh) and close[t] > rh and not (rh == last_up_lvl):
            last_up_lvl = rh
            if d > 0:
                bos_up[t] = True
            else:
                if is_disp[t]:
                    mss_up[t] = True
                else:
                    choch_up[t] = True
            d = 1
        elif np.isfinite(rl) and close[t] < rl and not (rl == last_dn_lvl):
            last_dn_lvl = rl
            if d < 0:
                bos_dn[t] = True
            else:
                if is_disp[t]:
                    mss_dn[t] = True
                else:
                    choch_dn[t] = True
            d = -1
        # wick breaks (looser; tracked separately, do not change dir)
        if np.isfinite(rh) and high[t] > rh and not (rh == last_up_wick):
            last_up_wick = rh
            bos_up_wick[t] = True
        if np.isfinite(rl) and low[t] < rl and not (rl == last_dn_wick):
            last_dn_wick = rl
            bos_dn_wick[t] = True
        structure_dir[t] = d

    out = pd.DataFrame(index=bars.index)
    out["structure_dir"] = structure_dir
    out["disp_atr"] = disp_atr
    out["is_displacement"] = is_disp
    out["bos_up"] = bos_up
    out["bos_dn"] = bos_dn
    out["bos_up_wick"] = bos_up_wick
    out["bos_dn_wick"] = bos_dn_wick
    out["mss_up"] = mss_up
    out["mss_dn"] = mss_dn
    out["choch_up"] = choch_up
    out["choch_dn"] = choch_dn
    return out


# --------------------------------------------------------------------------- #
# CISD (Change in the State of Delivery)
# --------------------------------------------------------------------------- #
def cisd_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Bullish CISD = close above the OPEN of the first candle of the most recent
    down leg (a maximal run of down candles). Bearish CISD symmetric. One-shot per
    leg reference. Doji candles (close==open) are neutral and break a run.
    """
    n = len(bars)
    o = bars["open"].to_numpy(dtype="float64")
    c = bars["close"].to_numpy(dtype="float64")
    direction = np.sign(c - o).astype("int8")  # +1 up, -1 down, 0 doji

    cisd_up = np.zeros(n, bool)
    cisd_dn = np.zeros(n, bool)
    ref_down_open = np.full(n, np.nan)   # open of first candle of last down leg
    ref_up_open = np.full(n, np.nan)

    cur_down_open = np.nan   # first-candle open of the down run in progress / last completed
    cur_up_open = np.nan
    prev_dir = 0
    fired_up_ref = np.nan    # the down-open level already used for a bullish CISD
    fired_dn_ref = np.nan
    for t in range(n):
        dt = direction[t]
        if dt == -1:
            if prev_dir != -1:          # a new down leg starts
                cur_down_open = o[t]
        elif dt == 1:
            if prev_dir != 1:           # a new up leg starts
                cur_up_open = o[t]
        # references visible at bar t (the most recent opposing-leg start open)
        ref_down_open[t] = cur_down_open
        ref_up_open[t] = cur_up_open
        # bullish CISD: close reclaims the last down-leg's first open
        if np.isfinite(cur_down_open) and c[t] > cur_down_open and not (cur_down_open == fired_up_ref):
            cisd_up[t] = True
            fired_up_ref = cur_down_open
        # bearish CISD: close breaks the last up-leg's first open
        if np.isfinite(cur_up_open) and c[t] < cur_up_open and not (cur_up_open == fired_dn_ref):
            cisd_dn[t] = True
            fired_dn_ref = cur_up_open
        if dt != 0:
            prev_dir = dt

    out = pd.DataFrame(index=bars.index)
    out["cisd_up"] = cisd_up
    out["cisd_dn"] = cisd_dn
    out["cisd_up_ref"] = ref_down_open   # level reclaimed on bullish CISD (entry ref)
    out["cisd_dn_ref"] = ref_up_open
    return out


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def structure_features(bars: pd.DataFrame, k: int = 2, k_higher: int = 1,
                       max_tier: int = 3, range_tier: int = 2, ref_tier: int = 1,
                       atr_len: int = 14, disp_mult: float = 1.5,
                       swing_feats: pd.DataFrame | None = None) -> pd.DataFrame:
    if swing_feats is None:
        swing_feats = SW.swing_features(bars, k=k, k_higher=k_higher, max_tier=max_tier)
    atr_s = atr_prior(bars, length=atr_len)
    dr = dealing_range_features(bars, swing_feats, tier=range_tier)
    ev = structure_events(bars, swing_feats, atr_s, disp_mult=disp_mult, ref_tier=ref_tier)
    ci = cisd_features(bars)
    out = pd.concat([dr, ev, ci], axis=1)
    out["atr_prior"] = atr_s.to_numpy()
    return out


# --------------------------------------------------------------------------- #
# smoke test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from ict_features_v1 import bars as B

    tf = B.build_timeframes(r"NQ_ohlcv_1s_2026-03.parquet", freqs=("5min",))
    bars5 = tf["5min"]
    sf = SW.swing_features(bars5, k=2, max_tier=3)
    feats = structure_features(bars5, swing_feats=sf, range_tier=2, ref_tier=1)
    print("rows", len(feats))
    for col in ["bos_up", "bos_dn", "mss_up", "mss_dn", "choch_up", "choch_dn",
                "cisd_up", "cisd_dn"]:
        print(f"  {col:10s}: {int(feats[col].sum())}")
    print("  premium frac:", f"{(feats['pd_state_t2'] == 1).mean():.1%}")
    print("  discount frac:", f"{(feats['pd_state_t2'] == -1).mean():.1%}")
    print("  median disp_atr:", f"{feats['disp_atr'].median():.2f}")
    # structure_dir should be mostly non-zero after warmup and only +/-1
    print("  structure_dir values:", sorted(pd.unique(feats['structure_dir'])))
