"""
smt.py — SMT divergence between ES and NQ (ICT H3), the one genuinely ES/NQ-specific
and cross-sectional ICT concept.

Doctrine: two tightly-correlated assets diverge at a key level.
  - Bearish SMT: one index makes a HIGHER high while the other makes a LOWER high.
  - Bullish SMT: one makes a LOWER low while the other makes a HIGHER low.

Mechanical translation (causal):
  For each asset compute, at every bar, the "swing-high trend" = sign of (most recent
  confirmed swing high - the prior confirmed swing high): +1 = higher-high (HH),
  -1 = lower-high (LH). Likewise a swing-low trend for HL/LL. Align ES and NQ on the
  shared ET bar grid. A bearish SMT exists when the two assets' swing-high trends
  DISAGREE (one HH, one LH); bullish SMT when the swing-low trends disagree. An *event*
  fires on the bar where a fresh swing confirmation makes the disagreement newly true.

This uses only confirmed swings of BOTH assets (each already causal) and a time-align
join — no look-ahead. It is an approximation of strict pivot-pairing (it compares each
asset's most recent confirmed swing rather than hand-matching pivot pairs), which is the
standard mechanical SMT and avoids fragile nearest-pivot matching.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ict_features_v1 import swings as SW


def _swing_trend(bars: pd.DataFrame, k: int = 2) -> pd.DataFrame:
    """Per-bar swing-high / swing-low trend (+1 HH/HL, -1 LH/LL, 0 unknown) + fresh flags."""
    sf = SW.swing_features(bars, k=k, max_tier=1)
    sh = sf["swing_high_t1_price"]
    sl = sf["swing_low_t1_price"]

    def trend_and_fresh(series: pd.Series):
        chg = series.ne(series.shift()) & series.notna()
        raw = np.sign(series - series.shift()).where(chg)
        trend = raw.ffill().fillna(0.0)
        fresh = (chg & series.shift().notna()).to_numpy()
        return trend.to_numpy(), fresh

    sh_tr, sh_fresh = trend_and_fresh(sh)
    sl_tr, sl_fresh = trend_and_fresh(sl)
    out = pd.DataFrame(index=bars.index)
    out["sh_trend"] = sh_tr
    out["sl_trend"] = sl_tr
    out["sh_fresh"] = sh_fresh
    out["sl_fresh"] = sl_fresh
    return out


def smt_features(primary_bars: pd.DataFrame, secondary_bars: pd.DataFrame,
                 k: int = 2, primary_name: str = "nq",
                 secondary_name: str = "es") -> pd.DataFrame:
    """SMT features aligned to `primary_bars` (left). Secondary is time-aligned by
    bar_open_et; bars with no secondary match get NaN/False (no divergence asserted).
    """
    p = _swing_trend(primary_bars, k=k)
    s = _swing_trend(secondary_bars, k=k)

    pkey = primary_bars["bar_open_et"].to_numpy()
    skey = secondary_bars["bar_open_et"].to_numpy()
    # map secondary trend onto the primary grid by exact bar_open_et
    s_idx = pd.Series(np.arange(len(secondary_bars)), index=pd.Index(skey))
    s_idx = s_idx[~s_idx.index.duplicated(keep="last")]
    pos = s_idx.reindex(pd.Index(pkey)).to_numpy()
    have = np.isfinite(pos)
    pos_int = np.where(have, np.nan_to_num(pos, nan=0).astype("int64"), 0)

    sec_sh = np.where(have, s["sh_trend"].to_numpy()[pos_int], np.nan)
    sec_sl = np.where(have, s["sl_trend"].to_numpy()[pos_int], np.nan)
    sec_sh_fresh = np.where(have, s["sh_fresh"].to_numpy()[pos_int], False).astype(bool)
    sec_sl_fresh = np.where(have, s["sl_fresh"].to_numpy()[pos_int], False).astype(bool)

    pri_sh = p["sh_trend"].to_numpy()
    pri_sl = p["sl_trend"].to_numpy()

    bear_div = have & (pri_sh != 0) & (sec_sh != 0) & (pri_sh * sec_sh == -1)
    bull_div = have & (pri_sl != 0) & (sec_sl != 0) & (pri_sl * sec_sl == -1)
    bear_event = bear_div & (p["sh_fresh"].to_numpy() | sec_sh_fresh)
    bull_event = bull_div & (p["sl_fresh"].to_numpy() | sec_sl_fresh)

    out = pd.DataFrame(index=primary_bars.index)
    out["smt_aligned"] = have
    out[f"{primary_name}_sh_trend"] = pri_sh
    out[f"{secondary_name}_sh_trend"] = sec_sh
    out[f"{primary_name}_sl_trend"] = pri_sl
    out[f"{secondary_name}_sl_trend"] = sec_sl
    out["smt_bear_diverge"] = bear_div
    out["smt_bull_diverge"] = bull_div
    out["smt_bear_event"] = bear_event
    out["smt_bull_event"] = bull_event
    return out


# --------------------------------------------------------------------------- #
# smoke test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from ict_features_v1 import bars as B

    nq = B.build_timeframes(r"NQ_ohlcv_1s_2026-03.parquet", freqs=("5min",))["5min"]
    es = B.build_timeframes(r"es_data\ES_ohlcv_1s_2026Q1.parquet", freqs=("5min",))["5min"]
    # restrict ES to NQ's date span for a fair overlap
    es = es[es["date_et"].isin(set(nq["date_et"]))].reset_index(drop=True)
    feats = smt_features(nq, es, k=2)
    print("primary rows", len(feats), "| aligned frac:", f"{feats['smt_aligned'].mean():.1%}")
    print("  smt_bear_diverge frac:", f"{feats['smt_bear_diverge'].mean():.1%}")
    print("  smt_bull_diverge frac:", f"{feats['smt_bull_diverge'].mean():.1%}")
    print("  smt_bear_event count:", int(feats['smt_bear_event'].sum()))
    print("  smt_bull_event count:", int(feats['smt_bull_event'].sum()))
    # agreement check: when aligned and both trends known, disagreement should be a minority
    both = feats[(feats['smt_aligned']) & (feats['nq_sh_trend'] != 0) & (feats['es_sh_trend'] != 0)]
    agree = (both['nq_sh_trend'] == both['es_sh_trend']).mean()
    print(f"  ES/NQ swing-high-trend agreement (expect high, tightly correlated): {agree:.1%}")
