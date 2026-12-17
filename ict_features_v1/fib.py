"""
fib.py — Optimal Trade Entry (OTE) and ICT fib levels (ICT F2).

The current impulse leg is anchored on the two most recent CONFIRMED swings:
  - if the swing HIGH is the more recent pivot -> bullish leg (low -> high), and price
    is now pulling back DOWN; retracement r = (H - close) / (H - L), r=0 at H, r=1 at L.
    OTE-long zone = r in [0.62, 0.79], sweet spot 0.705.
  - if the swing LOW is more recent -> bearish leg (high -> low), pullback UP;
    r = (close - L) / (H - L). OTE-short zone = r in [0.62, 0.79].

All inputs (confirmed swings + current close) are causal, so OTE is causal.
Leg selection (which impulse) is the one tunable judgement; we fix it to "most
recent confirmed swing pair" and expose the raw retracement so a model can re-weight.

Also emits the ICT std-deviation projection targets (-1.0, -2.0) beyond the leg —
objective price levels used as draw targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ict_features_v1 import swings as SW

OTE_LOW, OTE_HIGH, OTE_SWEET = 0.62, 0.79, 0.705
FIB_RETR = (0.5, 0.62, 0.705, 0.79)
PROJ = (-1.0, -2.0)  # std-dev projection multiples beyond the leg


def ote_features(bars: pd.DataFrame, k: int = 2,
                 swing_feats: pd.DataFrame | None = None) -> pd.DataFrame:
    if swing_feats is None:
        swing_feats = SW.swing_features(bars, k=k, max_tier=1)
    close = bars["close"].to_numpy(dtype="float64")
    H = swing_feats["swing_high_t1_price"].to_numpy(dtype="float64")
    L = swing_feats["swing_low_t1_price"].to_numpy(dtype="float64")
    hbar = swing_feats["swing_high_t1_baridx"].to_numpy()
    lbar = swing_feats["swing_low_t1_baridx"].to_numpy()

    n = len(bars)
    valid = np.isfinite(H) & np.isfinite(L) & (H > L) & (hbar >= 0) & (lbar >= 0)
    bullish_leg = valid & (hbar > lbar)   # high is the more recent pivot
    bearish_leg = valid & (lbar > hbar)

    width = np.where(valid, H - L, np.nan)
    retr = np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        retr = np.where(bullish_leg, (H - close) / width,
                        np.where(bearish_leg, (close - L) / width, np.nan))

    ote_dir = np.where(bullish_leg, 1, np.where(bearish_leg, -1, 0)).astype("int8")
    in_ote = np.isfinite(retr) & (retr >= OTE_LOW) & (retr <= OTE_HIGH)
    dist_705 = np.abs(retr - OTE_SWEET)

    out = pd.DataFrame(index=bars.index)
    out["ote_dir"] = ote_dir
    out["leg_high"] = np.where(valid, H, np.nan)
    out["leg_low"] = np.where(valid, L, np.nan)
    out["ote_retr"] = retr
    out["in_ote"] = in_ote
    out["ote_dist_705"] = dist_705

    # explicit fib price levels (anchored per leg direction)
    for r in FIB_RETR:
        lvl = np.where(bullish_leg, H - r * width,
                       np.where(bearish_leg, L + r * width, np.nan))
        out[f"fib_{int(r*1000):03d}"] = lvl   # fib_500, fib_620, fib_705, fib_790
    # std-dev projection targets beyond the leg (draw targets)
    for p in PROJ:
        # bullish leg projects DOWN below L (continuation of pullback->expansion);
        # ICT projections extend in the impulse direction: bullish -> above H.
        lvl = np.where(bullish_leg, H + abs(p) * width,
                       np.where(bearish_leg, L - abs(p) * width, np.nan))
        out[f"proj_{abs(int(p*10)):02d}"] = lvl  # proj_10 (-1.0), proj_20 (-2.0)
    return out
