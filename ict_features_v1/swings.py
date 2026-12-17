"""
swings.py — fractal swing points and the ICT STH/ITH/LTH tier hierarchy.

Definitions (ICT B1), made deterministic:
  - A tier-1 swing high (Short-Term High, STH) at bar i is a strict fractal:
        high[i] > high[i-k .. i-1]  AND  high[i] > high[i+1 .. i+k]
    (strict on both flanks; equal highs are NOT pivots — those are the separate
    "equal highs" liquidity concept). Symmetric for swing lows (STL).
  - A tier-2 high (Intermediate-Term High, ITH) is an STH whose price is a strict
    local max among adjacent STHs (flank k_higher). Tier-3 (LTH) applies the same
    rule to ITHs. Symmetric for lows.

Causality — the load-bearing guarantee:
  A pivot at bar i needs k bars to its RIGHT to exist, so it is only *confirmed*
  at bar  confirm_idx = i + k. The per-bar causal features expose, at each bar t,
  only pivots with confirm_idx <= t. Nothing here ever peeks past bar t.
  A tier-n pivot inherits the confirmation time of the right-neighbour pivot that
  completes its flank (so it cannot be "known" before that neighbour confirms).

This module operates on one timeframe's bar array (ordered, positional index).
Segmentation across the contract roll / date boundaries is the caller's choice;
nothing here resets state implicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SIDES = ("H", "L")


# --------------------------------------------------------------------------- #
# strict fractal extrema (vectorised; loops only k times)
# --------------------------------------------------------------------------- #
def _local_extrema(v: np.ndarray, k: int, kind: str) -> np.ndarray:
    """Strict local max/min with flank k. Edges (first/last k) are never pivots."""
    n = len(v)
    mask = np.zeros(n, dtype=bool)
    if n < 2 * k + 1:
        return mask
    if kind == "max":
        left = np.full(n, -np.inf)
        right = np.full(n, -np.inf)
        for s in range(1, k + 1):
            left[s:] = np.maximum(left[s:], v[:-s])
            right[:-s] = np.maximum(right[:-s], v[s:])
        mask = (v > left) & (v > right)
    else:
        left = np.full(n, np.inf)
        right = np.full(n, np.inf)
        for s in range(1, k + 1):
            left[s:] = np.minimum(left[s:], v[:-s])
            right[:-s] = np.minimum(right[:-s], v[s:])
        mask = (v < left) & (v < right)
    mask[:k] = False
    mask[-k:] = False
    return mask


# --------------------------------------------------------------------------- #
# pivot extraction across tiers
# --------------------------------------------------------------------------- #
def swing_tiers(
    high: np.ndarray,
    low: np.ndarray,
    k: int = 2,
    k_higher: int = 1,
    max_tier: int = 3,
) -> pd.DataFrame:
    """Return all pivots (tiers 1..max_tier, both sides) as a tidy frame.

    Columns: bar_idx, side ('H'/'L'), price, confirm_idx, tier.
    """
    high = np.asarray(high, dtype="float64")
    low = np.asarray(low, dtype="float64")
    rows: list[dict] = []

    # tier 1
    for side, v in (("H", high), ("L", low)):
        mask = _local_extrema(v, k, "max" if side == "H" else "min")
        for i in np.where(mask)[0]:
            rows.append({"bar_idx": int(i), "side": side, "price": float(v[i]),
                         "confirm_idx": int(i) + k, "tier": 1})

    # higher tiers, recursively on the previous tier's pivots
    for tier in range(2, max_tier + 1):
        for side in SIDES:
            prev = sorted(
                (r for r in rows if r["side"] == side and r["tier"] == tier - 1),
                key=lambda r: r["bar_idx"],
            )
            if len(prev) < 2 * k_higher + 1:
                continue
            vals = np.array([p["price"] for p in prev], dtype="float64")
            mask = _local_extrema(vals, k_higher, "max" if side == "H" else "min")
            for j in np.where(mask)[0]:
                p = prev[j]
                right_neighbor = prev[j + k_higher]
                rows.append({
                    "bar_idx": p["bar_idx"], "side": side, "price": p["price"],
                    "confirm_idx": max(p["confirm_idx"], right_neighbor["confirm_idx"]),
                    "tier": tier,
                })

    cols = ["bar_idx", "side", "price", "confirm_idx", "tier"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return (pd.DataFrame(rows)[cols]
            .sort_values(["tier", "side", "bar_idx"], kind="mergesort")
            .reset_index(drop=True))


# --------------------------------------------------------------------------- #
# per-bar causal accessors
# --------------------------------------------------------------------------- #
def _last_confirmed(n: int, sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a single (side,tier) pivot subset, return per-bar arrays of the most
    recently CONFIRMED pivot: (price, bar_idx, age). NaN / -1 before the first.

    'Most recent' = pivot with the greatest confirm_idx that is <= t. Pivots are
    ordered by confirm_idx; ties resolved by bar_idx (later wins) for determinism.
    """
    price = np.full(n, np.nan)
    pbar = np.full(n, -1, dtype="int64")
    age = np.full(n, np.nan)
    if sub.empty:
        return price, pbar, age
    s = sub.sort_values(["confirm_idx", "bar_idx"], kind="mergesort")
    conf = s["confirm_idx"].to_numpy()
    pr = s["price"].to_numpy()
    bi = s["bar_idx"].to_numpy()
    t = np.arange(n)
    # index into the sorted-by-confirm list of the last pivot with confirm<=t
    pos = np.searchsorted(conf, t, side="right") - 1
    valid = pos >= 0
    price[valid] = pr[pos[valid]]
    pbar[valid] = bi[pos[valid]]
    age[valid] = t[valid] - bi[pos[valid]]
    return price, pbar, age


def swing_features(
    bars: pd.DataFrame,
    k: int = 2,
    k_higher: int = 1,
    max_tier: int = 3,
    high_col: str = "high",
    low_col: str = "low",
) -> pd.DataFrame:
    """Per-bar causal swing features aligned 1:1 to `bars` (RangeIndex assumed).

    For each tier in 1..max_tier and each side, emits:
      swing_high_t{tier}_price / _baridx / _age   (last CONFIRMED tier-{tier} STH/ITH/LTH)
      swing_low_t{tier}_price  / _baridx / _age
    Plus is_swing_high_t1 / is_swing_low_t1 booleans at the *geometric* pivot bar
    (useful for plotting/labels; these are NOT causal-at-bar-i — a pivot at bar i is
    only confirmed at i+k, which the _age/_price accessors above respect).
    """
    n = len(bars)
    high = bars[high_col].to_numpy(dtype="float64")
    low = bars[low_col].to_numpy(dtype="float64")
    pivots = swing_tiers(high, low, k=k, k_higher=k_higher, max_tier=max_tier)

    out = pd.DataFrame(index=bars.index)
    for tier in range(1, max_tier + 1):
        for side, name in (("H", "high"), ("L", "low")):
            sub = pivots[(pivots["side"] == side) & (pivots["tier"] == tier)]
            price, pbar, age = _last_confirmed(n, sub)
            out[f"swing_{name}_t{tier}_price"] = price
            out[f"swing_{name}_t{tier}_baridx"] = pbar
            out[f"swing_{name}_t{tier}_age"] = age

    # geometric pivot markers (tier 1) — for visualization / label construction only
    is_h = np.zeros(n, bool)
    is_l = np.zeros(n, bool)
    t1 = pivots[pivots["tier"] == 1]
    is_h[t1[t1["side"] == "H"]["bar_idx"].to_numpy()] = True
    is_l[t1[t1["side"] == "L"]["bar_idx"].to_numpy()] = True
    out["is_swing_high_t1"] = is_h
    out["is_swing_low_t1"] = is_l
    return out


# --------------------------------------------------------------------------- #
# smoke test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from ict_features_v1 import bars as B

    tf = B.build_timeframes(r"NQ_ohlcv_1s_2026-03.parquet", freqs=("30min",))
    bars30 = tf["30min"]
    piv = swing_tiers(bars30["high"].to_numpy(), bars30["low"].to_numpy(), k=2, max_tier=3)
    print("pivot counts by tier/side:")
    print(piv.groupby(["tier", "side"]).size().to_string())
    feats = swing_features(bars30, k=2, max_tier=3)
    print("\nfeature columns:", [c for c in feats.columns if "t1" in c][:6], "...")
    # causal sanity: last confirmed swing-high age is never negative
    age = feats["swing_high_t1_age"].dropna()
    print(f"min swing_high_t1_age (must be >=0): {age.min()}")
    print(f"non-null last-STH rows: {feats['swing_high_t1_price'].notna().mean():.1%}")
