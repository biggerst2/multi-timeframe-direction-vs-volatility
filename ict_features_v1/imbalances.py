"""
imbalances.py — FVG, IFVG, volume imbalance, BPR (ICT section D).

FVG (D1) — the cleanest ICT primitive. Three-candle imbalance detected at the
THIRD candle (index i, referencing i-2):
    bullish:  low[i]  > high[i-2]   -> gap zone [high[i-2], low[i]]
    bearish:  high[i] < low[i-2]    -> gap zone [high[i],  low[i-2]]
CE (consequent encroachment) = zone midpoint, the most reactive level.
Formation is known at bar i's close -> causal.

Fill state is tracked by a single causal streaming pass:
  - a bullish (support) gap is touched when low<=top, CE-tagged when low<=ce,
    and mitigated (removed) when low<=bottom;
  - a bearish (resistance) gap is touched when high>=bottom, CE when high>=ce,
    mitigated when high>=top.

IFVG (D2): when an active FVG is violated by a *body close* through its far edge,
its polarity flips and the zone becomes S/R from the other side (a retest entry).

Volume imbalance (D3): a 2-candle BODY gap whose wicks still overlap (urgency, but
not a full FVG). BPR: the overlap of an opposing bullish+bearish FVG (strong zone).

Independent prior to keep in mind (edgeful, YM 30m): most intraday FVGs do NOT
fill same session -> treat unfilled-FVG distance as an S/R feature, not a target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# vectorised formation detectors
# --------------------------------------------------------------------------- #
def fvg_formation(bars: pd.DataFrame) -> pd.DataFrame:
    """Per-bar FVG formation flags + the newly-formed zone (bull/bear)."""
    high = bars["high"].to_numpy(dtype="float64")
    low = bars["low"].to_numpy(dtype="float64")
    n = len(bars)
    bull = np.zeros(n, bool); bear = np.zeros(n, bool)
    bull_bot = np.full(n, np.nan); bull_top = np.full(n, np.nan)
    bear_bot = np.full(n, np.nan); bear_top = np.full(n, np.nan)
    if n >= 3:
        bm = low[2:] > high[:-2]
        idx = np.where(bm)[0] + 2
        bull[idx] = True
        bull_bot[idx] = high[idx - 2]
        bull_top[idx] = low[idx]
        rm = high[2:] < low[:-2]
        idx = np.where(rm)[0] + 2
        bear[idx] = True
        bear_top[idx] = low[idx - 2]
        bear_bot[idx] = high[idx]
    out = pd.DataFrame(index=bars.index)
    out["fvg_bull_new"] = bull
    out["fvg_bear_new"] = bear
    out["fvg_bull_new_bot"] = bull_bot
    out["fvg_bull_new_top"] = bull_top
    out["fvg_bear_new_bot"] = bear_bot
    out["fvg_bear_new_top"] = bear_top
    return out


def volume_imbalance(bars: pd.DataFrame) -> pd.DataFrame:
    """2-candle body gap with overlapping wicks (ICT volume imbalance)."""
    o = bars["open"].to_numpy(dtype="float64")
    c = bars["close"].to_numpy(dtype="float64")
    high = bars["high"].to_numpy(dtype="float64")
    low = bars["low"].to_numpy(dtype="float64")
    n = len(bars)
    bull = np.zeros(n, bool); bear = np.zeros(n, bool)
    if n >= 2:
        body_lo = np.minimum(o, c); body_hi = np.maximum(o, c)
        # bullish: this body sits above prior body, but wicks overlap (no full FVG)
        bull[1:] = (body_lo[1:] > body_hi[:-1]) & (low[1:] <= high[:-1])
        bear[1:] = (body_hi[1:] < body_lo[:-1]) & (high[1:] >= low[:-1])
    out = pd.DataFrame(index=bars.index)
    out["vol_imb_bull_new"] = bull
    out["vol_imb_bear_new"] = bear
    return out


# --------------------------------------------------------------------------- #
# causal streaming tracker: fills, nearest zones, IFVG conversion, BPR
# --------------------------------------------------------------------------- #
def fvg_tracker(bars: pd.DataFrame, form: pd.DataFrame | None = None,
                max_age: int | None = None) -> pd.DataFrame:
    """Single causal pass tracking active FVGs / IFVGs and emitting per-bar features.

    `max_age` (bars) prunes gaps older than that many bars from the active set. This
    only drops far/old gaps that can never be the *nearest* unfilled one, so it bounds
    memory and the BPR cost without changing the emitted nearest-zone features.

    Emitted columns (all causal at bar t):
      n_active_bull_fvg, n_active_bear_fvg
      bull_fvg_ce / bull_fvg_top / bull_fvg_bot / bull_fvg_age / bull_fvg_dist  (nearest-by-|CE-close|)
      bear_fvg_ce / bear_fvg_top / bear_fvg_bot / bear_fvg_age / bear_fvg_dist
      inside_bull_fvg, inside_bear_fvg
      ifvg_bull_new, ifvg_bear_new, n_active_bull_ifvg, n_active_bear_ifvg
      ifvg_bull_dist, ifvg_bear_dist            (signed CE-close to nearest IFVG)
      bpr_present, bpr_ce, bpr_dist             (nearest opposing-FVG overlap)
    """
    if form is None:
        form = fvg_formation(bars)
    n = len(bars)
    high = bars["high"].to_numpy(dtype="float64")
    low = bars["low"].to_numpy(dtype="float64")
    close = bars["close"].to_numpy(dtype="float64")

    bbn = form["fvg_bull_new"].to_numpy()
    brn = form["fvg_bear_new"].to_numpy()
    bb_bot = form["fvg_bull_new_bot"].to_numpy()
    bb_top = form["fvg_bull_new_top"].to_numpy()
    br_bot = form["fvg_bear_new_bot"].to_numpy()
    br_top = form["fvg_bear_new_top"].to_numpy()

    # active gaps: each a dict(bot, top, ce, formed)
    bull_fvg: list[dict] = []
    bear_fvg: list[dict] = []
    bull_ifvg: list[dict] = []
    bear_ifvg: list[dict] = []

    cols = {c: np.full(n, np.nan) for c in [
        "bull_fvg_ce", "bull_fvg_top", "bull_fvg_bot", "bull_fvg_age", "bull_fvg_dist",
        "bear_fvg_ce", "bear_fvg_top", "bear_fvg_bot", "bear_fvg_age", "bear_fvg_dist",
        "ifvg_bull_dist", "ifvg_bear_dist", "bpr_ce", "bpr_dist"]}
    cnt = {c: np.zeros(n, dtype="int32") for c in [
        "n_active_bull_fvg", "n_active_bear_fvg",
        "n_active_bull_ifvg", "n_active_bear_ifvg"]}
    flag = {c: np.zeros(n, bool) for c in [
        "inside_bull_fvg", "inside_bear_fvg",
        "ifvg_bull_new", "ifvg_bear_new", "bpr_present"]}

    def _nearest(active, t):
        if not active:
            return None
        return min(active, key=lambda g: abs(g["ce"] - close[t]))

    for t in range(n):
        h, l, c = high[t], low[t], close[t]

        # 1) update bullish (support) FVGs with this bar's extremes / body close
        still = []
        for g in bull_fvg:
            if c < g["bot"]:                       # body close-through -> flip to bear IFVG
                bear_ifvg.append({"bot": g["bot"], "top": g["top"],
                                  "ce": g["ce"], "formed": t})
                flag["ifvg_bear_new"][t] = True
            elif l <= g["bot"]:                    # wick mitigation -> filled, drop
                pass
            else:
                still.append(g)
        bull_fvg = still

        # 2) update bearish (resistance) FVGs
        still = []
        for g in bear_fvg:
            if c > g["top"]:
                bull_ifvg.append({"bot": g["bot"], "top": g["top"],
                                  "ce": g["ce"], "formed": t})
                flag["ifvg_bull_new"][t] = True
            elif h >= g["top"]:
                pass
            else:
                still.append(g)
        bear_fvg = still

        # 3) update IFVGs (drop when fully traded through by body close)
        bull_ifvg = [g for g in bull_ifvg if not (c < g["bot"])]
        bear_ifvg = [g for g in bear_ifvg if not (c > g["top"])]

        # 3b) age-prune (bounds memory / BPR cost; never affects the nearest gap)
        if max_age is not None:
            bull_fvg = [g for g in bull_fvg if t - g["formed"] <= max_age]
            bear_fvg = [g for g in bear_fvg if t - g["formed"] <= max_age]
            bull_ifvg = [g for g in bull_ifvg if t - g["formed"] <= max_age]
            bear_ifvg = [g for g in bear_ifvg if t - g["formed"] <= max_age]

        # 4) emit nearest-zone features (state AFTER fills, BEFORE adding this bar's new gap)
        gb = _nearest(bull_fvg, t)
        if gb is not None:
            cols["bull_fvg_ce"][t] = gb["ce"]; cols["bull_fvg_top"][t] = gb["top"]
            cols["bull_fvg_bot"][t] = gb["bot"]; cols["bull_fvg_age"][t] = t - gb["formed"]
            cols["bull_fvg_dist"][t] = gb["ce"] - c
            flag["inside_bull_fvg"][t] = (l <= gb["top"]) and (h >= gb["bot"])
        ge = _nearest(bear_fvg, t)
        if ge is not None:
            cols["bear_fvg_ce"][t] = ge["ce"]; cols["bear_fvg_top"][t] = ge["top"]
            cols["bear_fvg_bot"][t] = ge["bot"]; cols["bear_fvg_age"][t] = t - ge["formed"]
            cols["bear_fvg_dist"][t] = ge["ce"] - c
            flag["inside_bear_fvg"][t] = (l <= ge["top"]) and (h >= ge["bot"])
        gbi = _nearest(bull_ifvg, t)
        if gbi is not None:
            cols["ifvg_bull_dist"][t] = gbi["ce"] - c
        gei = _nearest(bear_ifvg, t)
        if gei is not None:
            cols["ifvg_bear_dist"][t] = gei["ce"] - c

        # 5) BPR: nearest overlap between an active bull and bear FVG
        best = None; best_d = np.inf
        for a in bull_fvg:
            for b in bear_fvg:
                lo = max(a["bot"], b["bot"]); hi = min(a["top"], b["top"])
                if hi > lo:
                    ce = (lo + hi) / 2.0
                    d = abs(ce - c)
                    if d < best_d:
                        best_d = d; best = ce
        if best is not None:
            flag["bpr_present"][t] = True
            cols["bpr_ce"][t] = best; cols["bpr_dist"][t] = best - c

        cnt["n_active_bull_fvg"][t] = len(bull_fvg)
        cnt["n_active_bear_fvg"][t] = len(bear_fvg)
        cnt["n_active_bull_ifvg"][t] = len(bull_ifvg)
        cnt["n_active_bear_ifvg"][t] = len(bear_ifvg)

        # 6) finally, register a gap that FORMED at this bar (visible from next bar)
        if bbn[t]:
            bull_fvg.append({"bot": bb_bot[t], "top": bb_top[t],
                             "ce": (bb_bot[t] + bb_top[t]) / 2.0, "formed": t})
        if brn[t]:
            bear_fvg.append({"bot": br_bot[t], "top": br_top[t],
                             "ce": (br_bot[t] + br_top[t]) / 2.0, "formed": t})

    out = pd.DataFrame(index=bars.index)
    for d in (cols, cnt, flag):
        for c_, v in d.items():
            out[c_] = v
    return out


def imbalance_features(bars: pd.DataFrame, max_age: int | None = None) -> pd.DataFrame:
    form = fvg_formation(bars)
    vi = volume_imbalance(bars)
    track = fvg_tracker(bars, form=form, max_age=max_age)
    return pd.concat([form, vi, track], axis=1)


# --------------------------------------------------------------------------- #
# smoke test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from ict_features_v1 import bars as B

    tf = B.build_timeframes(r"NQ_ohlcv_1s_2026-03.parquet", freqs=("5min",))
    bars5 = tf["5min"]
    feats = imbalance_features(bars5)
    print("rows", len(feats))
    print("  bull FVGs formed:", int(feats["fvg_bull_new"].sum()))
    print("  bear FVGs formed:", int(feats["fvg_bear_new"].sum()))
    print("  vol-imb bull/bear:", int(feats["vol_imb_bull_new"].sum()),
          int(feats["vol_imb_bear_new"].sum()))
    print("  IFVG bull/bear formed:", int(feats["ifvg_bull_new"].sum()),
          int(feats["ifvg_bear_new"].sum()))
    print("  BPR present frac:", f"{feats['bpr_present'].mean():.1%}")
    print("  mean active bull/bear FVGs:",
          f"{feats['n_active_bull_fvg'].mean():.1f}",
          f"{feats['n_active_bear_fvg'].mean():.1f}")
    print("  inside bull/bear FVG frac:",
          f"{feats['inside_bull_fvg'].mean():.1%}",
          f"{feats['inside_bear_fvg'].mean():.1%}")
    # same-session fill rate sanity (compare to edgeful ~30% intraday fill)
    print("  median bull_fvg_age (bars):", f"{feats['bull_fvg_age'].median():.0f}")
