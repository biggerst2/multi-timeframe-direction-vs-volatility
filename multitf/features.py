"""
features.py — curated multi-resolution context features + forward targets.

Per timeframe (causal, backward-rolling only):
  mom{N}   log return over last N bars (trend/momentum at that resolution)
  rv20     rolling std of 1-bar returns (realized vol)
  natr     ATR(14)/close (normalized vol)
  rngpos   position of close in the last-20-bar high/low range  (0..1)
  emaslope sign(EMA10 - EMA30)  (trend direction)

The low timeframe's features are kept unprefixed; each higher timeframe is as-of merged
onto the LTF grid on bar_close_et (the HTF bar must have CLOSED — no leakage).

Forward targets on the LTF grid over horizon H bars:
  y_ret     signed log return  (DIRECTION head)
  y_absret  |y_ret|            (VOL/REACTION head)
  y_range   (max high - min low)/close over (t, t+H]  (reaction magnitude)
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ict_features_v1 import bars as B
from ict_features_v1 import structure as ST
from ict_features_v1 import pipeline as P

FEAT_COLS_PER_TF = ["mom5", "mom10", "mom20", "rv20", "natr", "rngpos", "emaslope"]


def _ema(x: pd.Series, span: int) -> pd.Series:
    return x.ewm(span=span, adjust=False).mean()


def tf_context(bars: pd.DataFrame, with_meta: bool) -> pd.DataFrame:
    close = bars["close"].astype("float64")
    logc = np.log(close)
    out = pd.DataFrame(index=bars.index)
    out["bar_close_et"] = bars["bar_close_et"].values
    r1 = logc.diff()
    for N in (5, 10, 20):
        out[f"mom{N}"] = (logc - logc.shift(N)).values
    out["rv20"] = r1.rolling(20, min_periods=20).std().values
    out["natr"] = (ST.atr_prior(bars, 14) / close).values
    W = 20
    rmax = bars["high"].rolling(W, min_periods=W).max()
    rmin = bars["low"].rolling(W, min_periods=W).min()
    out["rngpos"] = ((close - rmin) / (rmax - rmin)).values
    out["emaslope"] = np.sign(_ema(close, 10) - _ema(close, 30)).values
    if with_meta:
        for c in ["date_et", "bar_open_et", "open", "high", "low", "close"]:
            out[c] = bars[c].values
    return out


def build_frame(paths, instrument: str = "NQ", decision: str = "1min",
                htf: Iterable[str] = ("5min", "15min", "30min", "60min", "1D"),
                horizon: int = 30) -> pd.DataFrame:
    raw = B.load_ohlcv_1s(paths)
    fm = B.select_front_month(raw)
    tfs = {f: B.resample_bars(fm, f) for f in [decision, *htf]}

    frame = tf_context(tfs[decision], with_meta=True)
    for f in htf:
        ctx = tf_context(tfs[f], with_meta=False)
        frame = P.asof_merge_htf(frame, ctx, f)

    # forward targets on the LTF grid
    close = frame["close"].to_numpy(dtype="float64")
    high = frame["high"].to_numpy(dtype="float64")
    low = frame["low"].to_numpy(dtype="float64")
    n = len(frame)
    end = np.minimum(np.arange(n) + horizon, n - 1)
    logc = np.log(close)
    frame["y_ret"] = logc[end] - logc
    frame["y_absret"] = np.abs(frame["y_ret"])
    fwd_hi = pd.Series(high).rolling(horizon).max().shift(-horizon).to_numpy()
    fwd_lo = pd.Series(low).rolling(horizon).min().shift(-horizon).to_numpy()
    frame["y_range"] = (fwd_hi - fwd_lo) / close
    # don't let the last `horizon` bars (incomplete forward) be used
    frame.loc[frame.index[-horizon:], ["y_ret", "y_absret", "y_range"]] = np.nan
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    cols = list(FEAT_COLS_PER_TF)  # LTF (unprefixed)
    for c in frame.columns:
        if any(c.endswith("_" + f) for f in FEAT_COLS_PER_TF) or \
           any(c == f"{tf}_{f}" for tf in ("5min", "15min", "30min", "60min", "1D")
               for f in FEAT_COLS_PER_TF):
            cols.append(c)
    # de-dup, keep only columns present
    seen = []
    for c in cols:
        if c in frame.columns and c not in seen:
            seen.append(c)
    return seen
