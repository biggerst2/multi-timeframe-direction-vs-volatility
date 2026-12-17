"""
bars.py — the bar foundation everything else sits on.

Responsibilities (all deterministic):
  1. load_ohlcv_1s(paths)      : read + concat + dedup the *_ohlcv_1s_*.parquet files.
  2. select_front_month(df)    : per-ET-date, keep only the dominant-by-volume
                                 outright contract -> a continuous single-track series.
                                 Marks the roll boundary (roll_flag) instead of
                                 back-adjusting (back-adjust is a modelling choice,
                                 left to a later stage; documented in README).
  3. localize(df)              : add ts_et (America/New_York, DST-correct) + date_et.
  4. resample_bars(df, freq)   : per-ET-date OHLCV resample to 1min/5min/15min/30min,
                                 left-closed/left-labelled, with an explicit bar_close
                                 (= bar_open + freq) for strictly-causal as-of joins.

Conventions / facts verified against the data:
  - Source timestamp is the bar's OPEN second (ts_event = start of [t, t+1s)).
    A 1s bar at T is therefore *known* only at T+1s.
  - Prices are already in index points (no /1e9). volume is int64.
  - Multiple outright contracts coexist in a file (e.g. NQH6 + NQM6 across a roll).
  - America/New_York handles the 2026-03-08 EDT transition automatically; we never
    hard-code a UTC offset (the legacy zar code's PRE_DST_CUTOFF hack is avoided).

A resampled bar is labelled by bar_open_et (left edge). Its information is not
complete until bar_close_et. Downstream causal joins MUST key on bar_close_et.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ET = "America/New_York"

# Canonical tick sizes (index points). Used by feature modules for eps/ATR scaling.
TICK = {"ES": 0.25, "NQ": 0.25}

_OHLCV_COLS = ["timestamp", "open", "high", "low", "close", "volume", "symbol"]
_FREQ_ALIASES = {
    "1min": "1min", "1m": "1min",
    "5min": "5min", "5m": "5min",
    "15min": "15min", "15m": "15min",
    "30min": "30min", "30m": "30min",
}


# --------------------------------------------------------------------------- #
# 1. load
# --------------------------------------------------------------------------- #
def load_ohlcv_1s(paths: str | Path | Iterable[str | Path]) -> pd.DataFrame:
    """Read one or more OHLCV-1s parquet files, concat, dedup, sort.

    Dedup key is (timestamp, symbol) keeping the first occurrence, so overlapping
    files or month-boundary straddles are handled deterministically.
    Returns a frame with the canonical columns; timestamp stays UTC tz-aware.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = []
    for p in paths:
        df = pd.read_parquet(p)
        missing = set(_OHLCV_COLS) - set(df.columns)
        if missing:
            raise ValueError(f"{p}: missing columns {missing}")
        frames.append(df[_OHLCV_COLS])
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    # Exclude any calendar-spread symbols (defensive; NQ files are outright-only).
    df = df[~df["symbol"].astype(str).str.contains("-", regex=False)].copy()
    df = (
        df.drop_duplicates(subset=["timestamp", "symbol"], keep="first")
        .sort_values(["timestamp", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )
    return df


# --------------------------------------------------------------------------- #
# 2. front-month continuity (deterministic volume roll)
# --------------------------------------------------------------------------- #
def select_front_month(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the dominant-by-volume contract for each ET calendar date.

    Deterministic volume roll: for each ET date pick the symbol with the highest
    total volume that date; keep only that contract's rows. Adds:
      - date_et   : ET calendar date (the daily grouping key, == ICT midnight anchor)
      - roll_flag : True on the first row whose contract differs from the prior date.

    Ties (same volume) broken by lexicographic symbol order for reproducibility.
    No price back-adjustment is applied (raw front month); the roll boundary is
    flagged so downstream HTF state can reset across it.
    """
    if df.empty:
        out = df.copy()
        out["date_et"] = pd.Series(dtype="object")
        out["roll_flag"] = pd.Series(dtype=bool)
        return out

    ts_et = df["timestamp"].dt.tz_convert(ET)
    date_et = ts_et.dt.normalize().dt.date

    vol = (
        pd.DataFrame({"date_et": date_et, "symbol": df["symbol"], "volume": df["volume"]})
        .groupby(["date_et", "symbol"], sort=True)["volume"]
        .sum()
        .reset_index()
    )
    # idxmax on a sorted frame -> first (lexicographically smallest symbol) on ties.
    vol = vol.sort_values(["date_et", "volume", "symbol"], ascending=[True, False, True])
    dominant = vol.groupby("date_et", sort=True).first()["symbol"]  # date -> symbol

    keep_symbol = pd.Series(date_et.values, index=df.index).map(dominant)
    mask = df["symbol"].values == keep_symbol.values
    out = df.loc[mask].copy()
    out["date_et"] = date_et[mask].values
    out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    # roll_flag: first bar of each date whose dominant symbol changed vs prior date.
    dom = dominant.sort_index()
    rolled_dates = set(dom.index[dom.values != dom.shift(1).values][1:])  # skip first date
    first_of_date = ~out["date_et"].duplicated(keep="first")
    out["roll_flag"] = first_of_date & out["date_et"].isin(rolled_dates)
    return out


# --------------------------------------------------------------------------- #
# 3. localize
# --------------------------------------------------------------------------- #
def localize(df: pd.DataFrame) -> pd.DataFrame:
    """Add ts_et (tz-aware America/New_York) and date_et if not present."""
    out = df.copy()
    out["ts_et"] = out["timestamp"].dt.tz_convert(ET)
    if "date_et" not in out.columns:
        out["date_et"] = out["ts_et"].dt.normalize().dt.date
    return out


# --------------------------------------------------------------------------- #
# 4. resample
# --------------------------------------------------------------------------- #
def resample_bars(df_1s: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Resample 1s OHLCV to `freq` bars, per ET date, left-closed/left-labelled.

    Input must be a single-contract front-month frame (post select_front_month):
    columns include timestamp(UTC), open/high/low/close/volume, date_et.

    Output columns:
      date_et, bar_open_et, bar_close_et, open, high, low, close, volume, n_sec
    where bar_open_et is the ET wall-clock left edge and bar_close_et = open+freq
    is when the bar's information becomes available (causal key for as-of joins).

    Empty intervals (no underlying 1s bars) are dropped, not synthesized — we never
    forward-fill OHLC, which would invent dojis and corrupt structure detection.
    """
    freq = _FREQ_ALIASES.get(freq, freq)
    if df_1s.empty:
        return pd.DataFrame(
            columns=["date_et", "bar_open_et", "bar_close_et",
                     "open", "high", "low", "close", "volume", "n_sec"]
        )

    ts_et = df_1s["timestamp"].dt.tz_convert(ET)
    work = df_1s[["open", "high", "low", "close", "volume"]].copy()
    work["date_et"] = df_1s["date_et"].values
    # Index must stay genuinely tz-aware ET. Going through ts_et.values yields naive
    # UTC instants which DatetimeIndex(..., tz=ET) would RE-LOCALIZE (shift by the
    # offset) — so build the index from the tz-aware Series directly.
    idx = pd.DatetimeIndex(ts_et)
    idx.name = "bar_open_et"
    work.index = idx

    agg = {"open": "first", "high": "max", "low": "min",
           "close": "last", "volume": "sum"}

    out_frames = []
    # Resample per ET date so bins align to that date's ET midnight (DST-safe) and
    # the daily maintenance break never merges across dates.
    for date_val, day in work.groupby("date_et", sort=True):
        r = day.resample(freq, label="left", closed="left", origin="start_day").agg(agg)
        n_sec = day["close"].resample(freq, label="left", closed="left",
                                      origin="start_day").count()
        r["n_sec"] = n_sec
        r = r[r["n_sec"] > 0].copy()  # drop empty intervals
        if r.empty:
            continue
        r["date_et"] = date_val
        r = r.reset_index()  # index name is already 'bar_open_et'
        out_frames.append(r)

    if not out_frames:
        return pd.DataFrame(
            columns=["date_et", "bar_open_et", "bar_close_et",
                     "open", "high", "low", "close", "volume", "n_sec"]
        )

    out = pd.concat(out_frames, ignore_index=True)
    delta = pd.Timedelta(freq)
    out["bar_close_et"] = out["bar_open_et"] + delta
    out["volume"] = out["volume"].astype("int64")
    out["n_sec"] = out["n_sec"].astype("int64")
    return out[["date_et", "bar_open_et", "bar_close_et",
                "open", "high", "low", "close", "volume", "n_sec"]]


def build_timeframes(
    paths: str | Path | Iterable[str | Path],
    freqs: Iterable[str] = ("1min", "5min", "15min", "30min"),
) -> dict[str, pd.DataFrame]:
    """Convenience: load -> front-month -> {freq: resampled bars}."""
    raw = load_ohlcv_1s(paths)
    fm = select_front_month(raw)
    return {_FREQ_ALIASES.get(f, f): resample_bars(fm, f) for f in freqs}


# --------------------------------------------------------------------------- #
# smoke test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys

    nq = r"NQ_ohlcv_1s_2026-03.parquet"
    print(f"loading {nq} ...", flush=True)
    raw = load_ohlcv_1s(nq)
    print(f"  raw rows {len(raw):,}  symbols {sorted(raw['symbol'].unique())}")

    fm = select_front_month(raw)
    print(f"  front-month rows {len(fm):,}")
    dom = fm.groupby("date_et")["symbol"].agg(lambda s: s.iloc[0])
    print("  dominant symbol by date (head/tail):")
    print(dom.head(3).to_string())
    print("  ...")
    print(dom.tail(3).to_string())
    roll_days = fm.loc[fm["roll_flag"], "date_et"].unique()
    print(f"  roll boundary date(s): {list(roll_days)}")

    for f in ("5min", "30min"):
        bars = resample_bars(fm, f)
        print(f"\n  {f}: {len(bars):,} bars, "
              f"{bars['date_et'].nunique()} dates")
        # Sanity: a known RTH window on a specific date.
        d = bars["date_et"].iloc[len(bars) // 2]
        win = bars[bars["date_et"] == d]
        rth = win[(win["bar_open_et"].dt.time >= pd.Timestamp("09:30").time())
                  & (win["bar_open_et"].dt.time < pd.Timestamp("16:00").time())]
        print(f"    {d}: {len(rth)} RTH bars, "
              f"first open {rth['bar_open_et'].iloc[0]}  "
              f"last close {rth['bar_close_et'].iloc[-1]}")
        # OHLC integrity check.
        bad = bars[(bars["high"] < bars["low"])
                   | (bars["high"] < bars["open"]) | (bars["high"] < bars["close"])
                   | (bars["low"] > bars["open"]) | (bars["low"] > bars["close"])]
        print(f"    OHLC-integrity violations: {len(bad)}")
    print("\nOK", file=sys.stderr)
