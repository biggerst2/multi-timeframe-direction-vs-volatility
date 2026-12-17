"""
sessions.py — time-based ICT concepts (G1/G2/G5), all deterministic clock flags.

Everything keys on bar_open_et (America/New_York wall clock, DST handled upstream).
These are CONDITIONING features (when the algo tends to deliver), not edges — the
vendor "85% win rate / 52-tick" kill-zone stats are unsourced marketing.

  - Kill zones (G1, index-relevant): London 02:00-05:00, NY-AM 08:30-11:00,
    London-close 10:00-12:00, NY-PM 13:30-16:00, Asia 20:00-22:00.
  - Silver Bullet (G2): 10:00-11:00 ET (classic equity SB).
  - Macros (G2): fixed sub-windows incl. the most-cited 09:50-10:10; plus the
    generalised "first 10 / last 10 minutes of every hour".
  - Midnight open (G5): 00:00 ET price; sign(close - midnight_open) = discount/premium
    relative to the true day open.
  - Session range boxes: Asia / London developing + frozen high-low (liquidity pools).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _between(tod: pd.Series, start: str, end: str) -> np.ndarray:
    s = pd.Timestamp(start).time(); e = pd.Timestamp(end).time()
    return ((tod >= s) & (tod < e)).to_numpy()


# named macro windows (ET): (start, end)
MACROS = [
    ("02:33", "03:00"), ("04:03", "04:30"), ("08:50", "09:10"),
    ("09:50", "10:10"), ("10:50", "11:10"), ("11:50", "12:10"),
    ("13:10", "13:40"), ("15:15", "15:45"),
]


def session_flags(bars: pd.DataFrame) -> pd.DataFrame:
    tod = bars["bar_open_et"].dt.time
    out = pd.DataFrame(index=bars.index)

    # kill zones
    out["kz_london"] = _between(tod, "02:00", "05:00")
    out["kz_nyam"] = _between(tod, "08:30", "11:00")        # index AM kill zone
    out["kz_londonclose"] = _between(tod, "10:00", "12:00")
    out["kz_nypm"] = _between(tod, "13:30", "16:00")
    out["kz_asia"] = _between(tod, "20:00", "22:00")
    out["in_any_kz"] = out[["kz_london", "kz_nyam", "kz_londonclose",
                            "kz_nypm", "kz_asia"]].any(axis=1)

    # silver bullet + RTH
    out["silver_bullet_am"] = _between(tod, "10:00", "11:00")
    out["in_rth"] = _between(tod, "09:30", "16:00")

    # named macros
    macro_any = np.zeros(len(bars), bool)
    for s, e in MACROS:
        flag = _between(tod, s, e)
        macro_any |= flag
    out["in_macro"] = macro_any
    out["macro_0950_1010"] = _between(tod, "09:50", "10:10")   # most-cited

    # generalised hourly macro: first 10 / last 10 minutes of each hour
    minute = bars["bar_open_et"].dt.minute.to_numpy()
    out["hourly_macro"] = (minute < 10) | (minute >= 50)

    return out


def midnight_open(bars: pd.DataFrame) -> pd.DataFrame:
    """00:00 ET open per date, broadcast to all bars of that date (causal from 00:00)."""
    first = bars.sort_values("bar_open_et").groupby("date_et", sort=True).first()
    mo = bars["date_et"].map(first["open"]).to_numpy(dtype="float64")
    close = bars["close"].to_numpy(dtype="float64")
    out = pd.DataFrame(index=bars.index)
    out["midnight_open"] = mo
    out["mo_dist"] = close - mo
    out["above_midnight"] = (close > mo).astype("int8")
    return out


def session_boxes(bars: pd.DataFrame) -> pd.DataFrame:
    """Asia and London session range boxes (liquidity pools).

    London (02:00-05:00 ET) sits entirely within one ET date: we expose the developing
    (running, causal) extreme plus the frozen extreme, valid only AFTER 05:00 (never a
    look-ahead). Asia (20:00-23:59 ET) also sits within one date but its range is a pool
    for the NEXT session, so — like PDH/PDL — we carry the prior night's box onto the
    current date (asia_high/asia_low, available from the first bar of the date).
    """
    tod = bars["bar_open_et"].dt.time
    high = bars["high"].to_numpy(dtype="float64")
    low = bars["low"].to_numpy(dtype="float64")
    dates = bars["date_et"]
    out = pd.DataFrame(index=bars.index)

    # --- London: developing + frozen-after-close, same date ---
    lon_mask = ((tod >= pd.Timestamp("02:00").time()) & (tod < pd.Timestamp("05:00").time())).to_numpy()
    tmp = pd.DataFrame({"k": dates.to_numpy(),
                        "rh": np.where(lon_mask, high, np.nan),
                        "rl": np.where(lon_mask, low, np.nan)})
    out["london_dev_high"] = tmp.groupby("k")["rh"].cummax().to_numpy()
    out["london_dev_low"] = tmp.groupby("k")["rl"].cummin().to_numpy()
    lon_box = tmp.groupby("k").agg(fh=("rh", "max"), fl=("rl", "min"))
    after_close = (tod >= pd.Timestamp("05:00").time()).to_numpy()
    out["london_high"] = np.where(after_close, dates.map(lon_box["fh"]).to_numpy(), np.nan)
    out["london_low"] = np.where(after_close, dates.map(lon_box["fl"]).to_numpy(), np.nan)

    # --- Asia: prior night's 20:00-23:59 box carried onto the current date ---
    asia_mask = (tod >= pd.Timestamp("20:00").time()).to_numpy()
    atmp = pd.DataFrame({"k": dates.to_numpy(),
                         "rh": np.where(asia_mask, high, np.nan),
                         "rl": np.where(asia_mask, low, np.nan)})
    asia_box = atmp.groupby("k").agg(fh=("rh", "max"), fl=("rl", "min")).sort_index()
    asia_prior = asia_box.shift(1)   # prior date's Asia range -> current date pool
    out["asia_high"] = dates.map(asia_prior["fh"]).to_numpy()
    out["asia_low"] = dates.map(asia_prior["fl"]).to_numpy()
    return out


def session_features(bars: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([session_flags(bars), midnight_open(bars), session_boxes(bars)], axis=1)
