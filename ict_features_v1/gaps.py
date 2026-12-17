"""
gaps.py — opening gaps NWOG / NDOG (ICT D4), ES/NQ-specific.

CME index futures pause 17:00-18:00 ET daily (Mon-Thu) and from Fri 17:00 ET to
Sun 18:00 ET (weekend).
  - NDOG (New Day Opening Gap): last price before the 17:00 pause vs first price at
    the 18:00 reopen, when the pause is the ~1h daily break.
  - NWOG (New Week Opening Gap): same construction across the weekend (~49h pause).
CE (50% of the gap) is the key level; ICT tracks ~5 recent NWOGs.

Detection is purely from the bar series: per ET date find the last bar before 17:00
and the first bar at/after 18:00; classify NWOG vs NDOG by the wall-clock duration of
the pause (>12h => weekend => NWOG). The gap is fully known at the reopen instant, so
per-bar features only reference gaps whose reopen_ts <= bar (causal).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PAUSE_START = pd.Timestamp("17:00").time()
REOPEN = pd.Timestamp("18:00").time()


def daily_gaps(bars: pd.DataFrame) -> pd.DataFrame:
    """Return one row per opening gap: reopen_ts, top, bot, ce, kind, prev_close, new_open."""
    rows = []
    prev_close = None          # most recent pre-17:00 pause close still standing
    prev_close_ts = None
    # iterate dates in order; within a date 17:00 (pause) precedes 18:00 (reopen),
    # so today's pause close is recorded BEFORE pairing today's reopen.
    for date_val, day in bars.groupby("date_et", sort=True):
        d_tod = day["bar_open_et"].dt.time
        pre = day[d_tod < PAUSE_START]
        post = day[d_tod >= REOPEN]

        # 1) today's pre-17:00 close becomes the standing pause close (if trading today)
        if not pre.empty:
            prev_close = float(pre["close"].iloc[-1])
            prev_close_ts = pre["bar_open_et"].iloc[-1]

        # 2) today's 18:00 reopen pairs with the standing pause close
        #    weekday: same-date 17:00 (~1h, NDOG); Sunday: prior Friday 17:00 (~49h, NWOG)
        if not post.empty and prev_close is not None:
            new_open = float(post["open"].iloc[0])
            reopen_ts = post["bar_open_et"].iloc[0]
            dur_h = (reopen_ts - prev_close_ts).total_seconds() / 3600.0
            kind = "NWOG" if dur_h > 12 else "NDOG"
            top = max(prev_close, new_open)
            bot = min(prev_close, new_open)
            rows.append({"reopen_ts": reopen_ts, "top": top, "bot": bot,
                         "ce": (top + bot) / 2.0, "kind": kind,
                         "prev_close": prev_close, "new_open": new_open})
    return pd.DataFrame(rows, columns=["reopen_ts", "top", "bot", "ce", "kind",
                                       "prev_close", "new_open"])


def gap_features(bars: pd.DataFrame, gaps: pd.DataFrame | None = None,
                 max_recent: int = 5) -> pd.DataFrame:
    """Per-bar nearest-NWOG / nearest-NDOG CE distance + inside flags (causal).

    Only gaps whose reopen_ts <= bar_open_et are considered, and only the most recent
    `max_recent` of each kind (ICT tracks ~5 NWOGs).
    """
    if gaps is None:
        gaps = daily_gaps(bars)
    n = len(bars)
    close = bars["close"].to_numpy(dtype="float64")
    bar_ts = bars["bar_open_et"].to_numpy()

    out = pd.DataFrame(index=bars.index)
    for kind in ("NWOG", "NDOG"):
        sub = gaps[gaps["kind"] == kind].sort_values("reopen_ts")
        ce = np.full(n, np.nan); top = np.full(n, np.nan); bot = np.full(n, np.nan)
        inside = np.zeros(n, bool); dist = np.full(n, np.nan)
        if not sub.empty:
            g_ts = sub["reopen_ts"].to_numpy()
            g_ce = sub["ce"].to_numpy(); g_top = sub["top"].to_numpy(); g_bot = sub["bot"].to_numpy()
            for t in range(n):
                # gaps known as of this bar
                avail = np.searchsorted(g_ts, bar_ts[t], side="right")
                if avail == 0:
                    continue
                lo = max(0, avail - max_recent)
                cce = g_ce[lo:avail]; ctop = g_top[lo:avail]; cbot = g_bot[lo:avail]
                j = np.argmin(np.abs(cce - close[t]))
                ce[t] = cce[j]; top[t] = ctop[j]; bot[t] = cbot[j]
                dist[t] = cce[j] - close[t]
                inside[t] = (close[t] >= cbot[j]) and (close[t] <= ctop[j])
        pfx = kind.lower()
        out[f"{pfx}_ce"] = ce
        out[f"{pfx}_top"] = top
        out[f"{pfx}_bot"] = bot
        out[f"{pfx}_dist"] = dist
        out[f"inside_{pfx}"] = inside
    return out
