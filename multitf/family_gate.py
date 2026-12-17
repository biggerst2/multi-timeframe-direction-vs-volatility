"""
family_gate.py -- WHICH price features carry the H=5 within-day skill?

target_gate.py showed (H=5, RTH ex-event, SWEEP): the 42 multi-TF price features beat the
clock + trailing-level null within day for range / rv / volume (daily IC +0.12 / +0.15 /
+0.23, own shuffle ~0). This script splits the 42 features into families and scores each
on the SAME de-clocked residual, each with its own shuffled control:

  vol      rv20, natr            at all 6 timeframes   (multi-TF vol beyond own-quantity trail)
  mom      mom5/10/20            at all 6 timeframes
  rngpos   rngpos                at all 6 timeframes
  emaslope emaslope              at all 6 timeframes
  ltf      all 7 features, 1-min only
  htf      all features, 5min..1D only
  all      everything (reproduces target_gate's price row)

No book join (book added nothing over price), so all 54 RTH days are scored.
Writes output/family_gate_nq_h{H}.json. Touches no existing file.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from multitf import features as F
from multitf.clock_gate import OUT, SUF, HORIZON, et_clock, event_mask, _ic
from multitf.book_gate import purged_wf, report
from multitf.target_gate import minute_volume, trailing_block, null_and_residual

TFS = ("5min", "15min", "30min", "60min", "1D")


def families(cols):
    def pick(base):
        return [c for c in cols if c == base or any(c == f"{t}_{base}" for t in TFS)]
    fam = {"vol": pick("rv20") + pick("natr"),
           "mom": pick("mom5") + pick("mom10") + pick("mom20"),
           "rngpos": pick("rngpos"), "emaslope": pick("emaslope"),
           "ltf": [c for c in cols if not c.startswith(TFS)],
           "htf": [c for c in cols if c.startswith(TFS)],
           "all": list(cols)}
    fam["mom+rngpos+ema"] = fam["mom"] + fam["rngpos"] + fam["emaslope"]
    return fam


def main():
    frame = pd.read_parquet(OUT / f"clock_gate_frame{SUF}.parquet")
    price_cols = F.feature_columns(frame)
    ts_utc, et, minute = et_clock(frame)
    frame["_utc"] = ts_utc.dt.tz_localize(None).to_numpy()
    n0 = len(frame)
    frame = frame.merge(minute_volume(), on="_utc", how="left")
    assert len(frame) == n0
    day = frame["date_et"].astype(str).to_numpy()
    ev = event_mask(et)
    rth = (minute >= 570) & (minute < 960)

    close = frame["close"].to_numpy(dtype="float64")
    r1 = np.diff(np.log(close), prepend=np.nan)
    fwd_rv = (pd.Series(r1 ** 2).rolling(HORIZON).sum().shift(-HORIZON).to_numpy()) ** 0.5
    v = frame["volume"].to_numpy(dtype="float64")
    fwd_vol = pd.Series(v).rolling(HORIZON).sum().shift(-HORIZON).to_numpy()
    targets = {"range": frame["y_range"].to_numpy(dtype="float64"), "rv": fwd_rv,
               "volume": fwd_vol}
    trail = {"range": trailing_block(((frame["high"] - frame["low"]) / close).to_numpy()),
             "rv": trailing_block(np.abs(r1)), "volume": trailing_block(v)}
    fam = families(price_cols)
    rep = {"horizon_min": HORIZON, "months": "SWEEP 2025-10,2025-11,2026-01,2026-02",
           "filters": "RTH, macro windows excluded, target de-clocked per fold, no book join",
           "families": {k: len(v_) for k, v_ in fam.items()}}
    print("families: " + ", ".join(f"{k}={len(v_)}" for k, v_ in fam.items()), flush=True)

    for name, y_raw in targets.items():
        ly = np.log(np.clip(y_raw, 1e-9, None))
        ly[~np.isfinite(y_raw) | (y_raw <= 0)] = np.nan
        resid = ly - null_and_residual(trail[name], ly, minute)
        keep = rth & ~ev & np.isfinite(resid)
        yy, dd, mm = resid[keep], day[keep], minute[keep]
        sub = {"n_bars": int(keep.sum()), "n_days": int(len(np.unique(dd)))}
        rep[name] = sub
        print(f"\n=== {name.upper()} (H={HORIZON}min)  n={keep.sum():,} over "
              f"{len(np.unique(dd))} days ===", flush=True)
        for tag, cols in fam.items():
            X = frame[cols].to_numpy(dtype="float64")[keep]
            pred, ycorr = purged_wf(X, yy, minute=mm)
            report(f"{name}:{tag}", pred, ycorr, dd, sub, extra={"n_features": len(cols)})
            pred_s, _ = purged_wf(X, yy, minute=mm, shuffle=True)
            report(f"{name}:{tag}_SHUFFLED", pred_s, ycorr, dd, sub)

    (OUT / f"family_gate_nq{SUF}.json").write_text(json.dumps(rep, indent=2, default=str))
    print(f"\nwrote {OUT / f'family_gate_nq{SUF}.json'}")


if __name__ == "__main__":
    main()
