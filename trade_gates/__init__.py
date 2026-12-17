"""
trade_gates — a reusable "good-trade" validation battery.

The discipline this project keeps re-deriving ad-hoc (ICT, vol-gate, Zarattini, ...),
packaged once. A candidate is reduced to (bars, entries, a forward-exit `label_fn`); the
battery decides whether its edge is REAL — survives independent/forward data, clears the
cost floor, isn't concentration-luck, and most importantly **beats a vol-state-matched
random control** (is it edge, or just regime beta?).

Operationalises the "what makes a good trade" criteria:
  1. nameable payer        -> required free-text `payer_hypothesis`; battery refuses to run without it
  2. real (not backtest)   -> random / time-matched / vol-matched nulls + DSR + (optional) PBO/FDR
  3. clears the cost floor  -> expectancy gate at a configurable RT cost
  4. not concentration-luck -> top-N-day share, drop-top-k, day-block bootstrap CI
  5. exit-defined           -> the candidate IS (entries + a label_fn); nulls use the SAME exit
  6. sized to uncertainty   -> reports a fractional-Kelly size from the edge ± its SE, not point estimate

The vol-state control plugs into the existing detector: pass σ̂_fwd (vol_scaling/) — or any
vol proxy — as `vol_col`; the battery buckets it and asks whether the candidate beats
"trade the same direction at a random time in the same vol regime".
"""

__version__ = "0.1.0"
