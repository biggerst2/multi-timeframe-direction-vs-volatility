"""
ict_features_v1 — Deterministic ICT feature core for ES/NQ index futures.

Stage 1 of the ICT feature-engineering plan: build the *deterministic*,
*causal*, *bit-for-bit reproducible* subset of ICT primitives from OHLC bars.

Scope of this package (what it IS):
  - A library that turns OHLCV bars into ICT structural features.
  - Every feature is computable from information available at the bar's CLOSE
    (no look-ahead). Forward-resolved labels (sweep-vs-run, "the valid OB",
    Judas "true direction") are deliberately NOT part of the live feature set.
  - Reproducibility is a first-class invariant, enforced by tests.

Scope (what it is NOT):
  - Not an edge claim. Not a backtest. No holdout is touched here.
  - The discretionary ICT concepts (OB selection, draw-on-liquidity target,
    narrative bias) are emitted as *competing candidate features*, never as a
    single hard-coded "truth".

Design rules (mirror the project's hard rules):
  - Never overwrite source data. This package only READS the *_ohlcv_1s_*.parquet
    files and writes derived features to NEW files under ict_features_v1/output/.
  - Causality is verifiable: features at bar i must not change if bars > i are
    deleted (tests/test_causality.py).
"""

__version__ = "0.1.0"
