"""
multitf — multi-resolution context model + a direction-vs-vol horse race.

Embodies the "comprehend context across time candles" idea: a low-timeframe (1m) read
conditioned on causal higher-timeframe (5/15/30/60m, daily) context via the leak-free
HTF->LTF as-of merge. Then trains BOTH heads — forward direction and forward vol/reaction —
on the SAME features and compares out-of-sample IC, so the data says which target the
cross-timeframe context can actually predict (prior: vol yes, direction no).
"""
__version__ = "0.1.0"
