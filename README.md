# multi-timeframe-direction-vs-volatility

## What it is

A test of a common trading belief: that context from higher timeframes (5, 15, 30 and 60-minute and daily candles) "denoises" a one-minute read and lets a model call direction. I built one feature frame for Nasdaq-100 futures (NQ) with leak-free as-of merges of the higher timeframes onto the one-minute grid, trained the same LightGBM model on three targets (direction, size of the move, forward range), and compared them out of sample with shuffled-target controls.

The result: no direction signal at all; volatility and range were highly "predictable", but I later showed that most of that is the time of day plus volatility clustering. What survived that harder test is small and short-horizon. A breakout strategy built on the range forecast failed all seven of its gates.

## Architecture

- `multitf/features.py`: per timeframe, momentum, rolling realised volatility, ATR(14) over price, position of the close in the last 20 bars' range, and EMA(10)-versus-EMA(30) slope sign. Higher-timeframe bars are merged onto the one-minute grid only after they have closed. 42 features in total. Targets over a horizon H: signed log return (direction), its absolute value (volatility), and high-minus-low range over price (reaction). The bar loading and as-of merge come from `ict_features_v1/` (included).
- `multitf/horserace.py`: LightGBM regression (`num_leaves` 31, learning rate 0.03, 300 trees, feature and bagging fraction 0.7, at least 200 rows per leaf, L2 1.0) in an expanding walk-forward of 6 folds with the last H training rows purged before each test fold; pooled out-of-sample Spearman IC per target; the same model trained on a shuffled target as control.
- `multitf/clock_gate.py`: the benchmark that matters for range. Rung 0 is a per-minute-of-day mean of log range fitted on training rows only; rung 1 adds trailing volatility; the model then has to earn IC on the residual. Scheduled macro releases are flagged from a calendar file and reported separately.
- `multitf/target_gate.py`, `family_gate.py`, `book_gate.py`, `harq_gate.py`: which feature families (price, momentum, range position, order-book features) add within-day information over the clock-plus-trailing-volatility null, measured as the mean of daily ICs with a shuffle control per model. `harq_gate.py` does the same against my HAR volatility forecaster.
- `multitf/mde_table.py`, `window_sweep.py`, `group_sweep.py`, `exhaust_sweep.py`, `context_sweep.py`: direction searches inside windows of high predicted volume, each with a minimum-detectable-effect calculation first and a max-statistic permutation null over the whole sweep.
- `multitf/strategy.py` with `trade_gates/battery.py`: a volatility-breakout strategy judged by seven gates (cost, random entries, time-matched and volatility-matched random entries, concentration, stability across periods, deflated Sharpe ratio).
- `multitf/confirm_volscale_leverage.py`: a pre-registered confirmation run on held-back months (see below).

The data were split in advance: four "sweep" months for exploration and two "confirm" months that were only used once.

## What I ran and what happened

All numbers come from the files in `results/`.

1. **Horse race** (`horserace_nq.json`; 177,693 one-minute bars, 42 features, 30-minute horizon): out-of-sample IC for direction +0.005 (shuffled +0.003); for absolute return +0.40 (shuffled -0.04); for forward range +0.73 (shuffled -0.08). The 15-minute trend alone against one-minute direction: +0.012. A flexible model over all the multi-timeframe features found no direction signal.
2. **The clock check** (`clock_gate_nq_h5.json`, `clock_gate_nq_h30.json`): the open and the close are always busy, so a model that has only learned the daily shape scores a large IC on raw range. Time of day alone reaches an IC of 0.48 with the raw 5-minute range, and time of day plus trailing volatility explains far more. The 0.73 above is therefore mostly calendar and volatility clustering, not skill, and I stopped quoting it.
3. **What survives the clock-plus-volatility null** (`target_gate_nq_h5.json`, `family_gate_nq_h5.json`): at 5 minutes, price features still add within-day information about range (mean daily IC 0.117, t 7.1; shuffled 0.007), mostly through one-minute range position and momentum. Order-book features add nothing on top of that (0.004). At 30 minutes the effect is weak and its shuffle control is not clean (0.068 against -0.052).
4. **Against the HAR forecaster** (`harq_gate_nq_*.json`): at 5 minutes, the HAR forecast's daily IC with realised volatility was 0.51 and the clock-plus-trailing null's 0.48.
5. **Direction inside high-volume windows** (`group_sweep_nq_h5.json`, `exhaust_sweep_nq_h5.json`, `context_sweep_nq_h5.json`, `window_sweep_nq_h5.json`): the group, burst and context sweeps were judged against a max-statistic permutation null and nothing survived (family-wise p 0.76 to 1.0). My log records the direction search in these windows as exhausted with no survivor. The first window sweep (75 cells) has no permutation null in its file; its largest cells (t of -4.3 and +4.1) are exploration-month numbers that I did not take to a confirmation test, and I do not claim them.
6. **Breakout strategy** (`strategy_volbreakout_nq.json`): 844 trades, mean -5.4 ticks net per trade, 0 of 7 gates passed. Rejected.
7. **Confirmation on held-back months** (`confirm_volscale_leverage_result.json`): adding range position and momentum to the HAR volatility forecast improved it by 12.7 % at 5 minutes on the confirm months, but a control that only rescaled the HAR forecast improved it by 8.0 %. The separation (4.7 points) was below the pre-registered floor of 8, so the result was recorded as dead.

## Repository layout

```
multitf/          features, horse race, gates, sweeps, strategy, confirmation run
ict_features_v1/  bar loading, resampling and as-of merge used by features.py (my own feature library)
trade_gates/      the seven-gate battery used by strategy.py
results/          metrics files
```

## How to run

```
pip install -r requirements.txt
python -m multitf.horserace
CG_HORIZON=5 python -m multitf.clock_gate
```

Run from the repository root. Data needed and not included: one-second OHLCV files for NQ (`NQ_ohlcv_1s_YYYY-MM.parquet`; I used Databento, licensed market data that must be obtained from the vendor), a macro release calendar (`scripts/macro_calendar.csv`), the per-second order-book feature files from my MBO project for `book_gate.py`, and the HAR forecast file from the `harq-volatility-forecast` repository for `harq_gate.py` and the confirmation run. The confirmation run also expects its pre-registration document and a validator script (`tools/death_tests.py`) that are not included, so it is kept for reference rather than to be rerun. Some paths use Windows separators.

## Limitations

- One instrument and about seven months of data, with four months for exploration and two for confirmation.
- The "survivor" in point 3 is a within-day ranking effect on range at 5 minutes; it is not a direction signal and I have not shown that it pays after costs.
- Results in an earlier version of the clock gate were voided because of a time-zone bug and are not included.
