# Pre-registration: High/Low of Day indicator v2

Written and committed **before** the test period (2020-01-01 to 2026-11-24) was scored.
Everything below was decided using the development period (2012-2019) only. The code at
this commit (`src/`) is the code that produces the test results; any later change to it
is listed under "Deviations" in the README.

## Data
- NQ (E-mini Nasdaq-100) 1-minute bars, unadjusted front month, New York time,
  2010-06-06 to 2026-11-24, from the public `nq-futures-stats-research` repository.
- VXN, VIX, VIX9D daily closes (Cboe), same repository. Only the close from the
  **previous** trading day is used.
- One row per CME session (18:00 ET opens the next date). Overnight = 18:00-09:29,
  regular session (RTH) = 09:30-15:59. Half days and sessions with under 300 bars are
  excluded from fitting and scoring.

## Target
The RTH high and low. Levels are fixed at 09:30 using only information available then.

## Model (fitted walk-forward: the model for year Y uses only sessions before Y)
1. **Volatility (HAR-X):** OLS of log(ln(H/L)) on log mean range over the past 1, 5 and 22
   sessions, log of previous VXN close as a daily vol, log overnight range, Monday dummy.
2. **Shape:** linear quantile regressions of z_up = ln(H/O)/R and z_dn = ln(O/L)/R on the
   open's position in the overnight range, overnight move / R, ln(VIX9D/VIX), 5-day move / R,
   at quantiles 0.05, 0.10, ..., 0.95, 0.97; re-sorted so they cannot cross.
3. **Levels:** pivot = 0.50 quantile, extreme = 0.85 quantile, stop = 0.97 quantile, each
   side: price = O x exp(+/- R x q).

## Hypotheses and pass marks (test period)
- **H1 accuracy:** average pinball loss over the quantile grid is lower than the benchmark
  "ATR14 x historical quantiles", on both sides; the 95% moving-block bootstrap CI (21-day
  blocks) of the daily loss difference excludes zero. Dev: skill 6.1% (up), 2.3% (down).
- **H2 calibration:** share of days with the high below the extreme level (and the low
  above it) is within 0.82-0.88; for the 0.97 level within 0.95-0.99.
- **H3 catch rate (secondary, for comparison with v1):** a level within 0.10 x ATR14 of the
  high/low. Reported against yesterday's high/low, floor pivots, open +/- 0.5/1.0 ATR,
  overnight high/low and 4 random levels. No pass mark; in dev v2 (53.4%) was below the
  overnight high/low (57.5%).
- **H4 confluence:** probability that a touched level turns out to be the day's extreme,
  by number of reference levels (yesterday's high, low, close, overnight high, low) within
  0.05 x R. Dev showed no effect; reported as found.
- **H5 trading:** PRIMARY rule = trade the breakout of the extreme level (stop order 1 tick
  through, +1 tick slippage), stop at the pivot level, target the 0.97 level, else exit at
  the close; no new entries after 15:00; $2.50 commission per side, 1 tick slippage on stops
  and close exits. Pass = mean daily P&L > 0 with bootstrap CI above zero **and** deflated
  Sharpe probability >= 0.95, counting all **7** variants tried in development (listed in
  `src/evaluate.py`). Dev: t = 2.53, deflated Sharpe probability 0.88 (a fail on this bar).

All seven trading variants and every benchmark are reported in the results, not only the
best one.
