# Pre-registration: v3 (10:00 update and opening-range breakout)

Committed **before** the holdout (2025-07-01 to 2026-11-24, 350 sessions) was scored. Everything
below was decided on the design period, 2010 to 2025-06-30. The 2020-2026 data had already been used
to test v2, so it is not clean for v3; the holdout is the part of it v3 has never been scored on.

## What was tried on the design period (all counted)
- 18 opening-range breakout (ORB) variants: range of 5, 15 or 30 minutes; stop at the opposite side
  or the middle of the range; exit at the close or at a target of 1x or 2x the range.
- 3 intraday-momentum variants (morning move -> last 30 minutes), and a check of the reverse.
- 3 model-breakout variants (v2's levels re-forecast at 10:00).
- 3 filtered ORB variants (opening range compressed vs. the forecast range; high forecast volatility).
- Plus v2's 7 trading variants. **Total: 37 trials.**

Design-period results are in `results/v3_dev_robustness.json` and `results/v3_dev_daily_R.parquet`.
No single variant passes a deflated Sharpe test counting 37 trials (best: 0.05).

## The one candidate taken to the holdout
**Equal-weight ensemble of the six ORB variants that exit at the close** (range 5/15/30 minutes x stop
at opposite side / middle). Chosen as a family rather than the best single variant to keep selection
bias small. Each trade sized to the same risk (P&L in R); stop-order entries 1 tick through the level
plus 1 tick slippage; stop and close exits 1 tick slippage; $2.50 per side commission; no new entries
after 15:00; a day where both sides trigger in the same minute is skipped.

Design period: Sharpe 0.60 (R units), t = 2.0, bootstrap 95% CI 0.09 to 1.07, deflated Sharpe 0.03
with 37 trials, minimum track record to confirm at 95%: about 1,780 sessions.

## Holdout tests and what they can show
- **T1 (direction):** holdout Sharpe of the candidate > 0. With 350 sessions this has little power:
  a true Sharpe of 0.6 gives a negative holdout result about 1 time in 4. A pass is consistent with
  an edge, not proof of one; a fail is weak evidence against.
- **T2 (costs):** holdout Sharpe at 2 ticks slippage reported.
- **T3 (forecast):** the 10:00 rest-of-day 85% levels hold on 82-88% of holdout days, both sides.
- **T4 (forecast skill):** the 10:00 forecast beats the 09:30-only forecast on holdout R^2.

Code at this commit (`src/v3_*.py`) produces the holdout results; any later change is listed in the
README under "Deviations".
