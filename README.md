# NQ High/Low of Day levels, v2

[![tests](https://github.com/SachinMS206/NQ-High-Low-Indicator/actions/workflows/tests.yml/badge.svg)](https://github.com/SachinMS206/NQ-High-Low-Indicator/actions/workflows/tests.yml)

At 09:30 each day this model sets six levels for Nasdaq-100 futures (NQ): a **pivot**, an
**extreme** and a **stop** level above and below the open. Each level comes with a
probability: the day's high stays below the upper extreme on 85% of days, for example.
The levels come from a volatility forecast and the shape of daily highs and lows.

v2 replaces my original indicator (v1), whose code is no longer available. The
[v1 audit](v1-audit/) re-checks v1's published results and explains why the rebuild was
needed. v2 was designed on 2012-2019 data only. The design and pass marks were then
**committed before scoring 2020-2026** ([pre-registration](PREREGISTRATION.md)). All
results below for 2020-2026 come from a single run, and failures are reported alongside passes.

## v3: hunting for a trading edge (December 2026)

v2 produced a well-calibrated forecast but no proven trading edge. v3 tried hard to find one, then
tested whatever came out as strictly as a systematic desk would. **Verdict: no strategy survives once
every attempt is counted.** The 10:00 forecast update is a small, real improvement. The best idea, an
opening-range breakout, shows a weak effect that depends on the volatility regime and is too small to
confirm with the data available.

**Design.** The rules were designed on 2010 to June 2025 only and committed to GitHub
([pre-registration](PREREGISTRATION_v3.md)). They were then scored once on July 2025 to November 2026,
350 sessions v3 had never been tested on.

**What was tried (27 new variants, 37 including v2's):**
- opening-range breakouts: ranges of 5/15/30 minutes, different stops and exits;
- intraday momentum (the morning move predicting the last half hour), plus its reverse;
- v2's levels re-forecast at 10:00 using the opening range;
- filters on compression and on the volatility regime.

Every variant pays the same costs, and every trade is sized to the same risk.

![trials](charts/v3_trials.png)

| Test | Result |
|---|---|
| Best single variant vs. the luck bar | Sharpe 0.64. With 37 tries, the best Sharpe expected from luck alone is about 1.13 (deflated Sharpe 0.05). **Fail** |
| Probability of backtest overfitting (CSCV, 16 blocks) | 42% across all 27 variants; 22% within the breakout family. |
| Intraday momentum on NQ | Morning and last-half-hour returns are uncorrelated (0.03). Loses after costs; the reverse fails at 1 tick of slippage. |
| 10:00 forecast vs 09:30 | Out-of-sample R² of the rest-of-day range 0.529 → 0.559 (design), 0.277 → 0.291 (holdout). **Pass**, small |
| 10:00 levels calibrated on the holdout | 85% level held on 91.4% (up) and 86.9% (down) of days: the upside is too wide. **Fail** |

**The candidate taken to the holdout** was an equal-weight blend of the six breakout variants that exit
at the close. It was picked as a family, not the best single variant, to limit selection bias.

| | Design period (2014 to Jun 2025) | Holdout (Jul 2025 to Nov 2026) |
|---|---|---|
| Sharpe (after 1 tick slippage) | 0.60 (t = 2.0; bootstrap 95% CI 0.09 to 1.07) | 0.14 (t = 0.2; CI −1.1 to 1.2) |
| at 2 ticks slippage | 0.30 | 0.06 |
| by volatility regime | calm 0.50 · normal 0.53 · volatile 0.82 | — |
| losing years | 2015, 2017, 2020 | — |

![equity](charts/v3_candidate_equity.png)

**Why it isn't an edge yet:**
- The effect is real enough to be positive in most variants, with ranges up to 30 minutes and in most
  years since 2018.
- It is about the size that 37 attempts could produce by chance.
- It vanishes at 3 ticks of slippage.
- Confirming a Sharpe of 0.6 at 95% confidence needs about 1,780 sessions (7 years) of live
  results; the holdout has 350.
- Simulating a year by bootstrap: the median worst drawdown is 19 R, a 1-in-20 year loses 36 R from
  the peak, and 26% of years lose money.

![stability](charts/v3_stability.png)
![costs](charts/v3_costs.png)
![pbo](charts/v3_pbo.png)

**Reproduce:**
```bash
python3 src/v3_data.py       # sessions, opening range, realised volatility, outcomes
python3 src/v3_run_dev2.py   # every variant on the design period
python3 src/v3_robust.py     # forecast skill, costs, regimes, stability, Monte Carlo, minimum track record
python3 src/v3_holdout.py    # the one-time holdout scoring
python3 src/v3_report.py     # charts
```
Execution rules are in `src/v3_sim.py` and tested in `tests/test_v3.py`:
- stop-order fills 1 tick through the level, plus 1 tick of slippage;
- if the stop and the target both trade in the same minute, the stop is taken first;
- days where both sides trigger in the same minute are skipped;
- $2.50 commission per side.

There were no deviations from the pre-registration: the chart script and tests were added after the
holdout run.

## v2 results on the test period (2020-01 to 2026-11, 1,718 sessions, never used in design)

| Pre-registered test | Result | Verdict |
|---|---|---|
| **H1** More accurate than the ATR benchmark (pinball loss) | 4.2% better on highs, 2.7% on lows; 95% CIs exclude zero | **Pass** |
| **H2** Calibrated: the 85% level holds 82-88% of days, the 97% level 95-99% | 85.3% / 84.8% and 97.3% / 97.4% | **Pass** |
| **H3** Catch rate (v1's metric), vs simple benchmarks | 52.6%; overnight high/low 56.1%, floor pivots 54.7% | Reported: v2 is mid-pack |
| **H4** Confluence with nearby structure makes a level hold more often | No effect (as in development) | Reported: no effect |
| **H5** Breakout rule makes money after costs, deflated Sharpe ≥ 0.95 | +0.052 R per trade, t = 1.33, deflated Sharpe 0.48 | **Fail** |

![calibration](charts/calibration_test.png)

**What this means.** v2 is a good *probability forecast*: the levels mean what they say,
and they beat the standard ATR approach out of sample. On its own, though, it is not a
proven *trading edge*:

- The pre-registered breakout rule earned the same +0.052 R per trade after costs in both
  periods.
- That is not enough to clear a strict bar that also counts the seven variants tried.
- The one robust trading result is directional. Fading the extreme lost money in both
  periods (−0.11 R and −0.06 R per trade), while trading the break did not. Moves through
  these levels tend to carry on.

![equity](charts/equity_r.png)

## How it works

**1. How big will today's range be?** This is a HAR-X regression, a standard model from the
realised-volatility literature (Corsi 2009), with an implied-volatility term. It regresses
the log of the 09:30-16:00 range on:
- the average range of the last 1, 5 and 22 sessions;
- yesterday's **VXN** close (the options-implied volatility of the Nasdaq-100);
- the overnight range;
- a Monday dummy.

Implied volatility carries the most weight (coefficient 0.57). Out of sample, the forecast
explains 48% of the variation in the log range over 2020-2026 (R² 0.48).

**2. How is the range split between up and down?** Quantile regressions model how far the
high and the low reach from the open, measured in units of the forecast range. The inputs
are:
- where the open sits within the overnight range;
- the overnight move;
- the VIX term structure (VIX9D/VIX);
- the 5-day move.

Quantiles are re-sorted so they can never cross.

**3. Levels.** The pivot is the 50% quantile, the extreme the 85% quantile and the stop the
97% quantile, each converted back to prices.

Everything is fitted **walk-forward**: the model used in a given year only ever saw earlier
years. Unit tests check that changing a day's outcome, or a whole year's, cannot change
the forecast made for it.

![skill](charts/skill_by_year.png)

## Things I checked and what they showed

- **Which inputs matter.** Removing the conditional shape model barely changes accuracy:
  it helps on the upside and slightly hurts on the downside. The skill comes from the
  volatility forecast, mainly implied vol. This is reported rather than hidden.
- **Confluence.** v1 flagged levels where several signals agree (×2, ×3). I tested this
  directly: a nearby prior-day high, low or close, or the overnight high or low, did **not**
  make a level more likely to hold, in either period. It was not added to v2.
- **Catch rate.** A level within 0.1 ATR of the high or low is v1's metric. Under it, the
  overnight high and low beat every model, and v2 sits mid-pack. This is a known feature of
  NQ (overnight extremes act as magnets), and it is why the catch rate alone is a weak test.
- **Costs and fills.** Limit entries need a one-tick trade-through. Stop entries, stop exits
  and close exits pay one tick of slippage, plus $2.50 per side in commission. When a stop
  and a target fall in the same minute, the stop is assumed to come first.

![catch](charts/catch_rate_test.png)
![example](charts/example_day.png)

## Use it

```bash
pip install pandas pyarrow numpy statsmodels scipy matplotlib
scripts/fetch_data.sh           # public NQ 1-minute bars + VXN/VIX (~160 MB)
python3 src/data.py             # sessions, overnight stats, flags
python3 src/evaluate.py dev     # 2012-2019
python3 src/evaluate.py test    # 2020-2026
python3 src/report.py           # charts
python3 -m unittest discover -s tests

# levels for a new session, from that morning's open and overnight range
python3 src/levels_today.py --date 2026-11-25 --open 25010 --on-open 24960 --on-high 25080 --on-low 24890
```

**Data:** NQ 1-minute bars (unadjusted front month, New York time, June 2010 to November
2026) and Cboe VXN, VIX and VIX9D daily closes. Both come from the public
[nq-futures-stats-research](https://github.com/TamaraKGreen/nq-futures-stats-research)
repository; they are downloaded, not committed. Half days and thin sessions are excluded.
Roll weeks are kept: prices are unadjusted, so prior-day levels are slightly off for a few
days a year.

**Deviations from the pre-registration:**
1. A divide-by-zero in the *reported* R multiple was fixed after the test run. It occurred
   on trades whose stop equalled the entry. No P&L figure changed.
2. `report.py` and `levels_today.py` were added after the run.

**Next steps:** a TradingView (Pine Script) version for live use, and a regime filter for the
breakout rule, which would have to be tested on data after November 2026.

Part of my wider markets research at [Sharp Markets](https://github.com/SachinMS206/Sharp-Markets).

*Built with LLM coding assistance; design decisions, pre-registration and conclusions are mine.*
