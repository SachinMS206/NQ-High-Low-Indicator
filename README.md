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

## Results on the test period (2020-01 to 2026-11, 1,718 sessions, never used in design)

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
