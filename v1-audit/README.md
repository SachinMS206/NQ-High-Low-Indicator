# High/Low of Day indicator v1: an independent check

> v1 has been replaced by [v2](../), which was rebuilt from scratch and pre-registered. This folder is kept as the record of the check that led to the rebuild.

I co-developed an indicator for Nasdaq-100 futures (NQ) that sets daily levels where the
day's high or low is likely to form. Its backtest says that on **91.7%** of 4,727 days at
least one level caught the high or the low. This folder tests that number with public data
and simple benchmarks.

v1's formulas are not available. What is public here is its day-by-day outcome record (`results/indicator_outcomes.csv`: caught the high?
caught the low?) and everything needed to check it.

## What I found

**1. The headline numbers reproduce exactly.** Re-scoring the outcome file gives 59.1% (high),
66.0% (low) and 91.7% (either side) on 4,727 rows.

**2. The backtest split days at midnight, not at the 18:00 futures open.** Rebuilding daily
bars from public 1-minute NQ data, 4,701 of the 4,701 dated rows match calendar days
(00:00-24:00 New York time). On CME sessions the period has only 3,904 trading days. The
extra rows are mostly **774 Sunday-evening stubs** (18:00-24:00) counted as days, plus 26
rows with no date. The result survives the clean-up: on Monday-Friday rows the either-side
rate is **92.0%**.

| Rows | Days | High | Low | Either |
|---|---:|---:|---:|---:|
| All rows (as published) | 4,727 | 59.1% | 66.0% | 91.7% |
| Monday-Friday only | 3,927 | 58.3% | 69.6% | 92.0% |
| Sunday-evening stubs only | 774 | 62.7% | 47.3% | 89.7% |
| Last 90 dated rows | 90 | 55.6% | 74.4% | 91.1% |

**3. Whether 91.7% is impressive depends on the catch window, so I measured that.** I gave
four simple, public methods the same job (four levels per day, set before the day starts)
and scored them with a window that grows from 0.02 to 0.30 × ATR(14).

![baselines](charts/baselines_vs_tolerance.png)

| Catch window | ≈ points in 2025 | Best simple method |
|---|---:|---:|
| ±0.05 ATR | ±17 | 24.6% |
| ±0.10 ATR | ±35 | 46.4% |
| ±0.20 ATR | ±70 | 79.7% |
| ±0.30 ATR | ±104 | 92.8% (yesterday's high/low) |

So with a tight window (a few ticks to ~0.1 ATR), 91.7% is far above anything a simple rule
achieves. With a window near 0.3 ATR, yesterday's high and low do as well. The indicator's
exact window is the one number this study cannot see. It is the next thing to publish.

**4. The "lots of boxes" objection, quantified.** Random levels spread around the open reach
91.7% once there are about **20 of them** at a ±0.10 ATR window, or about **40** at ±0.05.
At four random levels the rate is 10-43%, depending on the window. How many levels v1's hit
rate counted cannot be recovered from its outcome file, which is one reason v2 was rebuilt
with a fixed, published level set.

![random levels](charts/random_levels.png)

**5. Stable across regimes, asymmetric by direction.** The either-side rate stays between
84% and 96% every year. Underneath, the low is caught far more often after big sell-offs
(84% in the largest quintile) than the high is after big rallies (32%). Down days are caught
95% of the time, up days 89%. That fits downside levels set wider than upside ones, the way
index option skew prices bigger falls than rallies.

![by year](charts/hit_rate_by_year.png)
![asymmetry](charts/move_size_asymmetry.png)

## What would make this conclusive

Publishing, for each day, the four level prices and the catch rule (touch, within N points,
or inside a box). Then this code can score the indicator and the benchmarks with the same
rule, and the comparison in point 3 becomes a single number.

## Reproduce

```bash
pip install pandas pyarrow matplotlib openpyxl
scripts/fetch_data.sh                    # ~150 MB of public 1-minute NQ bars into raw/ (run from v1-audit/)
python3 scripts/build_daily.py raw data  # calendar-day and CME-session daily bars
python3 scripts/study.py                 # results/*.csv and charts/*.png
python3 -m unittest discover -s tests    # CV numbers, no look-ahead, sanity checks
```

**Data:** 1-minute NQ front-month bars, June 2010 - August 2025, from the public
[nq-futures-stats-research](https://github.com/TamaraKGreen/nq-futures-stats-research)
repository (its documented February 2012 ×100 price error is corrected in `build_daily.py`).
Raw data is downloaded, not committed.

**Method notes:** ATR(14) is computed on the same calendar days and lagged one day, so every
benchmark level is known before the day it is scored on (tested in `tests/`). Prices are
unadjusted front month, which only matters for levels that compare across a contract roll.

*The study code was written with LLM assistance; the indicator and its backtest are my own work with my co-developer.*
