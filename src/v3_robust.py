"""Robustness battery on the design period (to 2025-06-30). Nothing here reads the holdout.

1. Forecast skill: does the 10:00 opening range improve the rest-of-day range forecast out of sample?
2. Candidate = equal-weight ensemble of the six exit-at-close ORB variants (chosen as a family, not
   the single best variant, to keep selection bias small):
   costs, long vs short, volatility regimes, parameter stability, Monte Carlo drawdowns, and the
   minimum track record length needed to confirm it.
"""
import sys, json, math
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, skew, kurtosis
sys.path.insert(0, "src")
from v3_sim import day_arrays, stats, stationary_bootstrap, pbo
from v3_strategies import orb_daily

A = pd.read_csv("data/v3_sessions.csv", index_col=0, parse_dates=True)
F = pd.read_csv("results/v3_forecasts.csv", index_col=0, parse_dates=True)
df = A[A.usable & (A.split == "dev")].join(F, how="inner")
out = {}

# 1. forecast skill, walk-forward OOS R^2 of log rest-of-day range
d = df.copy()
d["y"] = np.log(np.log(d.rest_h / d.rest_l))
d["lr930"] = np.log(d.rhat930); d["x_or"] = np.log(d.or_rng); d["x_ret"] = np.log(d.or_ret.abs().clip(lower=1e-5))
pred = {"09:30 forecast only": ["lr930"], "with opening range": ["lr930", "x_or", "x_ret"]}
res = {k: [] for k in pred}
for yr in range(d.index.year.min() + 2, d.index.year.max() + 1):
    tr, te = d[d.index.year < yr], d[d.index.year == yr]
    for k, X in pred.items():
        f = sm.OLS(tr.y, sm.add_constant(tr[X])).fit()
        res[k].append(pd.Series(f.predict(sm.add_constant(te[X], has_constant="add")), index=te.index))
oos = {}
for k in pred:
    p = pd.concat(res[k]); y = d.y.reindex(p.index)
    oos[k] = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
out["forecast_oos_r2"] = {k: round(v, 3) for k, v in oos.items()}
# coverage of the 85% rest-of-day level
u = d.u10 if "u10" in d else np.log(d.rest_h / d.p10)
cov_up = (np.log(d.rest_h / d.p10) <= d.rhat10 * d.qu85).mean()
cov_dn = (np.log(d.p10 / d.rest_l) <= d.rhat10 * d.qd85).mean()
out["coverage_85"] = {"up": round(cov_up, 3), "down": round(cov_dn, 3)}

# 2. candidate
days = df.index
m = pd.read_parquet("data/rth_minutes.parquet"); m = m[m.sess.isin(days)]
arr = day_arrays(m)
VARS = [(L, st) for L in (5, 15, 30) for st in ("opposite", "mid")]
def ens(slip=1, allow=None, side=None):
    cols = []
    for L, st in VARS:
        cols.append(orb_daily(days, arr, L, st, "close", slip=slip, unit="R", allow=allow))
    return pd.concat(cols, axis=1).mean(axis=1)
base = ens()
out["candidate"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats(base, 1).items()}
out["costs"] = {f"slip_{s}_ticks": round(stats(ens(slip=s), 1)["sharpe"], 3) for s in (0, 1, 2, 3)}
# regimes: forecast-range terciles relative to trailing year
rel = df.rhat930 / df.rhat930.shift(1).rolling(250, min_periods=120).median()
terc = pd.qcut(rel, 3, labels=["calm", "normal", "volatile"])
out["regimes"] = {str(k): round(stats(base[terc == k], 1)["sharpe"], 3) for k in ["calm", "normal", "volatile"]}
out["by_year"] = base.groupby(base.index.year).apply(lambda x: round(x.mean() / x.std() * math.sqrt(252), 2)).to_dict()
# parameter stability: L from 5 to 60 minutes x stop
grid = {}
for L in (5, 10, 15, 20, 30, 45, 60):
    for st in ("opposite", "mid"):
        grid[f"{L}|{st}"] = round(stats(orb_daily(days, arr, L, st, "close", unit="R"), 1)["sharpe"], 3)
out["stability_grid_sharpe"] = grid
# Monte Carlo drawdowns, 1-year horizon, stationary bootstrap
x = base.values
r = np.random.default_rng(1)
dds, finals = [], []
for b in range(2000):
    idx = []
    i = r.integers(len(x))
    while len(idx) < 252:
        idx.append(i); i = r.integers(len(x)) if r.random() < 1 / 20 else (i + 1) % len(x)
    e = np.cumsum(x[idx]); dds.append((e - np.maximum.accumulate(e)).min()); finals.append(e[-1])
out["mc_1y"] = {"maxdd_R_p50": round(float(np.percentile(dds, 50)), 2), "maxdd_R_p95": round(float(np.percentile(dds, 5)), 2),
                "pnl_R_p5": round(float(np.percentile(finals, 5)), 2), "pnl_R_p50": round(float(np.percentile(finals, 50)), 2),
                "p_losing_year": round(float(np.mean(np.array(finals) < 0)), 3)}
bs = stationary_bootstrap(x, lambda z: z.mean() / z.std() * math.sqrt(252), n=1000)
out["sharpe_ci95"] = [round(float(v), 2) for v in np.percentile(bs, [2.5, 97.5])]
# minimum track record length (Bailey & Lopez de Prado 2012) to reject SR <= 0 at 95%
sr = x.mean() / x.std(); g3, g4 = skew(x), kurtosis(x, fisher=False)
out["min_track_record_days"] = int(1 + (1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) * (norm.ppf(0.95) / sr) ** 2) if sr > 0 else None
json.dump(out, open("results/v3_dev_robustness.json", "w"), indent=1, default=float)
base.to_frame("candidate_R").to_csv("results/v3_dev_candidate_daily.csv")
print(json.dumps(out, indent=1, default=float))
