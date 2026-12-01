"""One-time scoring of the pre-registered v3 tests on the holdout (2025-07-01 .. 2026-11-24)."""
import sys, json, math
import numpy as np, pandas as pd
import statsmodels.api as sm
sys.path.insert(0, "src")
from v3_sim import day_arrays, stats, stationary_bootstrap
from v3_strategies import orb_daily

A = pd.read_csv("data/v3_sessions.csv", index_col=0, parse_dates=True)
F = pd.read_csv("results/v3_forecasts.csv", index_col=0, parse_dates=True)
ho = A[A.usable & (A.split == "holdout")].join(F, how="inner")
days = ho.index
m = pd.read_parquet("data/rth_minutes.parquet"); m = m[m.sess.isin(days)]
arr = day_arrays(m)
VARS = [(L, st) for L in (5, 15, 30) for st in ("opposite", "mid")]
ens = lambda slip: pd.concat([orb_daily(days, arr, L, st, "close", slip=slip, unit="R") for L, st in VARS], axis=1).mean(axis=1)
c1, c2 = ens(1), ens(2)
out = {"sessions": len(days)}
s1 = stats(c1, 1); out["T1_candidate"] = {k: round(float(v), 4) for k, v in s1.items()}
out["T1_pass"] = bool(s1["sharpe"] > 0)
bs = stationary_bootstrap(c1.values, lambda z: z.mean() / z.std() * math.sqrt(252), n=1000)
out["T1_sharpe_ci95"] = [round(float(v), 2) for v in np.percentile(bs, [2.5, 97.5])]
out["T2_sharpe_slip2"] = round(float(stats(c2, 1)["sharpe"]), 3)
cu = float((np.log(ho.rest_h / ho.p10) <= ho.rhat10 * ho.qu85).mean())
cd = float((np.log(ho.p10 / ho.rest_l) <= ho.rhat10 * ho.qd85).mean())
out["T3_coverage_85"] = {"up": round(cu, 3), "down": round(cd, 3), "pass": bool(0.82 <= cu <= 0.88 and 0.82 <= cd <= 0.88)}
# T4: holdout R^2, both models fitted on the design period only
A2 = A[A.usable].join(F[["rhat930"]], how="inner")
A2["y"] = np.log(np.log(A2.rest_h / A2.rest_l)); A2["lr930"] = np.log(A2.rhat930)
A2["x_or"] = np.log(A2.or_rng); A2["x_ret"] = np.log(A2.or_ret.abs().clip(lower=1e-5))
tr, te = A2[A2.split == "dev"], A2[A2.split == "holdout"]
r2 = {}
for k, X in {"0930_only": ["lr930"], "with_opening_range": ["lr930", "x_or", "x_ret"]}.items():
    f = sm.OLS(tr.y, sm.add_constant(tr[X])).fit()
    p = f.predict(sm.add_constant(te[X], has_constant="add"))
    r2[k] = round(float(1 - ((te.y - p) ** 2).sum() / ((te.y - te.y.mean()) ** 2).sum()), 3)
out["T4_r2"] = r2; out["T4_pass"] = r2["with_opening_range"] > r2["0930_only"]
c1.to_frame("candidate_R").to_csv("results/v3_holdout_candidate_daily.csv")
json.dump(out, open("results/v3_holdout.json", "w"), indent=1)
print(json.dumps(out, indent=1))
