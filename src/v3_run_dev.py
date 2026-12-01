"""Run the declared ORB and MOM families on the design period only (to 2025-06-30)."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from v3_sim import day_arrays, stats
from v3_strategies import ORB_GRID, MOM_GRID, orb_daily, mom_daily

df = pd.read_csv("data/v3_sessions.csv", index_col=0, parse_dates=True)
df = df[df.usable & (df.split == "dev")]
days = df.index
m = pd.read_parquet("data/rth_minutes.parquet")
m = m[m.sess.isin(days)]
arr = day_arrays(m)
cols = {}
for L, st, ex in ORB_GRID:
    cols[f"ORB L{L} stop:{st} exit:{ex}"] = orb_daily(days, arr, L, st, ex)
for v in MOM_GRID:
    cols[f"MOM {v}"] = mom_daily(df, v)
P = pd.DataFrame(cols)
P.to_parquet("results/v3_dev_daily.parquet")
rows = {k: stats(P[k], n_trials=31) for k in P}
R = pd.DataFrame(rows).T
pd.set_option("display.width", 220)
print(R[["trades", "total_usd", "mean_usd", "sharpe", "t", "max_dd_usd", "hit", "psr0"]].round(3).sort_values("sharpe", ascending=False))
