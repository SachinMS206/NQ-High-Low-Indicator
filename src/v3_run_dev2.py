"""Full declared family on the design period, P&L in R (every trade sized to the same risk)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from v3_sim import day_arrays, stats, breakout_day, PV, COMM
from v3_strategies import ORB_GRID, MOM_GRID, orb_daily, mom_daily
from v3_model import forecasts

ALL = pd.read_csv("data/v3_sessions.csv", index_col=0, parse_dates=True)
S = pd.read_csv("data/sessions.csv", index_col=0, parse_dates=True)
F = forecasts(ALL, S)
F.to_csv("results/v3_forecasts.csv")
df = ALL[ALL.usable & (ALL.split == "dev")].join(F, how="inner")
days = df.index
m = pd.read_parquet("data/rth_minutes.parquet"); m = m[m.sess.isin(days)]
arr = day_arrays(m)
cols = {}
for L, st, ex in ORB_GRID:
    cols[f"ORB L{L} stop:{st} exit:{ex}"] = orb_daily(days, arr, L, st, ex, unit="R")
for v in MOM_GRID:
    cols[f"MOM {v}"] = mom_daily(df, v, unit="R")
# model breakout at 10:00
def mb(allow=None):
    out = {}
    for d in days:
        r = df.loc[d]; t, h, l, c = arr[d]
        if allow is not None and not allow.get(d, False):
            out[d] = 0.0; continue
        lv = lambda q, s: r.p10 * np.exp(s * r.rhat10 * r[f"q{'u' if s > 0 else 'd'}{q}"])
        res = breakout_day(t, h, l, c, lv(85, 1), lv(85, -1), lv(50, 1), lv(50, -1), lv(97, 1), lv(97, -1), 30, 330)
        out[d] = 0.0 if res is None else (res[0] * PV - 2 * COMM) / max(res[1] * PV, 1e-9)
    return pd.Series(out)
hv = (df.rhat930 > df.rhat930.shift(1).rolling(250, min_periods=120).median())
calm = (df.vix9d <= df.vix) | df.vix9d.isna()
cols["MB none"] = mb()
cols["MB high_vol"] = mb(hv.to_dict())
cols["MB calm_front"] = mb(calm.to_dict())
used = df.or_rng / df.rhat930
comp = used < used.shift(1).rolling(250, min_periods=120).median()
cols["FILT L15 mid compressed"] = orb_daily(days, arr, 15, "mid", "close", unit="R", allow=set(days[comp.values]))
cols["FILT L30 opposite compressed"] = orb_daily(days, arr, 30, "opposite", "close", unit="R", allow=set(days[comp.values]))
cols["FILT L15 mid high_vol"] = orb_daily(days, arr, 15, "mid", "close", unit="R", allow=set(days[hv.values]))
P = pd.DataFrame(cols).fillna(0.0)
P.to_parquet("results/v3_dev_daily_R.parquet")
srs = P.mean() / P.std()
R = pd.DataFrame({k: stats(P[k], n_trials=34, sr_var=float(srs.var())) for k in P}).T
pd.set_option("display.width", 230, "display.max_rows", 50)
print(R[["trades", "mean_usd", "sharpe", "t", "hit", "psr0", "dsr"]].astype(float).round(3).sort_values("sharpe", ascending=False).to_string())
print("R2 of 10:00 rest-of-day range forecast (in-sample, last fit):", round(F.r2_10.iloc[-1], 3))
