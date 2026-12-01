"""Forecasts used by v3, all walk-forward (the model for year Y is fitted on sessions before Y).

rhat930  v2's HAR-X forecast of the log RTH range, known at 09:30.
rhat10   forecast at 10:00 of the rest-of-day range (10:00-16:00): OLS of its log on log rhat930,
         log opening-range size and log |opening-range return|; the opening half hour carries a lot
         of information about how big the rest of the day will be.
q_up/q_dn  empirical quantiles of the standardised rest-of-day excursions above/below the 10:00 price.
"""
import sys, os
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(__file__))
from model import WalkForward

QS = (0.50, 0.85, 0.97)


def forecasts(df_all: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    wf, _ = WalkForward(sessions).run()
    d = df_all.join(np.log(wf.rhat).rename("lr930"), how="left")
    d["y10"] = np.log(np.log(d.rest_h / d.rest_l).clip(lower=1e-5))
    d["x_or"] = np.log(d.or_rng.clip(lower=1e-5))
    d["x_ret"] = np.log(d.or_ret.abs().clip(lower=1e-5))
    d["u10"] = np.log(d.rest_h / d.p10).clip(lower=0)
    d["d10"] = np.log(d.p10 / d.rest_l).clip(lower=0)
    X = ["lr930", "x_or", "x_ret"]
    out = []
    for yr in range(2012, d.index.year.max() + 1):
        tr = d[(d.index.year < yr) & d.usable & d[X + ["y10"]].notna().all(axis=1)]
        te = d[(d.index.year == yr) & d[X].notna().all(axis=1)]
        if te.empty or len(tr) < 300:
            continue
        f = sm.OLS(tr.y10, sm.add_constant(tr[X])).fit()
        r_tr = np.exp(f.fittedvalues)
        r_te = np.exp(f.predict(sm.add_constant(te[X], has_constant="add")))
        o = pd.DataFrame({"rhat930": np.exp(te.lr930), "rhat10": r_te, "r2_10": f.rsquared}, index=te.index)
        for q in QS:
            o[f"qu{int(q * 100)}"] = np.quantile(tr.u10 / r_tr, q)
            o[f"qd{int(q * 100)}"] = np.quantile(tr.d10 / r_tr, q)
        out.append(o)
    return pd.concat(out)
