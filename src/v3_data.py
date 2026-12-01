"""v3 dataset: one row per regular session with what is known at 09:30 and at 10:00, and outcomes.

Known at 09:30 : overnight move and range, past realised volatility (5-minute bars), VXN, VIX term
                 structure (previous closes), day of week.
Known at 10:00 : the opening range (09:30-09:59 high/low), its return, its realised volatility.
Outcomes       : rest-of-day high/low (10:00-15:59), close, return of the last 30 minutes.

Writes data/v3_sessions.csv.
"""
import numpy as np
import pandas as pd

DEV_END = "2025-06-30"       # design period ends here; holdout = 2025-07-01 .. 2026-11-24


def realised(g, step=5):
    """Realised variance from `step`-minute log returns inside the group."""
    c = g.close.values[step - 1::step]
    r = np.diff(np.log(c))
    return float((r ** 2).sum())


def build(data="data"):
    s = pd.read_csv(f"{data}/sessions.csv", index_col=0, parse_dates=True)
    m = pd.read_parquet(f"{data}/rth_minutes.parquet")
    m["t"] = m.mins - 570                                   # minutes after 09:30
    g = m.groupby("sess")
    rv = g.apply(realised).rename("rv")
    op = m[m.t < 30].groupby("sess")
    rest = m[m.t >= 30].groupby("sess")
    last = m[m.t >= 360].groupby("sess")                    # 15:30-15:59
    d = pd.DataFrame({
        "or_h": op.high.max(), "or_l": op.low.min(), "p10": op.close.last(),
        "or_rv": op.apply(realised, step=1),
        "rest_h": rest.high.max(), "rest_l": rest.low.min(),
        "p1530": m[m.t == 359].groupby("sess").close.last(),
        "rth_c": g.close.last(),
    }).join(rv)
    d.index.name = "date"
    d = s.join(d, how="inner")
    d["last30"] = np.log(d.rth_c / d.p1530)
    d["first30"] = np.log(d.p10 / d.on_o)                   # overnight open to 10:00, same contract
    d["or_ret"] = np.log(d.p10 / d.o)
    d["or_rng"] = np.log(d.or_h / d.or_l)
    d["on_ret"] = np.log(d.o / d.on_o)
    d["on_rng"] = np.log(d.on_h / d.on_l)
    d["day_rng"] = np.log(d.h / d.l)
    d["split"] = np.where(d.index <= DEV_END, "dev", "holdout")
    return d


if __name__ == "__main__":
    d = build()
    d.to_csv("data/v3_sessions.csv", float_format="%.6g")
    u = d[d.usable]
    print(len(d), "sessions;", int(u.usable.sum()), "usable;", u.split.value_counts().to_dict())
    print(u[["rv", "or_rng", "day_rng", "first30", "last30"]].describe().round(5))
