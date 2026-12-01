"""The v3 strategy family, declared in full before any of it was run.

ORB  opening-range breakout: range = first L minutes (L in 5, 15, 30); buy stop above the range high,
     sell stop below the low, first trigger only, entries until 15:00. Stop: opposite side of the
     range, or its midpoint. Exit: the close, or a target of entry +/- k x range (k = 1, 2).
     3 x 2 x 3 = 18 variants.
MOM  intraday momentum (Gao, Han, Li & Zhou 2018): trade the last 30 minutes (15:30 -> close) in the
     direction of the morning move. Signal: overnight open -> 10:00; 09:30 -> 10:00; or overnight
     open -> 10:00 only when the move exceeds its trailing 250-day median size. 3 variants.
MB   model breakout at 10:00: v2's quantile levels re-forecast at 10:00 with the opening range
     (see v3_model.py); trade the break of the 85% level, stop at the 50% level, target the 97%
     level, else the close. 3 variants: no filter / only when forecast range is above its
     trailing median / only when VIX9D <= VIX (no front-end stress).
FILT added after the first ORB/MOM run on the design period (counted as trials): ORB with filters
     from the 09:30 range forecast (v2's HAR-X model, walk-forward): trade only when the opening
     range has used less than its trailing-median share of the forecast range ("compression"),
     for L15/mid and L30/opposite; and only when the forecast range is above its trailing median.
     3 variants.
Total 27 new variants; with v2's 7 the deflated Sharpe counts N = 34 trials.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v3_sim import breakout_day, TICK, PV, COMM

ORB_GRID = [(L, stop, ex) for L in (5, 15, 30) for stop in ("opposite", "mid") for ex in ("close", 1.0, 2.0)]
MOM_GRID = ["first30", "or_ret", "first30_big"]
MB_GRID = ["none", "high_vol", "calm_front"]


def orb_daily(days, arrays, L, stop, ex, slip=1, unit="usd", allow=None):
    """Daily P&L. unit='usd' for one contract, 'R' for P&L divided by the dollar risk taken
    (equivalent to sizing every trade to the same risk). allow: optional set of days to trade."""
    out = {}
    for d in days:
        if d not in arrays:
            continue
        t, h, l, c = arrays[d]
        k = t < L
        if k.sum() < L * 0.8:
            continue
        H, Lo = h[k].max(), l[k].min()
        rng = H - Lo
        if rng <= 0:
            continue
        if stop == "opposite":
            su, sd = Lo, H
        else:
            su = sd = (H + Lo) / 2
        if ex == "close":
            gu = gd = None
        else:
            gu, gd = H + ex * rng, Lo - ex * rng
        if allow is not None and d not in allow:
            out[d] = 0.0
            continue
        r = breakout_day(t, h, l, c, H, Lo, su, sd, gu, gd, L, 330, slip)
        if r is None:
            out[d] = 0.0
        else:
            usd = r[0] * PV - 2 * COMM
            out[d] = usd if unit == "usd" else usd / max(r[1] * PV, 1e-9)
    return pd.Series(out).reindex(days).fillna(0.0)


def mom_daily(df, variant, slip=1, unit="usd"):
    sig = np.sign(df["or_ret"] if variant == "or_ret" else df["first30"])
    if variant == "first30_big":
        size = df["first30"].abs()
        thr = size.shift(1).rolling(250, min_periods=120).median()
        sig = sig.where(size > thr, 0.0)
    entry, exit_ = df["p1530"], df["rth_c"]
    pts = sig * (exit_ - entry) - (sig != 0) * 2 * slip * TICK
    usd = (pts * PV - (sig != 0) * 2 * COMM).fillna(0.0)
    if unit == "usd":
        return usd
    risk = (df["p1530"] * df["rv"].shift(1).rolling(20, min_periods=10).mean().pow(0.5) * PV).fillna(np.inf)
    return (usd / risk).fillna(0.0)            # per unit of trailing daily volatility
