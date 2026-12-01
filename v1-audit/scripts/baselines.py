"""Simple, public level-setting methods scored with the same 'caught the high / low' test.

Every method sets 4 levels before the day starts (2 above, 2 below, like the indicator's
two pivots + two extremes) using only earlier days. A side is caught when a level sits
within `tol` of that day's extreme. `tol` is measured as a fraction of ATR(14), so it
scales with the market; results are reported over a range of tolerances because the
indicator's own tolerance is not public.
"""
import numpy as np
import pandas as pd

TOLS = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def atr(d, n=14):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean().shift()          # known before the day starts


def levels(d, method, rng=None):
    a = atr(d)
    ph, pl, pc = d.high.shift(), d.low.shift(), d.close.shift()
    o = d.open
    if method == 'floor_pivots':                 # classic R1/R2, S1/S2 from yesterday
        p = (ph + pl + pc) / 3
        up = [2 * p - pl, p + (ph - pl)]
        dn = [2 * p - ph, p - (ph - pl)]
    elif method == 'atr_bands':                  # open +/- 0.5 and 1.0 ATR
        up = [o + .5 * a, o + a]
        dn = [o - .5 * a, o - a]
    elif method == 'prior_day':                  # yesterday's high/low and +/- 0.5 ATR beyond them
        up = [ph, ph + .5 * a]
        dn = [pl, pl - .5 * a]
    elif method == 'random':                     # 4 levels uniform in open +/- 1.5 ATR
        r = rng.uniform(-1.5, 1.5, size=(len(d), 4)) * a.values[:, None] + o.values[:, None]
        cols = [pd.Series(r[:, i], index=d.index) for i in range(4)]
        return cols, cols, a
    else:
        raise ValueError(method)
    return up, dn, a


def score(d, method, tol, seed=0):
    up, dn, a = levels(d, method, np.random.default_rng(seed))
    allv = up + dn if method != 'random' else up
    near = lambda x: np.min([(lv - x).abs() for lv in allv], axis=0) <= tol * a
    ok = a.notna()
    h, l = near(d.high)[ok], near(d.low)[ok]
    return pd.DataFrame({'hod': h, 'lod': l, 'either': h | l}, index=d.index[ok])


def table(d, methods=('floor_pivots', 'atr_bands', 'prior_day', 'random'), tols=TOLS):
    rows = []
    for m in methods:
        for t in tols:
            s = score(d, m, t)
            rows.append(dict(method=m, tol_atr=t, **s.mean().round(4).to_dict()))
    return pd.DataFrame(rows)


def random_n(d, n, tol, seed=0, width=1.5):
    """n random levels uniform in open +/- width*ATR: how many 'boxes' does luck need?"""
    a = atr(d)
    ok = a.notna()
    d, a = d[ok], a[ok]
    r = np.random.default_rng(seed).uniform(-width, width, size=(len(d), n))
    lv = r * a.values[:, None] + d.open.values[:, None]
    h = (np.abs(lv - d.high.values[:, None]) <= tol * a.values[:, None]).any(axis=1)
    l = (np.abs(lv - d.low.values[:, None]) <= tol * a.values[:, None]).any(axis=1)
    return pd.Series({'hod': h.mean(), 'lod': l.mean(), 'either': (h | l).mean()})
