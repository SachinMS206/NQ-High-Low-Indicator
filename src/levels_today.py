"""Print the v2 levels for a session, using every completed session before it.

    python3 src/levels_today.py --date 2026-11-25 --open 25010 --on-open 24960 --on-high 25080 --on-low 24890 \
        [--vxn 33.3 --vix 23.8 --vix9d 24.1]

Implied-vol closes default to the latest values in data/ before --date.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(__file__))
from model import features, fit_vol, fit_shape, shape_x, predict_q, VOL_X, QS, PIVOT_Q, EXTREME_Q, STOP_Q
from data import vol_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    for k in ('open', 'on-open', 'on-high', 'on-low'):
        ap.add_argument(f'--{k}', type=float, required=True)
    for k in ('vxn', 'vix', 'vix9d'):
        ap.add_argument(f'--{k}', type=float)
    a = ap.parse_args()
    d = pd.Timestamp(a.date)
    s = pd.read_csv('data/sessions.csv', index_col=0, parse_dates=True)
    s = s[s.index < d]
    row = dict(o=a.open, h=np.nan, l=np.nan, c=np.nan, on_o=a.on_open, on_h=a.on_high, on_l=a.on_low, usable=False)
    for k in ('vxn', 'vix', 'vix9d'):
        v = getattr(a, k)
        row[k] = v if v is not None else vol_index(k.upper())[lambda x: x.index < d].iloc[-1]
    s = pd.concat([s, pd.DataFrame(row, index=[d])])
    f = features(s)
    ok = s.usable.astype(bool) & f[VOL_X + ['y', 'u', 'd']].notna().all(axis=1) & np.isfinite(f.y)
    tr = f[ok]
    vol = fit_vol(tr)
    rh_tr = np.exp(vol.fittedvalues)
    te = f.loc[[d]]
    rh = float(np.exp(vol.predict(sm.add_constant(te[VOL_X], has_constant='add'))).iloc[0])
    Xtr, Xte = shape_x(tr, rh_tr), shape_x(te, pd.Series(rh, index=te.index))
    qu = predict_q(fit_shape(tr.u / rh_tr, Xtr), Xte).iloc[0]
    qd = predict_q(fit_shape(tr.d / rh_tr, Xtr), Xte).iloc[0]
    o = a.open
    print(f'NQ v2 levels for {d.date()}  (open {o:.2f}, forecast RTH range {o * (np.exp(rh) - 1):.0f} pts)')
    for name, q in (('stop +', STOP_Q), ('extreme +', EXTREME_Q), ('pivot +', PIVOT_Q)):
        print(f'  {name:<10} {o * np.exp(rh * qu[q]):10.2f}   high stays below on {q:.0%} of days')
    for name, q in (('pivot -', PIVOT_Q), ('extreme -', EXTREME_Q), ('stop -', STOP_Q)):
        print(f'  {name:<10} {o * np.exp(-rh * qd[q]):10.2f}   low stays above on {q:.0%} of days')


if __name__ == '__main__':
    main()
