"""v2 High/Low of Day model.

Step 1  volatility: HAR-X regression of log RTH range on past ranges (1/5/22 days), the
        previous VXN close (implied daily vol), the overnight range and Monday.
Step 2  shape: linear quantile regressions of the standardised excursions
        z_up = ln(H/O)/R_hat and z_dn = ln(O/L)/R_hat on what is known at 09:30
        (where the open sits in the overnight range, the overnight move, the VIX
        term structure, the 5-day move). Quantiles are re-sorted so they never cross.
Step 3  levels: O*exp(+/- R_hat * q) at the pre-registered quantiles.

Everything is fitted walk-forward: the model used in year Y is fitted only on sessions
before 1 January of year Y.
"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg

QS = np.round(np.r_[np.arange(.05, .96, .05), .97], 2)
VOL_X = ['r1', 'r5', 'r22', 'iv', 'onr', 'mon']
SHAPE_X = ['onpos', 'onmove', 'term', 'mom5']
PIVOT_Q, EXTREME_Q, STOP_Q = .50, .85, .97


def features(s):
    f = pd.DataFrame(index=s.index)
    rng = np.log(s.h / s.l)
    f['y'] = np.log(rng)
    for k, n in (('r1', 1), ('r5', 5), ('r22', 22)):
        f[k] = np.log(rng.shift(1).rolling(n).mean())
    f['iv'] = np.log(s.vxn / 100 / np.sqrt(252))
    on_rng = np.log(s.on_h / s.on_l).clip(lower=1e-5)
    f['onr'] = np.log(on_rng)
    f['mon'] = (s.index.weekday == 0).astype(float)
    f['onpos'] = ((s.o - s.on_l) / (s.on_h - s.on_l)).clip(0, 1).fillna(.5) - .5
    f['onmove_raw'] = np.log(s.o / s.on_o)
    f['term'] = np.log(s.vix9d / s.vix).fillna(0.0)
    f['mom5_raw'] = np.log(s.c.shift(1) / s.c.shift(6))
    f['u'] = np.log(s.h / s.o)
    f['d'] = np.log(s.o / s.l)
    return f


def fit_vol(tr):
    X = sm.add_constant(tr[VOL_X])
    return sm.OLS(tr.y, X).fit()


def shape_x(f, rhat):
    x = pd.DataFrame(index=f.index)
    x['onpos'] = f.onpos
    x['onmove'] = (f.onmove_raw / rhat).clip(-3, 3)
    x['term'] = f.term
    x['mom5'] = (f.mom5_raw / rhat).clip(-10, 10)
    return sm.add_constant(x[SHAPE_X], has_constant='add')


def fit_shape(z, X):
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for q in QS:
            out[q] = QuantReg(z, X).fit(q=q, max_iter=5000).params
    return pd.DataFrame(out)          # rows: coefficients, cols: quantiles


def predict_q(coef, X):
    p = X.values @ coef.values        # n x len(QS)
    p = np.sort(p, axis=1)            # rearrangement: no crossing quantiles
    return pd.DataFrame(np.maximum(p, 0), index=X.index, columns=coef.columns)


class WalkForward:
    """Fit once per calendar year on all earlier usable sessions; predict that year."""

    def __init__(self, s, first_year=2012, shape=True):
        self.s, self.first_year, self.shape = s, first_year, shape
        self.f = features(s)

    def run(self):
        f, s = self.f, self.s
        ok = s.usable & f[VOL_X + ['y', 'u', 'd']].notna().all(axis=1) & np.isfinite(f.y)
        rows, coefs = [], []
        for yr in range(self.first_year, s.index.year.max() + 1):
            tr = f[ok & (f.index < f'{yr}-01-01')]
            te = f[(f.index.year == yr) & f[VOL_X].notna().all(axis=1)]
            if te.empty:
                continue
            vol = fit_vol(tr)
            rhat_tr = np.exp(vol.fittedvalues)
            rhat_te = np.exp(vol.predict(sm.add_constant(te[VOL_X], has_constant='add')))
            if self.shape:
                Xtr = shape_x(tr, rhat_tr)
                cu = fit_shape(tr.u / rhat_tr, Xtr)
                cd = fit_shape(tr.d / rhat_tr, Xtr)
                Xte = shape_x(te, rhat_te)
            else:                                   # unconditional shape (ablation)
                qa = lambda z: pd.DataFrame({q: [np.quantile(z, q)] for q in QS}, index=['const'])
                cu, cd = qa(tr.u / rhat_tr), qa(tr.d / rhat_tr)
                Xte = pd.DataFrame({'const': 1.0}, index=te.index)
            qu, qd = predict_q(cu, Xte), predict_q(cd, Xte)
            r = pd.DataFrame({'rhat': rhat_te}, index=te.index)
            for q in QS:
                r[f'up_{q:.2f}'] = qu[q]
                r[f'dn_{q:.2f}'] = qd[q]
            rows.append(r)
            coefs.append(dict(year=yr, n_train=len(tr), r2=vol.rsquared,
                              **{f'vol_{k}': v for k, v in vol.params.items()}))
        out = pd.concat(rows)
        return out, pd.DataFrame(coefs)


def levels(s, pred):
    """Price levels from predicted standardised quantiles."""
    o = s.o.reindex(pred.index)
    L = pd.DataFrame(index=pred.index)
    for name, q in (('pivot', PIVOT_Q), ('extreme', EXTREME_Q), ('stop', STOP_Q)):
        L[f'{name}_up'] = o * np.exp(pred.rhat * pred[f'up_{q:.2f}'])
        L[f'{name}_dn'] = o * np.exp(-pred.rhat * pred[f'dn_{q:.2f}'])
    L['rhat_pts'] = o * (np.exp(pred.rhat) - 1)
    return L
