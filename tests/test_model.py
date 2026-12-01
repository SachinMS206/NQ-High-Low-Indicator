import os, sys, unittest
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from model import WalkForward, features, levels, QS  # noqa: E402
from metrics import pinball, coverage  # noqa: E402


def toy(n=900, seed=3):
    """Synthetic sessions with the same columns as data/sessions.csv."""
    r = np.random.default_rng(seed)
    idx = pd.bdate_range('2009-01-01', periods=n)
    vol = np.exp(np.cumsum(r.normal(0, .05, n)) * .3) * .012
    c = 1000 * np.exp(np.cumsum(r.normal(0, vol)))
    o = c * np.exp(r.normal(0, vol / 3))
    h = np.maximum(o, c) * np.exp(np.abs(r.normal(0, vol / 2)))
    l = np.minimum(o, c) * np.exp(-np.abs(r.normal(0, vol / 2)))
    on_o = o * np.exp(r.normal(0, vol / 4))
    s = pd.DataFrame({'o': o, 'h': h, 'l': l, 'c': c, 'on_o': on_o,
                      'on_h': np.maximum(o, on_o) * (1 + vol / 4), 'on_l': np.minimum(o, on_o) * (1 - vol / 4),
                      'vxn': vol * np.sqrt(252) * 100 * 1.1, 'vix': 20.0, 'vix9d': 19.0, 'usable': True}, index=idx)
    return s


class NoLookAhead(unittest.TestCase):
    def test_prediction_for_a_day_ignores_that_day(self):
        s = toy()
        p1, _ = WalkForward(s, first_year=2011).run()
        d = p1.index[100]
        e = s.copy()
        e.loc[d, 'h'] *= 1.05; e.loc[d, 'l'] *= .95; e.loc[d, 'c'] *= 1.03
        p2, _ = WalkForward(e, first_year=2011).run()
        pd.testing.assert_series_equal(p1.loc[d], p2.loc[d])

    def test_model_for_a_year_ignores_that_year(self):
        s = toy()
        p1, c1 = WalkForward(s, first_year=2011).run()
        e = s.copy()
        yr = e.index.year == 2011
        e.loc[yr, 'h'] *= 1.2                                  # change all of 2011's outcomes
        _, c2 = WalkForward(e, first_year=2011).run()
        pd.testing.assert_series_equal(c1.iloc[0], c2.iloc[0])  # the 2011 model is unchanged


class Shape(unittest.TestCase):
    def test_quantiles_never_cross_and_levels_are_ordered(self):
        s = toy()
        p, _ = WalkForward(s, first_year=2011).run()
        up = p[[f'up_{q:.2f}' for q in QS]].values
        self.assertTrue((np.diff(up, axis=1) >= -1e-12).all())
        L = levels(s, p)
        self.assertTrue((L.stop_up >= L.extreme_up).all() and (L.extreme_up >= L.pivot_up).all())
        self.assertTrue((L.stop_dn <= L.extreme_dn).all() and (L.extreme_dn <= L.pivot_dn).all())


class Metrics(unittest.TestCase):
    def test_pinball_is_minimised_by_true_quantiles(self):
        r = np.random.default_rng(0)
        z = r.normal(size=20000)
        qs = [.1, .5, .9]
        true = {q: np.quantile(z, q) for q in qs}
        off = {q: v + .3 for q, v in true.items()}
        self.assertLess(pinball(z, true, qs), pinball(z, off, qs))
        cov = coverage(z, true, qs)
        self.assertTrue(np.allclose(cov.values, qs, atol=.01))


if __name__ == '__main__':
    unittest.main()
