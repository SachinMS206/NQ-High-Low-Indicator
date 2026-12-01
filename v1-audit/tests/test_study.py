import os, sys, unittest
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from baselines import levels, score, random_n, atr  # noqa: E402


def toy(n=60, seed=1):
    r = np.random.default_rng(seed)
    c = 100 + r.normal(0, 1, n).cumsum()
    o = c + r.normal(0, .3, n)
    h = np.maximum(o, c) + r.uniform(0, 1, n)
    l = np.minimum(o, c) - r.uniform(0, 1, n)
    return pd.DataFrame({'open': o, 'high': h, 'low': l, 'close': c},
                        index=pd.bdate_range('2020-01-01', periods=n))


class Outcomes(unittest.TestCase):
    def setUp(self):
        self.o = pd.read_csv(os.path.join(ROOT, 'results/indicator_outcomes.csv'))

    def test_cv_numbers_reproduce(self):
        self.assertEqual(len(self.o), 4727)
        self.assertAlmostEqual(self.o.caught_hod.mean(), .591, places=3)
        self.assertAlmostEqual(self.o.caught_lod.mean(), .660, places=3)
        self.assertAlmostEqual(self.o.caught_either.mean(), .917, places=3)

    def test_either_is_or_of_sides(self):
        self.assertTrue((self.o.caught_either == (self.o.caught_hod | self.o.caught_lod)).all())


class NoLookAhead(unittest.TestCase):
    def test_levels_ignore_the_day_they_score(self):
        d = toy()
        for m in ('floor_pivots', 'atr_bands', 'prior_day'):
            up, dn, _ = levels(d, m)
            e = d.copy(); e.iloc[40, e.columns.get_loc('high')] += 50; e.iloc[40, e.columns.get_loc('low')] -= 50
            up2, dn2, _ = levels(e, m)
            for a, b in zip(up + dn, up2 + dn2):
                self.assertAlmostEqual(a.iloc[40], b.iloc[40], msg=m)

    def test_atr_known_before_open(self):
        d = toy(); a = atr(d)
        e = d.copy(); e.iloc[30, e.columns.get_loc('high')] += 99
        self.assertEqual(a.iloc[30], atr(e).iloc[30])


class Monotone(unittest.TestCase):
    def test_wider_window_catches_more(self):
        d = toy(400)
        r = [score(d, 'prior_day', t).either.mean() for t in (.05, .1, .2, .4)]
        self.assertEqual(r, sorted(r))

    def test_more_random_levels_catch_more(self):
        d = toy(400)
        r = [random_n(d, n, .1).either for n in (2, 8, 32)]
        self.assertEqual(r, sorted(r))


if __name__ == '__main__':
    unittest.main()
