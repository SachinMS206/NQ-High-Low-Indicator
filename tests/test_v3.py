import os, sys, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from v3_sim import breakout_day, pbo, stats, TICK  # noqa: E402
import pandas as pd  # noqa: E402


def bars(highs, lows, closes):
    t = np.arange(len(highs))
    return t, np.array(highs, float), np.array(lows, float), np.array(closes, float)


class Execution(unittest.TestCase):
    def test_long_breakout_hits_target(self):
        t, h, l, c = bars([100, 101, 103, 106], [99, 100, 101, 104], [100, 101, 102, 105])
        pts, risk, side = breakout_day(t, h, l, c, 101, 95, 99, 97, 105, 90, 0, 10)
        self.assertEqual(side, 1)
        entry = 101 + TICK + TICK
        self.assertAlmostEqual(pts, 105 - entry)
        self.assertAlmostEqual(risk, entry - 99)

    def test_stop_assumed_first_when_both_in_one_bar(self):
        t, h, l, c = bars([100, 102, 110], [99, 100, 90], [100, 101, 100])
        pts, _, side = breakout_day(t, h, l, c, 101, 80, 95, 85, 108, 70, 0, 10)
        self.assertEqual(side, 1)
        self.assertAlmostEqual(pts, (95 - TICK) - (101 + 2 * TICK))

    def test_both_sides_in_same_bar_is_skipped(self):
        t, h, l, c = bars([100, 110], [99, 90], [100, 100])
        self.assertIsNone(breakout_day(t, h, l, c, 105, 95, 100, 100, None, None, 0, 10))

    def test_no_trigger_no_trade(self):
        t, h, l, c = bars([100, 100.5], [99.5, 99.6], [100, 100])
        self.assertIsNone(breakout_day(t, h, l, c, 101, 99, 100, 100, None, None, 0, 10))

    def test_exit_at_close_pays_slippage(self):
        t, h, l, c = bars([100, 102, 102.5], [99.5, 100.5, 101.5], [100, 101.5, 102])
        pts, _, _ = breakout_day(t, h, l, c, 101, 90, 95, 99, None, None, 0, 10)
        self.assertAlmostEqual(pts, (102 - TICK) - (101 + 2 * TICK))


class Statistics(unittest.TestCase):
    def test_pbo_of_pure_noise_is_near_half(self):
        r = np.random.default_rng(0)
        M = r.normal(0, 1, (1600, 20))
        p, _, _ = pbo(M, S=8)
        self.assertTrue(0.25 < p < 0.75)

    def test_pbo_of_a_real_edge_is_low(self):
        r = np.random.default_rng(1)
        M = r.normal(0, 1, (1600, 20)); M[:, 3] += 0.3
        p, _, _ = pbo(M, S=8)
        self.assertLess(p, 0.1)

    def test_more_trials_lower_deflated_sharpe(self):
        x = pd.Series(np.random.default_rng(2).normal(0.05, 1, 2000))
        self.assertGreater(stats(x, 1)["dsr"], stats(x, 50, sr_var=0.001)["dsr"])


if __name__ == "__main__":
    unittest.main()
