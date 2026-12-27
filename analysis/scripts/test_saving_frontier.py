"""Tests for saving_frontier, on the three jobs of test_capacity_lp.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

Their frontier has a point at 0, 0.2, 0.6, 1.2 and 2 h of delay, where the
saving is 0, 12, 24, 36 and 48%.
"""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

import capacity_lp as cl
import saving_frontier as sf
from test_capacity_lp import INTENSITY, build

PRICES_PER_HOUR = np.array([100, 4, 2.5, 1.6, 1e-3])


def make_curve() -> pd.DataFrame:
    prices = PRICES_PER_HOUR / INTENSITY.std()
    with mock.patch.object(sf, "DELAY_PRICES", prices):
        profiles = sf.reuse_or_solve(build(), sf.standardize(INTENSITY), [])
        return pd.DataFrame(sf.describe_points(build(), profiles, INTENSITY))


CURVE = make_curve()


class FrontierPointsTest(unittest.TestCase):
    def test_a_price_in_standard_deviations_gives_the_points_of_the_example(self):
        np.testing.assert_allclose(CURVE.awrt_change_h, [0, 0.2, 0.6, 1.2, 2], atol=1e-9)
        np.testing.assert_allclose(CURVE.jobs_saving_pct, [0, 12, 24, 36, 48], atol=1e-6)


class ReuseTest(unittest.TestCase):
    def test_a_facility_that_scales_and_shifts_the_signal_is_not_solved_again(self):
        solved = []
        with mock.patch.object(cl, "solve_busy_profile", return_value="profile") as solver:
            for intensity in (INTENSITY, 1.5 * INTENSITY + 2, INTENSITY[::-1]):
                sf.reuse_or_solve(None, sf.standardize(intensity), solved)

        self.assertEqual(len(solved), 2)
        self.assertEqual(solver.call_count, 2 * len(sf.DELAY_PRICES))


class BoundTest(unittest.TestCase):
    def test_at_a_point_it_is_the_saving_of_the_point(self):
        self.assertAlmostEqual(sf.bound_saving(CURVE, 0.6), 24)

    def test_between_two_points_it_is_slightly_above_the_line(self):
        # The line gives 32%. The point at 1.2 h and price 1.6 sets a floor of 6.4 + 1.6 x 0.2 = 6.72 out of 10.
        self.assertAlmostEqual(sf.bound_saving(CURVE, 1), 32.8)

    def test_more_delay_than_the_last_point_buys_almost_nothing(self):
        self.assertAlmostEqual(sf.bound_saving(CURVE, 3), 48.01)


if __name__ == "__main__":
    unittest.main()
