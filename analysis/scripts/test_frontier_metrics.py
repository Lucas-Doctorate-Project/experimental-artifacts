"""Tests for frontier_metrics, on curves and schedules small enough to check by hand.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

The policy of the examples has three runs, the points (ΔWRT, saving) of its
maximum delays: 6 h at (2 h, 1.0%), 12 h at (5 h, 1.6%) and 24 h at (11 h, 1.9%).
"""

import unittest

import numpy as np
import pandas as pd

import frontier_metrics as fm
import helpers
from capacity_results import build_capacity_lp  # on the path through frontier_metrics

HOUR = 3600.0


def make_policy_points() -> pd.DataFrame:
    return pd.DataFrame({"max_delay_h": [24, 6, 12], "delay_h": [11.0, 2.0, 5.0], "saving_pct": [1.9, 1.0, 1.6]})


def make_schedule(starts_h: list[float]) -> pd.DataFrame:
    """Context job X (1 node, 1 h, at 0) and replay jobs A, B (2 h, 1 node) and C (1 h, 1 node) on 2 nodes.

    A and B arrive at 0, C at 1 h; starts_h gives the starts of X, A, B and C.
    """
    jobs = pd.DataFrame(
        {
            "job_id": ["ctx_X", "A", "B", "C"],
            "submission_time": [0.0, 0.0, 0.0, HOUR],
            "starting_time": np.array(starts_h) * HOUR,
            "execution_time": [HOUR, 2 * HOUR, 2 * HOUR, HOUR],
            "requested_number_of_resources": [1, 1, 1, 1],
        }
    )
    return jobs.assign(
        finish_time=jobs.starting_time + jobs.execution_time, is_context=jobs.job_id.str.startswith("ctx_")
    )


def make_quarter_hour_signal(hourly_values: list[float]) -> dict:
    """A 15-minute signal that holds each hourly value for its four steps."""
    values = np.repeat(hourly_values, 4)
    return helpers.build_step_signal(np.arange(len(values)) * 900.0, values)


def make_ceiling_curve() -> pd.DataFrame:
    """T3 of capacity_results' worked example: EASY at intensity 10, five points from 0 to 2 h of delay.

    Reductions of 0, 12, 24, 36 and 48% at 0, 0.2, 0.6, 1.2 and 2.0 h, with
    prices per hour of 100, 4, 2.5, 1.6 and 0.001. At 1 h the reachable T3 is
    32% and the guaranteed one 32.8% (test_capacity_results.ToyBoundTest).
    """
    reduction = np.array([0.0, 0.12, 0.24, 0.36, 0.48])
    return pd.DataFrame(
        {
            "delay_price": [100.0, 4.0, 2.5, 1.6, 1e-3],
            "intensity_std": 1.0,
            "delay_h": [0.0, 0.2, 0.6, 1.2, 2.0],
            "at_easy": 10.0,
            "best": 10.0 * (1 - reduction),
        }
    )


class CurveTest(unittest.TestCase):
    def setUp(self):
        self.curve = fm.build_policy_curve(make_policy_points())

    def test_curve_starts_at_easy_and_follows_the_delay(self):
        self.assertEqual(self.curve.delay_h.tolist(), [0.0, 2.0, 5.0, 11.0])
        self.assertEqual(self.curve.saving_pct.tolist(), [0.0, 1.0, 1.6, 1.9])
        self.assertTrue(np.isnan(self.curve.max_delay_h[0]))

    def test_interpolates_inside_and_never_extrapolates(self):
        self.assertAlmostEqual(fm.interpolate_saving_at_delay(self.curve, 1.0), 0.5)
        self.assertAlmostEqual(fm.interpolate_saving_at_delay(self.curve, 3.5), 1.3)
        self.assertTrue(np.isnan(fm.interpolate_saving_at_delay(self.curve, 12.0)))
        self.assertTrue(np.isnan(fm.interpolate_saving_at_delay(self.curve, -1.0)))

    def test_compares_another_policy_at_the_same_delay(self):
        other = pd.DataFrame({"delay_h": [1.0, 20.0], "saving_pct": [0.8, 2.5]})
        compared = fm.compare_at_equal_delay(self.curve, other)

        self.assertAlmostEqual(compared.reference_saving_pct[0], 0.5)
        self.assertAlmostEqual(compared.gap_pp[0], 0.3)
        self.assertTrue(np.isnan(compared.gap_pp[1]))


class ExchangeRateTest(unittest.TestCase):
    def test_average_rate_needs_some_delay(self):
        self.assertAlmostEqual(fm.compute_average_exchange_rate(1.0, 2.0), 0.5)
        self.assertTrue(np.isnan(fm.compute_average_exchange_rate(0.5, 0.0)))
        self.assertTrue(np.isnan(fm.compute_average_exchange_rate(0.5, -0.1)))

    def test_marginal_rates_fall_on_a_concave_curve(self):
        curve = fm.build_policy_curve(make_policy_points())
        rates = fm.compute_marginal_exchange_rates(curve)

        self.assertTrue(np.isnan(rates[0]))
        np.testing.assert_allclose(rates[1:], [1.0 / 2, 0.6 / 3, 0.3 / 6])

    def test_marginal_rate_of_a_step_without_delay_is_nan(self):
        curve = pd.DataFrame({"delay_h": [0.0, 2.0, 2.0], "saving_pct": [0.0, 1.0, 1.2]})
        rates = fm.compute_marginal_exchange_rates(curve)

        self.assertTrue(np.isnan(rates[2]))


class CeilingBaseTest(unittest.TestCase):
    HOURLY = [10.0, 10.0, 10.0, 4.0, 4.0, 10.0]

    def test_easy_intensity_is_t3s_at_easy(self):
        easy = make_schedule([0.0, 0.0, 1.0, 3.0])
        hourly_signal = fm.average_signal_by_hour(make_quarter_hour_signal(self.HOURLY))
        lp = build_capacity_lp(easy, machine_nodes=2, max_lateness_h=2)
        at_easy = np.array(self.HOURLY)[: lp.slots] @ lp.easy_busy / lp.work.sum()

        # A: 2 h at 10, B: 1 h at 10 and 1 h at 10, C: 1 h at 4, over 5 node-hours.
        self.assertAlmostEqual(fm.compute_busy_weighted_intensity(easy, hourly_signal), 44 / 5)
        self.assertAlmostEqual(fm.compute_busy_weighted_intensity(easy, hourly_signal), at_easy)

    def test_reduction_of_moving_a_job_into_the_clean_hours(self):
        easy = make_schedule([0.0, 0.0, 1.0, 3.0])
        policy = make_schedule([0.0, 0.0, 3.0, 2.0])  # B moves to 3-5 h, C to 2-3 h
        hourly_signal = fm.average_signal_by_hour(make_quarter_hour_signal(self.HOURLY))

        # Policy: A 20, B 4 + 4, C 10, so 38 over 5 node-hours against 44 for EASY.
        self.assertAlmostEqual(fm.compute_reduction_on_ceiling_base(easy, policy, hourly_signal), 1 - 38 / 44)

    def test_measures_the_context_area_the_policy_moved(self):
        easy = make_schedule([0.0, 0.0, 1.0, 3.0])

        self.assertEqual(fm.compute_context_moved_area_share(easy, make_schedule([0.0, 0.0, 3.0, 2.0])), 0.0)
        self.assertEqual(fm.compute_context_moved_area_share(easy, make_schedule([3.0, 0.0, 1.0, 2.0])), 1.0)

    def test_reduction_leaves_context_jobs_out(self):
        easy = make_schedule([0.0, 0.0, 1.0, 3.0])
        moved_context = make_schedule([3.0, 0.0, 1.0, 3.0])  # only X moves, into the clean hours
        hourly_signal = fm.average_signal_by_hour(make_quarter_hour_signal(self.HOURLY))

        self.assertAlmostEqual(fm.compute_reduction_on_ceiling_base(easy, moved_context, hourly_signal), 0.0)


class CeilingFractionTest(unittest.TestCase):
    def test_fraction_lies_between_the_two_bounds(self):
        over_reachable, over_guaranteed = fm.compute_ceiling_fraction(0.16, 1.0, make_ceiling_curve())

        self.assertAlmostEqual(over_reachable, 0.16 / 0.32)
        self.assertAlmostEqual(over_guaranteed, 0.16 / 0.328)

    def test_fraction_below_the_smallest_delay_is_nan(self):
        over_reachable, _ = fm.compute_ceiling_fraction(0.01, -0.5, make_ceiling_curve())

        self.assertTrue(np.isnan(over_reachable))


if __name__ == "__main__":
    unittest.main()
