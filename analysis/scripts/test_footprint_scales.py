"""Tests for footprint_scales, on a 3-day hourly signal and two jobs.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import unittest

import numpy as np

import footprint_scales as fs
import helpers
from toy_schedules import HOUR, make_jobs, move_jobs

MACHINE = {"nodes": 20, "idle_w": 100.0, "busy_w": 300.0}
HOURS = np.arange(72)
# Dirtiest at midnight, cleanest at noon, rising slowly over the days.
CARBON = helpers.build_step_signal(HOURS * HOUR, 300 + 100 * np.cos(2 * np.pi * HOURS / 24) + 20 * HOURS / 24)
EASY = make_jobs([("A", 10, 2, 0, 0), ("B", 4, 3, 0, 30)])


def make_flat_signal(step_seconds: float) -> dict:
    return helpers.build_step_signal(np.arange(72) * step_seconds, np.full(72, 7.0))


class MovingAverageTest(unittest.TestCase):
    def test_window_is_cut_at_the_trace_edges(self):
        average = fs.compute_centered_moving_average(np.array([1.0, 5.0, 2.0, 8.0, 3.0]), 2)

        np.testing.assert_allclose(average, [3.0, 8 / 3, 5.0, 13 / 3, 5.5])


class SplitTest(unittest.TestCase):
    def test_parts_add_up_to_the_signal(self):
        parts = fs.split_signal_by_time_scale(CARBON, long_average_days=2)

        np.testing.assert_allclose(sum(part["values"] for part in parts.values()), CARBON["values"])

    def test_constant_signal_has_only_the_long_part(self):
        parts = fs.split_signal_by_time_scale(make_flat_signal(HOUR))

        np.testing.assert_allclose(parts["weeks"]["values"], 7.0)
        np.testing.assert_allclose(parts["days"]["values"], 0.0, atol=1e-12)
        np.testing.assert_allclose(parts["intraday"]["values"], 0.0, atol=1e-12)

    def test_refuses_a_step_that_does_not_divide_a_day(self):
        with self.assertRaisesRegex(ValueError, "does not divide a day"):
            fs.split_signal_by_time_scale(make_flat_signal(7 * HOUR))


class SavingTest(unittest.TestCase):
    def test_savings_add_up_to_the_total_saving(self):
        # A moves from midnight, the dirtiest hour, to 10 h, near the cleanest. B stays.
        policy = move_jobs(EASY, {"A": 10})
        easy_total, policy_total = (
            helpers.physical_totals(jobs, MACHINE, {"carbon": CARBON}, 72 * HOUR)["carbon_g"]
            for jobs in (EASY, policy)
        )

        saving = fs.compute_saving_by_scale(
            EASY, policy, MACHINE, fs.split_signal_by_time_scale(CARBON), easy_total
        )

        self.assertGreater(saving["intraday"], 0)
        self.assertAlmostEqual(sum(saving.values()), 100 * (1 - policy_total / easy_total))


if __name__ == "__main__":
    unittest.main()
