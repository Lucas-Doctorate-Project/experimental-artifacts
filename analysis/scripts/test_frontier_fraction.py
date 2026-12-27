"""Tests for frontier_fraction, on the frontier of the three jobs of test_capacity_lp.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import unittest

import numpy as np
import pandas as pd

import capacity_lp as cl
import frontier_fraction as ff
from test_capacity_lp import EASY, INTENSITY
from test_saving_frontier import CURVE
from toy_schedules import make_jobs, move_jobs

BY_INSTANT = np.repeat(INTENSITY, cl.INSTANTS_PER_SLOT)


class FractionTest(unittest.TestCase):
    def test_divides_the_saving_by_the_frontier_at_the_same_delay(self):
        # C moves from hour 2 to hour 3: 1 of the 5 node-hours waits 1 h and saves 6 of the 50. The frontier also
        # saves 12% with 0.2 h of delay, so this schedule is on it.
        fraction = ff.measure_frontier_fraction(EASY, move_jobs(EASY, {"C": 3}), BY_INSTANT, CURVE)

        self.assertAlmostEqual(fraction["frontier_saving_pct"], 12)
        self.assertAlmostEqual(fraction["frontier_fraction_pct"], 100)

    def test_more_delay_than_needed_captures_a_smaller_part(self):
        # C waits 2 h for the same saving, and with 0.4 h of delay the frontier saves more.
        fraction = ff.measure_frontier_fraction(EASY, move_jobs(EASY, {"C": 4}), BY_INSTANT, CURVE)

        self.assertGreater(fraction["frontier_saving_pct"], 12)
        self.assertLess(fraction["frontier_fraction_pct"], 100)

    def test_is_unknown_where_the_frontier_has_nothing_to_save(self):
        fraction = ff.measure_frontier_fraction(EASY, EASY, BY_INSTANT, CURVE)

        self.assertTrue(np.isnan(fraction["frontier_fraction_pct"]))

    def test_refuses_the_frontier_of_another_easy_run(self):
        with self.assertRaisesRegex(ValueError, "another EASY schedule"):
            ff.measure_frontier_fraction(EASY, EASY, BY_INSTANT, CURVE.assign(at_easy=9.0))


class HourlyDelayTest(unittest.TestCase):
    def test_a_short_move_across_two_hours_never_passes_the_frontier(self):
        # The job leaves 00:45 for 01:00, a delay of 0.25 h that takes it from intensity 10 to 0.
        easy = make_jobs([("A", 1, 0.25, 0, 0.75)])
        by_instant = np.repeat([10.0, 0.0], cl.INSTANTS_PER_SLOT)
        # One price of 10 per hour: waiting 1 h saves everything, and less delay saves in proportion.
        curve = pd.DataFrame({"delay_price": [10], "intensity_std": [1], "awrt_change_h": [1], "at_easy": [10], "best": [0]})

        fraction = ff.measure_frontier_fraction(easy, move_jobs(easy, {"A": 1}), by_instant, curve)

        self.assertAlmostEqual(fraction["frontier_fraction_pct"], 100)


class CurveTest(unittest.TestCase):
    RUN = pd.Series({"easy_name": "easy_a", "facility": "grid", "workload": "mustang-slack"})
    FRONTIER = pd.DataFrame(
        {
            "easy_name": ["easy_a", "easy_a", "easy_b"],
            "facility": ["grid", "dry", "grid"],
            "signal": "carbon",
            "workload": "mustang-slack",
        }
    )

    def test_selects_the_rows_of_the_easy_run_and_facility(self):
        self.assertEqual(ff.select_curve(self.FRONTIER, self.RUN, "carbon").index.tolist(), [0])

    def test_is_empty_for_a_workload_the_frontier_does_not_cover(self):
        run = self.RUN.replace({"easy_a": "easy_t", "mustang-slack": "trinity"})

        self.assertTrue(ff.select_curve(self.FRONTIER, run, "carbon").empty)

    def test_refuses_a_covered_workload_without_its_curve(self):
        with self.assertRaisesRegex(ValueError, "no grid water curve"):
            ff.select_curve(self.FRONTIER, self.RUN, "water")


if __name__ == "__main__":
    unittest.main()
