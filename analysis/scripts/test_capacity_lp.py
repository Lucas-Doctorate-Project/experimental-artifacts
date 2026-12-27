"""Tests for capacity_lp, on three jobs and a machine of two nodes.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

Under EASY, A and B arrive at 0, start at once and run for 2 h on one node each.
C arrives at 1 h, waits for a node until 2 h and runs for 1 h. Hours 3 and 4 are
clean, with intensity 4, and every other hour has 10.
"""

import unittest

import numpy as np

import capacity_lp as cl
import delay_metrics as dm
from toy_schedules import HOUR, make_jobs, move_jobs

EASY = make_jobs([("A", 1, 2, 0, 0), ("B", 1, 2, 0, 0), ("C", 1, 1, 1, 2)])
INTENSITY = np.array([10, 10, 10, 4, 4, 10, 10, 10, 10], dtype=float)


def build(easy=EASY, max_lateness_h: float = 6, earliest: str = "submission_time", nodes: int = 2) -> cl.CapacityLP:
    return cl.build_capacity_lp(easy, nodes, max_lateness_h, earliest)


def compute_saving_pct(lp: cl.CapacityLP, busy: np.ndarray, intensity: np.ndarray = INTENSITY) -> float:
    easy = cl.compute_mean_intensity(lp.easy_busy, intensity)
    return 100 * (1 - cl.compute_mean_intensity(busy, intensity) / easy)


class ConstraintTest(unittest.TestCase):
    def test_reads_the_easy_schedule_by_hour(self):
        self.assertEqual((build().easy_busy[:4] / HOUR).tolist(), [2, 2, 1, 0])

    def test_a_job_uses_only_the_part_of_an_hour_it_may_run_in(self):
        # One hour of work from 0.25 to 1.25 h, with half an hour of lateness.
        lp = build(make_jobs([("A", 2, 1, 0.25, 0.25)]), max_lateness_h=0.5)

        self.assertEqual((lp.width / HOUR).tolist(), [2 * 0.75, 2 * 0.75])

    def test_the_first_hour_can_count_from_the_easy_start(self):
        c_hours = build(earliest="starting_time").slot_of_variable[-7:]

        self.assertEqual(c_hours.tolist(), [2, 3, 4, 5, 6, 7, 8])

    def test_context_jobs_take_capacity_and_do_not_move(self):
        easy = make_jobs([("ctx_X", 1, 3, 0, 0), ("A", 1, 1, 0, 0)])
        lp = build(easy)

        self.assertEqual((lp.free_capacity[:4] / HOUR).tolist(), [1, 1, 1, 2])
        self.assertEqual(lp.easy_busy.sum(), HOUR)


class SolutionTest(unittest.TestCase):
    def test_fills_the_clean_hours_up_to_the_nodes_of_the_machine(self):
        # Of the 5 node-hours, 4 fit in the clean hours.
        lp = build()
        busy = cl.solve_busy_profile(lp, INTENSITY)

        self.assertEqual((busy[3:5] / HOUR).round(6).tolist(), [2, 2])
        self.assertAlmostEqual(compute_saving_pct(lp, busy), 100 * (4 * 6) / 50)

    def test_without_contention_every_job_gets_its_own_nodes(self):
        lp = build()
        busy = cl.solve_busy_profile(lp, INTENSITY, share_machine=False)

        self.assertEqual((busy[3:5] / HOUR).sum().round(6), 5)

    def test_a_higher_price_buys_less_delay(self):
        # The k-th clean node-hour delays the work by k node-hours and saves 6, so a price p fills it if 6 > p x k.
        lp = build()
        for price, awrt_change_h, saving_pct in ((100, 0, 0), (4, 0.2, 12), (2.5, 0.6, 24), (1.6, 1.2, 36), (1e-3, 2, 48)):
            with self.subTest(price=price):
                busy = cl.solve_busy_profile(lp, INTENSITY, price)

                self.assertAlmostEqual(cl.compute_awrt_change_h(lp.easy_busy, busy), awrt_change_h)
                self.assertAlmostEqual(compute_saving_pct(lp, busy), saving_pct)

    def test_refuses_a_trace_shorter_than_the_deadlines(self):
        with self.assertRaisesRegex(ValueError, "hours of intensity"):
            cl.solve_busy_profile(build(), INTENSITY[:5])


class HourlyModelTest(unittest.TestCase):
    """One node and a 15-minute job, when the first quarter of every hour has intensity 10 and the rest has 1.

    Waiting 15 minutes saves 90%. The mean of every hour is the same, so the
    hourly model finds nothing to save. Its optimum does not bound real schedules.
    """

    def test_does_not_see_a_saving_inside_the_hour(self):
        by_instant = np.tile([10.0, 1.0, 1.0, 1.0], 9)
        lp = build(make_jobs([("A", 1, 0.25, 0, 0)]), nodes=1)
        by_hour = cl.average_by_slot(by_instant)
        busy = cl.solve_busy_profile(lp, by_hour)

        self.assertAlmostEqual(compute_saving_pct(lp, busy, by_hour), 0)
        self.assertAlmostEqual(1 - by_instant[1] / by_instant[0], 0.9)


class HourlyDelayTest(unittest.TestCase):
    def test_equals_the_change_in_awrt_when_jobs_move_by_whole_hours(self):
        policy = move_jobs(EASY, {"A": 3, "B": 3, "C": 1})
        lp = build()
        busy = cl.compute_busy_by_slot(policy, lp.slots)

        exact = dm.compute_awrt_change_h(dm.pair_jobs_with_easy(EASY, policy))
        self.assertAlmostEqual(cl.compute_awrt_change_h(lp.easy_busy, busy), exact)

    def test_counts_a_short_move_to_the_next_hour_as_one_hour(self):
        easy = make_jobs([("A", 1, 0.25, 0, 0.75)])
        easy_busy, busy = (cl.compute_busy_by_slot(jobs, 2) for jobs in (easy, move_jobs(easy, {"A": 1})))

        self.assertAlmostEqual(cl.compute_awrt_change_h(easy_busy, busy), 1)


if __name__ == "__main__":
    unittest.main()
