"""Tests for aggregate_saving, on schedules small enough to check by hand and against the per-job program."""

import unittest

import numpy as np
import pandas as pd

import aggregate_saving as agg
import capacity_lp as cl
from toy_schedules import make_jobs

INTENSITY = np.array([10, 10, 0, 10], dtype=float)
TWO_SHORT_JOBS = make_jobs([("A", 1, 1, 0, 0), ("B", 1, 1, 0, 1)])
ONE_LONG_JOB = make_jobs([("A", 1, 2, 0, 0)])


def save(easy: pd.DataFrame, nodes: int, awrt_change_h: float = np.inf) -> float:
    return agg.compute_aggregate_saving_pct(
        agg.build_work_limits(easy, nodes, 2, "starting_time"), INTENSITY, awrt_change_h
    )  # fmt: skip


class ExampleTest(unittest.TestCase):
    def test_capacity_leaves_room_for_one_job_in_the_clean_hour(self):
        self.assertAlmostEqual(save(TWO_SHORT_JOBS, nodes=1), 50)
        self.assertAlmostEqual(save(TWO_SHORT_JOBS, nodes=2), 100)

    def test_width_keeps_a_job_from_using_more_nodes_than_it_asked(self):
        """The long job on one node cannot do its two hours of work in the clean hour, even with a free node."""
        self.assertAlmostEqual(save(ONE_LONG_JOB, nodes=2), 50)

    def test_delay_limit_costs_saving(self):
        """Only B fits within 0.5 h of average delay. Moving A too would take 1.5 h."""
        self.assertAlmostEqual(save(TWO_SHORT_JOBS, nodes=2, awrt_change_h=0.5), 50)
        self.assertAlmostEqual(save(TWO_SHORT_JOBS, nodes=2, awrt_change_h=1.5), 100)

    def test_work_stays_between_the_release_and_the_deadline(self):
        """The long job may wait 1 h. Hour 3 is free, but it comes after the deadline."""
        limits = agg.build_work_limits(ONE_LONG_JOB, 1, 1, "starting_time")
        self.assertEqual(agg.solve_total_work(limits, np.array([10.0, 9, 8, 0])).round().tolist(), [0, 3600, 3600])


class PerJobTest(unittest.TestCase):
    def test_aggregate_is_never_below_the_program_of_the_jobs(self):
        rng = np.random.default_rng(3)
        for _ in range(60):
            easy, nodes = draw_schedule(rng), 4
            intensity, price = rng.uniform(1, 10, size=40), rng.uniform(0, 1)
            for earliest in ("starting_time", "submission_time"):
                lp = cl.build_capacity_lp(easy, nodes, 3.5, earliest)
                busy = cl.solve_busy_profile(lp, intensity, price)
                delay = cl.compute_awrt_change_h(lp.easy_busy, busy)
                at_easy = cl.compute_mean_intensity(lp.easy_busy, intensity)
                per_job = 100 * (1 - cl.compute_mean_intensity(busy, intensity) / at_easy)
                limits = agg.build_work_limits(easy, nodes, 3.5, earliest)
                self.assertGreaterEqual(agg.compute_aggregate_saving_pct(limits, intensity, delay), per_job - 1e-6)

    def test_refuses_an_aggregate_below_the_jobs(self):
        rows = pd.DataFrame({"aggregate_saving_pct": [1.0], "jobs_lp_saving_pct": [1.1]})
        with self.assertRaises(ValueError):
            agg.check_never_below(rows)


def draw_schedule(rng: np.random.Generator) -> pd.DataFrame:
    """Jobs in sequence, so that they always fit, each submitted some time before it starts."""
    jobs, start = [("ctx_0", 1, 1.0, 0, 0)], 0.0
    for number in range(rng.integers(2, 7)):
        runtime = rng.uniform(0.2, 3)
        jobs.append((f"J{number}", int(rng.integers(1, 4)), runtime, max(0.0, start - rng.uniform(0, 3)), start))
        start += runtime * rng.uniform(1, 1.5)
    return make_jobs(jobs)


if __name__ == "__main__":
    unittest.main()
