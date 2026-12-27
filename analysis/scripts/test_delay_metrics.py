"""Tests for delay_metrics, on schedules small enough to check by hand.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

The example has three replay jobs, all submitted at 0, and one context job.

    job  nodes  run time  EASY start  policy start
    A    10     1 h       0 h         2 h
    B    1      2 h       1 h         3 h
    C    5      4 h       2 h         2 h

They have 10, 2 and 20 node-hours, 32 in all. A and B finish 2 h later, so the
change in AWRT is (10 x 2 + 2 x 2) / 32 = 0.75 h.
"""

import unittest

import numpy as np
import pandas as pd

import delay_metrics as dm
import helpers
from toy_schedules import HOUR, make_jobs, move_jobs

EASY = make_jobs([("A", 10, 1, 0, 0), ("B", 1, 2, 0, 1), ("C", 5, 4, 0, 2), ("ctx_1", 50, 1, 0, 0)])
POLICY = move_jobs(EASY, {"A": 2, "B": 3})


class PairingTest(unittest.TestCase):
    def test_pairs_replay_jobs_with_their_node_hours(self):
        paired = dm.pair_jobs_with_easy(EASY, POLICY)

        self.assertEqual(paired.node_hours.to_dict(), {"A": 10, "B": 2, "C": 20})

    def test_refuses_jobs_with_different_nodes(self):
        policy = POLICY.assign(requested_number_of_resources=[10, 2, 5, 50])

        with self.assertRaisesRegex(ValueError, "node counts"):
            dm.pair_jobs_with_easy(EASY, policy)

    def test_refuses_jobs_with_different_run_times(self):
        with self.assertRaisesRegex(ValueError, "run times"):
            dm.pair_jobs_with_easy(EASY, POLICY.assign(execution_time=POLICY.execution_time + 1))

    def test_refuses_a_missing_job(self):
        with self.assertRaisesRegex(ValueError, "different replay jobs"):
            dm.pair_jobs_with_easy(EASY, POLICY.iloc[1:])


class AwrtChangeTest(unittest.TestCase):
    def test_each_job_weighs_its_node_hours(self):
        self.assertAlmostEqual(dm.compute_awrt_change_h(dm.pair_jobs_with_easy(EASY, POLICY)), 0.75)

    def test_matches_the_awrt_of_each_schedule(self):
        easy, policy = (helpers.performance(jobs)["weighted_response_seconds"] for jobs in (EASY, POLICY))

        self.assertAlmostEqual(
            dm.compute_awrt_change_h(dm.pair_jobs_with_easy(EASY, POLICY)), (policy - easy) / HOUR
        )

    def test_a_context_job_does_not_count(self):
        paired = dm.pair_jobs_with_easy(EASY, move_jobs(EASY, {"ctx_1": 9}))

        self.assertEqual(dm.compute_awrt_change_h(paired), 0)


class DelayedShareTest(unittest.TestCase):
    def setUp(self):
        self.paired = dm.pair_jobs_with_easy(EASY, POLICY)

    def test_counts_the_node_hours_of_the_jobs_above_the_threshold(self):
        self.assertAlmostEqual(dm.compute_share_delayed_above(self.paired, 1), 12 / 32)

    def test_a_delay_equal_to_the_threshold_is_not_above_it(self):
        self.assertEqual(dm.compute_share_delayed_above(self.paired, 2), 0)


class LargestDelayTest(unittest.TestCase):
    def test_is_the_delay_of_the_most_delayed_job(self):
        paired = dm.pair_jobs_with_easy(EASY, move_jobs(EASY, {"A": 5, "B": 2}))

        self.assertAlmostEqual(dm.compute_largest_delay_h(paired), 5)


class MovedContextTest(unittest.TestCase):
    CONTEXT = make_jobs([("ctx_X", 3, 1, 0, 0), ("ctx_Y", 1, 1, 0, 0), ("A", 9, 1, 0, 0)])

    def compute(self, starts_h: dict[str, float]) -> float:
        return dm.compute_share_of_moved_context(self.CONTEXT, move_jobs(self.CONTEXT, starts_h))

    def test_weighs_the_moved_jobs_by_their_node_hours(self):
        self.assertEqual(self.compute({"ctx_X": 2}), 0.75)

    def test_ignores_replay_jobs(self):
        self.assertEqual(self.compute({"A": 2}), 0)

    def test_is_zero_without_context_jobs(self):
        self.assertEqual(dm.compute_share_of_moved_context(EASY.iloc[1:], EASY.iloc[1:]), 0)


def make_decisions(hours: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Decisions as delay_decisions reads them, from {job_id: (decided_h, begin_h)}."""
    return HOUR * pd.DataFrame.from_dict(hours, orient="index", columns=["decided", "begin"])


class ChosenDelayTest(unittest.TestCase):
    def setUp(self):
        self.paired = dm.pair_jobs_with_easy(EASY, POLICY)

    def compute(self, job: str, decided_h: float, begin_h: float) -> float:
        return dm.compute_chosen_delay_h(self.paired, make_decisions({job: (decided_h, begin_h)}))[job]

    def test_counts_from_the_decision_when_it_is_after_the_easy_start(self):
        self.assertAlmostEqual(self.compute("C", 2.5, 3), 0.5)

    def test_counts_from_the_easy_start_when_the_decision_is_before_it(self):
        self.assertAlmostEqual(self.compute("B", 0, 3), 2)

    def test_a_job_let_go_before_its_easy_start_has_no_chosen_delay(self):
        self.assertEqual(self.compute("B", 0, 0.5), 0)

    def test_a_job_without_a_decision_has_no_chosen_delay(self):
        chosen = dm.compute_chosen_delay_h(self.paired, make_decisions({"A": (0, 2)}))

        self.assertEqual(chosen[["B", "C"]].tolist(), [0, 0])


class AwrtSplitTest(unittest.TestCase):
    def setUp(self):
        self.paired = dm.pair_jobs_with_easy(EASY, POLICY)

    def test_the_two_parts_add_up_to_the_change_in_awrt(self):
        # A was delayed 2 h on purpose, 10 x 2 of the 32 node-hours. B's 2 h are what remains.
        split = dm.split_awrt_change(self.paired, make_decisions({"A": (0, 2)}))

        self.assertAlmostEqual(split["chosen_delay_h"], 20 / 32)
        self.assertAlmostEqual(split["remaining_awrt_change_h"], 4 / 32)

    def test_the_remaining_change_can_be_negative(self):
        # A was let go at 2 h, and C started 2 h earlier than under EASY: (20 - 40) / 32 remains after 20 / 32.
        paired = dm.pair_jobs_with_easy(EASY, move_jobs(EASY, {"A": 2, "C": 0}))
        split = dm.split_awrt_change(paired, make_decisions({"A": (0, 2)}))

        self.assertAlmostEqual(split["remaining_awrt_change_h"], -40 / 32)

    def test_both_parts_are_unknown_without_decisions(self):
        self.assertTrue(np.isnan(list(dm.split_awrt_change(self.paired, None).values())).all())


if __name__ == "__main__":
    unittest.main()
