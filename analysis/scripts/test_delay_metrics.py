"""Tests for delay_metrics, on schedules small enough to check by hand.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

The example: three replay jobs, all submitted at 0, plus one context job.

    job  nodes  runtime  EASY start  policy start
    A    10     1 h      0 h         2 h          held by the policy until 2 h
    B    1      2 h      1 h         3 h          pushed back by the queue
    C    5      4 h      2 h         2 h          unchanged

Areas are 10, 2 and 20 node-hours (32 in all). A and B finish 2 h later, so
ΔWRT = (10 x 2 + 2 x 2) / 32 = 0.75 h. A's 2 h are hold (10 x 2 / 32 = 0.625 h)
and the remaining 0.125 h is queue, all of it B's.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import delay_metrics as dm
import helpers

HOUR = 3600.0


def make_jobs(rows: list[tuple]) -> pd.DataFrame:
    """A job table like helpers.load_jobs, from (job_id, nodes, runtime_h, submission_h, start_h)."""
    jobs = pd.DataFrame(
        rows, columns=["job_id", "requested_number_of_resources", "runtime_h", "submission_h", "start_h"]
    )
    return pd.DataFrame(
        {
            "job_id": jobs.job_id,
            "requested_number_of_resources": jobs.requested_number_of_resources,
            "execution_time": jobs.runtime_h * HOUR,
            "submission_time": jobs.submission_h * HOUR,
            "starting_time": jobs.start_h * HOUR,
            "finish_time": (jobs.start_h + jobs.runtime_h) * HOUR,
            "is_context": jobs.job_id.str.startswith("ctx_"),
        }
    )


def make_example() -> tuple[pd.DataFrame, pd.DataFrame]:
    """EASY and policy schedules of the example in the module docstring."""
    context = ("ctx_1", 50, 1.0, 0.0, 0.0)
    easy = make_jobs([context, ("A", 10, 1.0, 0.0, 0.0), ("B", 1, 2.0, 0.0, 1.0), ("C", 5, 4.0, 0.0, 2.0)])
    policy = make_jobs([context, ("A", 10, 1.0, 0.0, 2.0), ("B", 1, 2.0, 0.0, 3.0), ("C", 5, 4.0, 0.0, 2.0)])
    return easy, policy


def make_held(rows: list[tuple]) -> pd.DataFrame:
    """Held jobs like select_held_jobs returns, from (job_id, decided_h, begin_h)."""
    held = pd.DataFrame(rows, columns=["job_id", "decided", "begin"]).set_index("job_id")
    return held * HOUR


class PairingTest(unittest.TestCase):
    def test_pairs_replay_jobs_with_their_areas(self):
        paired = dm.pair_jobs_with_easy(*make_example())

        self.assertEqual(paired.index.tolist(), ["A", "B", "C"])
        self.assertEqual((paired.area / HOUR).tolist(), [10.0, 2.0, 20.0])

    def test_refuses_jobs_with_different_nodes(self):
        easy, policy = make_example()
        policy.loc[policy.job_id == "B", "requested_number_of_resources"] = 2

        with self.assertRaises(ValueError):
            dm.pair_jobs_with_easy(easy, policy)


class DelayTest(unittest.TestCase):
    def setUp(self):
        self.paired = dm.pair_jobs_with_easy(*make_example())

    def test_weighted_delay_of_the_extra_response_is_delta_wrt(self):
        extra = dm.compute_extra_response_h(self.paired)

        self.assertAlmostEqual(dm.compute_weighted_delay_h(self.paired, extra), 0.75)

    def test_delta_wrt_matches_helpers_performance(self):
        easy, policy = make_example()
        easy_wrt = helpers.performance(easy)["weighted_response_seconds"]
        policy_wrt = helpers.performance(policy)["weighted_response_seconds"]
        extra = dm.compute_extra_response_h(self.paired)

        self.assertAlmostEqual(
            dm.compute_weighted_delay_h(self.paired, extra), (policy_wrt - easy_wrt) / HOUR
        )

    def test_area_share_above_counts_only_strictly_larger_delays(self):
        self.assertAlmostEqual(dm.compute_area_share_above(self.paired, 1.0), 12 / 32)
        self.assertAlmostEqual(dm.compute_area_share_above(self.paired, 2.0), 0.0)


class HoldTest(unittest.TestCase):
    def setUp(self):
        self.paired = dm.pair_jobs_with_easy(*make_example())

    def test_hold_and_queue_add_up_to_delta_wrt(self):
        hold_h = dm.compute_hold_h(self.paired, make_held([("A", 0.0, 2.0)]))
        split = dm.split_delay_into_hold_and_queue(self.paired, hold_h)

        self.assertAlmostEqual(split["delay_h"], 0.75)
        self.assertAlmostEqual(split["hold_h"], 0.625)
        self.assertAlmostEqual(split["queue_h"], 0.125)

    def test_wait_that_easy_also_imposes_is_not_hold(self):
        # B starts at 1 h under EASY. A hold from 0 h to 3 h counts only from 1 h.
        hold_h = dm.compute_hold_h(self.paired, make_held([("B", 0.0, 3.0)]))
        self.assertAlmostEqual(hold_h["B"], 2.0)

        # Released before its EASY start, B was not held beyond the baseline.
        hold_h = dm.compute_hold_h(self.paired, make_held([("B", 0.0, 0.5)]))
        self.assertAlmostEqual(hold_h["B"], 0.0)

    def test_queue_delay_before_the_decision_is_not_hold(self):
        # The queue kept C until 2.5 h, after its EASY start; the policy then held it to 3 h.
        hold_h = dm.compute_hold_h(self.paired, make_held([("C", 2.5, 3.0)]))
        self.assertAlmostEqual(hold_h["C"], 0.5)

    def test_jobs_not_held_get_zero(self):
        hold_h = dm.compute_hold_h(self.paired, make_held([("A", 0.0, 2.0)]))
        self.assertEqual(hold_h[["B", "C"]].tolist(), [0.0, 0.0])


class DecisionReaderTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def test_reads_cats_admissions(self):
        (self.folder / "admissions.tsv").write_text(
            "job_id\tsubmission_time\teligible_time\nA\t0\t7200\nB\t100\t100\n"
        )
        held = dm.select_held_jobs(dm.read_cats_admissions(self.folder))

        self.assertEqual(held.index.tolist(), ["A"])
        self.assertEqual(held.loc["A"].tolist(), [0.0, 7200.0])

    def test_reads_the_last_window_choice_at_the_date_before_it(self):
        (self.folder / "decisions.txt").write_text(
            "now 0\n"
            '{"job": "w0!A", "begin": 3600}\n'
            "now 1800\n"
            '{"job": "w0!A", "begin": 7200}\n'
            '{"job": "w0!B", "begin": 1800}\n'
        )
        decisions = dm.read_window_decisions(self.folder)

        self.assertEqual(decisions.loc["A"].tolist(), [1800.0, 7200.0])
        self.assertEqual(dm.select_held_jobs(decisions).index.tolist(), ["A"])

    # The loguru preamble is illustrative. The readers only look for the message.
    def write_log(self, *messages):
        preamble = "2026-12-06 10:00:00.000 (   0.001s) [main thread     ]    algo.cpp:1     INFO| "
        (self.folder / "batsched.log").write_text("".join(preamble + m + "\n" for m in messages))

    def test_reads_cats_admissions_from_the_log(self):
        self.write_log("cats_admission w0!A 0 7200", "an unrelated message", "cats_admission w0!B 100 100")
        held = dm.select_held_jobs(dm.read_cats_admissions_from_log(self.folder))

        self.assertEqual(held.index.tolist(), ["A"])
        self.assertEqual(held.loc["A"].tolist(), [0.0, 7200.0])

    def test_reads_the_last_window_choice_from_the_log(self):
        self.write_log(
            '{"event":"green_window_selected","job":"w0!A","date":0,"t0":0,"begin":3600}',
            '{"event":"green_window_selected","job":"w0!A","date":1800,"t0":0,"begin":7200}',
            '{"event":"green_window_selected","job":"w0!B","date":1800,"t0":1800,"begin":1800}',
        )
        decisions = dm.read_window_decisions_from_log(self.folder)

        self.assertEqual(decisions.loc["A"].tolist(), [1800.0, 7200.0])
        self.assertEqual(dm.select_held_jobs(decisions).index.tolist(), ["A"])

    def test_capacity_cap_holds_a_job_starting_in_a_block_until_it_ends(self):
        # Plan at 0 h: blocks [1, 2) h and [3, 5) h. Plan at 4 h: only [6, 7) h, so [3, 5) h is no longer in force.
        self.write_log(
            '{"event":"capacity_blocks","issued":0,"withheld_nodes":1,"blocks":[[3600,7200],[10800,18000]]}',
            '{"event":"capacity_blocks","issued":14400,"withheld_nodes":1,"blocks":[[21600,25200]]}',
        )
        easy = make_jobs([("A", 1, 1.0, 0.0, 1.5), ("B", 1, 1.0, 0.0, 1.5), ("C", 1, 1.0, 0.0, 4.5)])
        policy = make_jobs([("A", 1, 1.0, 0.0, 3.0), ("B", 1, 1.0, 0.0, 1.8), ("C", 1, 1.0, 0.0, 6.0)])
        paired = dm.pair_jobs_with_easy(easy, policy)
        holds = dm.select_capacity_holds(paired, dm.read_capacity_blocks_from_log(self.folder))

        # A waited past its block's end, which bounds the hold. B started inside the block.
        # C's block was replanned away.
        self.assertEqual(holds.index.tolist(), ["A", "B"])
        self.assertEqual((holds / HOUR).values.tolist(), [[1.5, 2.0], [1.5, 1.8]])

    def test_refuses_a_log_without_decisions(self):
        self.write_log("an unrelated message")

        with self.assertRaises(ValueError):
            dm.read_window_decisions_from_log(self.folder)


if __name__ == "__main__":
    unittest.main()
