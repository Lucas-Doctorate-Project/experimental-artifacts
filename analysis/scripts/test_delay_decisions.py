"""Tests for the readers of delay_decisions, on logs of a few lines.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import tempfile
import unittest
from pathlib import Path

import delay_decisions as decisions
import delay_metrics as dm
from toy_schedules import HOUR, make_jobs, move_jobs

# What loguru writes before each message. The readers only look for the message.
PREAMBLE = "2026-12-06 10:00:00.000 (   0.001s) [main thread     ]    algo.cpp:1     INFO| "


class ReaderTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write_log(self, *messages: str):
        (self.folder / "batsched.log").write_text("".join(f"{PREAMBLE}{message}\n" for message in messages))


class CatsTest(ReaderTest):
    def test_reads_the_log(self):
        self.write_log("cats_admission w0!A 0 7200", "an unrelated message", "cats_admission w0!B 100 100")

        self.assertEqual(decisions.read_admissions(self.folder).values.tolist(), [[0, 7200], [100, 100]])

    def test_prefers_the_file_of_the_ccgrid27_archive(self):
        self.write_log("cats_admission w0!A 0 1")
        (self.folder / "admissions.tsv").write_text("job_id\tsubmission_time\teligible_time\nA\t0\t7200\n")

        self.assertEqual(decisions.read_admissions(self.folder).loc["A"].tolist(), [0, 7200])


class EasyCrTest(ReaderTest):
    def test_keeps_the_last_choice_of_the_log(self):
        self.write_log(
            '{"event":"green_window_selected","job":"w0!A","date":0,"t0":0,"begin":3600}',
            '{"event":"green_window_selected","job":"w0!A","date":1800,"t0":0,"begin":7200}',
        )

        self.assertEqual(decisions.read_window_choices(self.folder).loc["A"].tolist(), [1800, 7200])

    def test_dates_a_choice_of_the_ccgrid27_archive_by_the_line_before_it(self):
        lines = ["now 0", '{"job": "w0!A", "begin": 3600}', "now 1800", '{"job": "w0!A", "begin": 7200}']
        (self.folder / "decisions.txt").write_text("\n".join(lines))

        self.assertEqual(decisions.read_window_choices(self.folder).loc["A"].tolist(), [1800, 7200])


class EasyCcTest(ReaderTest):
    """EASY starts A at 1.5 h, inside the block from 1 to 2 h of the plan issued at 0."""

    EASY = make_jobs([("A", 1, 1, 0, 1.5)])

    def infer(self, policy_start_h: float) -> list[list[float]]:
        """The decision inferred for A, as [[decided_h, begin_h]], or [] if none."""
        paired = dm.pair_jobs_with_easy(self.EASY, move_jobs(self.EASY, {"A": policy_start_h}))
        blocks = decisions.read_withheld_blocks(self.folder)
        return (decisions.infer_capacity_decisions(paired, blocks) / HOUR).values.tolist()

    def test_a_job_waits_for_the_block_at_most_until_it_ends(self):
        self.write_log('{"event":"capacity_blocks","issued":0,"withheld_nodes":1,"blocks":[[3600,7200]]}')

        self.assertEqual(self.infer(policy_start_h=5), [[1.5, 2]])

    def test_a_job_that_started_inside_the_block_waited_until_its_start(self):
        self.write_log('{"event":"capacity_blocks","issued":0,"withheld_nodes":1,"blocks":[[3600,7200]]}')

        self.assertEqual(self.infer(policy_start_h=1.75), [[1.5, 1.75]])

    def test_a_later_plan_replaces_the_blocks_of_the_one_before(self):
        self.write_log(
            '{"event":"capacity_blocks","issued":0,"withheld_nodes":1,"blocks":[[3600,7200]]}',
            '{"event":"capacity_blocks","issued":1800,"withheld_nodes":1,"blocks":[[36000,39600]]}',
        )

        self.assertEqual(self.infer(policy_start_h=5), [])

    def test_a_later_plan_that_withholds_nothing_also_replaces_them(self):
        self.write_log(
            '{"event":"capacity_plan","issued":0,"withheld_nodes":1,"blocks":[[3600,7200]],"targets":[1]}',
            '{"event":"capacity_plan","issued":1800,"withheld_nodes":1,"blocks":[],"targets":[]}',
        )

        self.assertEqual(self.infer(policy_start_h=5), [])

    def test_an_adaptive_block_without_nodes_withholds_nothing(self):
        self.write_log('{"event":"capacity_plan","issued":0,"withheld_nodes":1,"blocks":[[3600,7200]],"targets":[0]}')

        self.assertEqual(self.infer(policy_start_h=5), [])


class DispatchTest(ReaderTest):
    def test_easy_cb_logs_no_decision(self):
        self.assertIsNone(decisions.read_decisions("EASY-CB", self.folder, None))

    def test_refuses_a_policy_it_does_not_know(self):
        with self.assertRaisesRegex(ValueError, "EASY-XX"):
            decisions.read_decisions("EASY-XX", self.folder, None)


class LogTest(ReaderTest):
    def test_refuses_a_log_without_decisions(self):
        self.write_log("an unrelated message")

        with self.assertRaisesRegex(ValueError, "cats_admission"):
            decisions.read_admissions(self.folder)

    def test_ignores_the_colors_of_loguru(self):
        self.write_log("\x1b[32mcats_admission w0!A 0 7200\x1b[0m")

        self.assertEqual(decisions.read_admissions(self.folder).loc["A"].tolist(), [0, 7200])


if __name__ == "__main__":
    unittest.main()
