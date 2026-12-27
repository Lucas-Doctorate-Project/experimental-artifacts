"""Tests for evaluation_metrics, on a campaign of three runs small enough to check by hand.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

A and B are 1-node jobs of 1 h submitted at 0 on a 2-node machine of 110 W busy
and 10 W idle. Carbon is 400 g/kWh in the first hour and 100 after it. EASY runs
both jobs in the first hour. The policy moves A to the second.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation_metrics as em
import helpers
from toy_schedules import HOUR, make_jobs, move_jobs

MACHINE = {"busy_w": 110.0, "idle_w": 10.0, "nodes": 2}
HOURS = np.arange(em.HORIZON_SECONDS // 3600)
CARBON = helpers.build_step_signal(HOURS * HOUR, np.where(HOURS == 0, 400.0, 100.0))
CARBON_BY_INSTANT = helpers.build_step_signal(np.arange(4 * len(HOURS)) * HOUR / 4, np.repeat(CARBON["values"], 4))
EASY = make_jobs([("A", 1, 1, 0, 0), ("B", 1, 1, 0, 0)])
POLICY = move_jobs(EASY, {"A": 1})


def describe_runs(**changes) -> pd.DataFrame:
    """An EASY run and a policy run of the same case, as helpers.read_campaign_runs gives them."""
    runs = pd.DataFrame(
        {
            "name": ["easy", "cb"],
            "policy": ["EASY", "EASY-CB"],
            "workload": "mustang-slack",
            "zone": "DE",
            "window": "2019-02-04",
            "folder": [Path("out/easy"), Path("out/cb")],
            "platform": "mustang.xml",
            "environmental_trace": "DE.csv",
        }
    )
    return runs.assign(**changes)


class EasyPairingTest(unittest.TestCase):
    def test_each_policy_run_gets_the_easy_run_of_its_case(self):
        run = em.attach_easy_runs(describe_runs()).iloc[0]

        self.assertEqual((run["name"], run.easy_name, run.easy_folder), ("cb", "easy", Path("out/easy")))

    def test_refuses_a_policy_run_without_an_easy_run(self):
        with self.assertRaisesRegex(ValueError, "no EASY run"):
            em.attach_easy_runs(describe_runs(window=["2019-02-04", "2019-07-01"]))

    def test_refuses_a_case_with_two_traces(self):
        runs = pd.concat([em.attach_easy_runs(describe_runs())] * 2)

        with self.assertRaisesRegex(ValueError, "different inputs"):
            em.check_same_inputs(runs.assign(environmental_trace=["DE.csv", "FR.csv"]))


class SavingTest(unittest.TestCase):
    def test_moving_a_job_saves_its_power_above_idle(self):
        saving = em.measure_saving(EASY, POLICY, MACHINE, "carbon", CARBON)

        # 100 W for 1 h, at 400 g/kWh under EASY and 100 g/kWh under the policy.
        self.assertAlmostEqual(saving["saving_kg_or_l"], 0.1 * (400 - 100) / 1000)

    def test_the_percentage_is_over_the_whole_machine(self):
        saving = em.measure_saving(EASY, POLICY, MACHINE, "carbon", CARBON)
        idle_kg = 2 * 0.010 * (400 + 100 * (len(HOURS) - 1)) / 1000
        jobs_kg = 2 * 0.1 * 400 / 1000

        self.assertAlmostEqual(saving["saving_pct"], 100 * 0.03 / (idle_kg + jobs_kg))

    def test_the_jobs_save_over_their_own_footprint(self):
        # Under EASY both jobs run at 400 g/kWh. A moves to 100 g/kWh.
        saving = em.measure_saving(EASY, POLICY, MACHINE, "carbon", CARBON)

        self.assertAlmostEqual(saving["jobs_saving_pct"], 100 * 300 / 800)

    def test_the_parts_by_time_scale_add_up_to_the_percentage(self):
        saving = em.measure_saving(EASY, POLICY, MACHINE, "carbon", CARBON)
        parts = [saving[f"saving_{scale}_pct"] for scale in ("weeks", "days", "intraday")]

        self.assertAlmostEqual(sum(parts), saving["saving_pct"])

    def test_easy_against_itself_saves_nothing(self):
        self.assertEqual(em.measure_saving(EASY, EASY, MACHINE, "carbon", CARBON)["saving_pct"], 0)


class DelayTest(unittest.TestCase):
    """CATS moves A from 0 to 7 h, and its log says that it chose the first 6 h."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        log = Path(folder.name) / "batsched.log"
        log.write_text("cats_admission w0!A 0 21600\ncats_admission w0!B 0 0\n")
        run = pd.Series({"policy": "CATS", "folder": Path(folder.name)})
        self.delay = em.measure_delay(run, EASY, move_jobs(EASY, {"A": 7}))

    def test_reports_the_most_delayed_work(self):
        self.assertEqual([self.delay[f"delayed_above_{hours}h_pct"] for hours in (6, 12, 24)], [50, 0, 0])

    def test_splits_the_change_in_awrt_by_what_the_run_logged(self):
        self.assertAlmostEqual(self.delay["awrt_change_h"], 3.5)
        self.assertAlmostEqual(self.delay["chosen_delay_h"], 3)
        self.assertAlmostEqual(self.delay["remaining_awrt_change_h"], 0.5)

    def test_compares_the_mean_bounded_slowdown_with_that_of_easy(self):
        # Both jobs run for 1 h and have a slowdown of 1 under EASY. A now responds in 8 h.
        self.assertAlmostEqual(self.delay["bounded_slowdown_ratio"], (8 + 1) / 2)


class MeasureRunTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def measure(self, policy: pd.DataFrame) -> pd.DataFrame:
        policy.drop(columns="is_context").to_csv(self.folder / "out_jobs.csv", index=False)
        run = em.attach_easy_runs(describe_runs(folder=self.folder, workload_path="w.json")).iloc[0]
        return pd.DataFrame(em.measure_run(run, EASY, MACHINE, {"carbon": CARBON, "water": CARBON}))

    def test_gives_one_row_per_signal_with_the_same_delay(self):
        rows = self.measure(POLICY)

        self.assertEqual(rows.signal.tolist(), ["carbon", "water"])
        self.assertEqual(rows.awrt_change_h.tolist(), [0.5, 0.5])

    def test_keeps_what_the_campaign_says_of_the_run_without_its_paths(self):
        row = self.measure(POLICY).iloc[0]

        self.assertEqual((row["name"], row.policy, row.easy_name), ("cb", "EASY-CB", "easy"))
        self.assertFalse(set(em.PATH_COLUMNS) & set(row.index))

    def test_refuses_a_run_with_unfinished_jobs(self):
        with self.assertRaisesRegex(ValueError, "unfinished"):
            self.measure(POLICY.assign(final_state="REJECTED"))


class FrontierTest(unittest.TestCase):
    """A frontier with one point, where 0.5 h of delay saves half of the footprint of the jobs."""

    CURVE = pd.DataFrame(
        {"delay_price": [0.0], "intensity_std": [1.0], "awrt_change_h": [0.5], "at_easy": [400.0], "best": [200.0]}
    )

    def measure(self, curve: pd.DataFrame, largest_delay_h: float) -> float:
        return em.measure_frontier(EASY, POLICY, CARBON_BY_INSTANT, curve, largest_delay_h)["frontier_fraction_pct"]

    def test_divides_the_saving_of_the_jobs_by_the_frontier(self):
        # The policy saves 300 of the 800 g/kWh of the two jobs, or 37.5%, and the frontier 50%.
        self.assertAlmostEqual(self.measure(self.CURVE, largest_delay_h=1), 75)

    def test_is_unknown_when_a_job_was_delayed_more_than_the_frontier_admits(self):
        self.assertTrue(np.isnan(self.measure(self.CURVE, largest_delay_h=265)))

    def test_is_unknown_without_a_frontier_for_the_workload(self):
        self.assertTrue(np.isnan(self.measure(self.CURVE.iloc[:0], largest_delay_h=1)))


class FacilityTest(unittest.TestCase):
    """One case of the DE window of 4 February 2019, with both runs read from the same folder."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        inputs = dict(
            folder=Path(folder.name),
            workload_path="w.json",
            platform="../workloads/platforms/mustang.xml",
            environmental_trace="../intensities/traces/DE_2019-02-04.csv",
        )
        EASY.drop(columns="is_context").to_csv(Path(folder.name) / "out_jobs.csv", index=False)
        self.runs = em.attach_easy_runs(describe_runs(**inputs))

    def test_the_table_names_the_facility(self):
        self.assertEqual(em.measure_campaign(self.runs, "dry").facility.tolist(), ["dry", "dry"])

    def test_the_grid_is_the_default(self):
        self.assertEqual(em.measure_campaign(self.runs).facility.tolist(), ["grid", "grid"])


if __name__ == "__main__":
    unittest.main()
