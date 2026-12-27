"""Tests for campaign_inputs, on the tracked windows, workloads and campaign.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import unittest
from pathlib import Path

import numpy as np

import campaign_inputs as ci
import helpers

CAMPAIGN = helpers.ROOT / "experiments/ccgrid27.toml"


class IntensityTest(unittest.TestCase):
    def test_the_mean_of_the_arrival_days_is_the_one_windows_csv_gives(self):
        window = ci.load_windows().iloc[0]
        intensities = ci.load_intensities(window.environmental_trace, "grid")

        self.assertAlmostEqual(intensities["carbon"][: ci.ARRIVAL_INSTANTS].mean(), window.mean_carbon, delta=1e-4)
        self.assertAlmostEqual(intensities["water"][: ci.ARRIVAL_INSTANTS].mean(), window.mean_water, delta=1e-4)


class WorkloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workloads = ci.load_campaign_workloads(CAMPAIGN)

    def test_loads_the_replay_jobs_of_each_workload(self):
        self.assertEqual(sorted(self.workloads), sorted(ci.WORKLOAD_NAMES))
        for jobs in self.workloads.values():
            self.assertFalse(jobs.job_id.str.startswith("ctx_").any())
            self.assertLess(jobs.submission_s.max(), ci.ARRIVAL_INSTANTS * ci.INSTANT_SECONDS)

    def test_every_job_has_nodes_and_a_runtime(self):
        for jobs in self.workloads.values():
            self.assertTrue(np.all(jobs[["nodes", "runtime_s"]] > 0))


class EasyRunsTest(unittest.TestCase):
    def test_finds_one_run_per_workload_and_window(self):
        easy = ci.locate_easy_runs(CAMPAIGN, Path("outputs"))

        self.assertEqual(len(easy), 36 * len(ci.WORKLOAD_NAMES))
        self.assertIn(Path("outputs/easy_mustang-stress_PL_2020-07-20"), set(easy.folder))

    def test_refuses_a_workload_without_an_easy_run(self):
        with self.assertRaisesRegex(ValueError, "one EASY run of each"):
            ci.locate_easy_runs(CAMPAIGN, Path("outputs"), ["mustang-slack", "not-a-workload"])


class FlopsTest(unittest.TestCase):
    def test_refuses_a_profile_that_communicates(self):
        with self.assertRaisesRegex(ValueError, "runtime"):
            ci.read_flops({"type": "parallel_homogeneous", "cpu": 1e9, "com": 5})


if __name__ == "__main__":
    unittest.main()
