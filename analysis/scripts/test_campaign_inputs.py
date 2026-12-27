"""Tests for campaign_inputs, on the tracked windows and workloads.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import unittest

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


class FlopsTest(unittest.TestCase):
    def test_refuses_a_profile_that_communicates(self):
        with self.assertRaisesRegex(ValueError, "runtime"):
            ci.read_flops({"type": "parallel_homogeneous", "cpu": 1e9, "com": 5})


if __name__ == "__main__":
    unittest.main()
