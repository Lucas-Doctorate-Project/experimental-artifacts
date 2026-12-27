"""Tests for available_saving, on the first tracked window.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import unittest

import numpy as np
import pandas as pd

import available_saving as av
import campaign_inputs as ci
import helpers

WINDOW = ci.load_windows().iloc[0]
CARBON = ci.load_intensities(WINDOW.environmental_trace, "grid")["carbon"]


class IsolatedJobTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = pd.DataFrame(av.measure_isolated_job(CARBON))
        cls.saving = rows.set_index(["length_h", "slack_h", "mode"]).jobs_saving_pct.unstack("mode")

    def test_a_pause_never_saves_less(self):
        self.assertTrue((self.saving.interruptible >= self.saving.deferrable - 1e-9).all())

    def test_more_slack_never_saves_less(self):
        by_slack = self.saving.unstack("slack_h").stack("mode", future_stack=True)

        self.assertTrue((by_slack.diff(axis=1).iloc[:, 1:] >= -1e-9).all(axis=None))

    def test_a_flat_signal_offers_nothing(self):
        rows = av.measure_isolated_job(np.full(len(CARBON), 300.0))

        self.assertAlmostEqual(max(row["jobs_saving_pct"] for row in rows), 0)


class WorkloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = ci.load_campaign_workloads(helpers.ROOT / "experiments/ccgrid27.toml")["mustang-stress"]
        cls.saving = cls.measure(cls.jobs)

    @staticmethod
    def measure(jobs: pd.DataFrame) -> pd.Series:
        """Saving by slack, mode and arrival kind."""
        rows = pd.DataFrame(av.measure_workloads(CARBON, {"toy": jobs}))
        return rows.set_index(["slack_h", "mode", "arrivals"]).jobs_saving_pct

    def test_uniform_arrivals_of_equal_jobs_are_an_isolated_job(self):
        saving = self.measure(self.jobs.assign(runtime_s=6 * 3600.0))
        isolated = pd.DataFrame(av.measure_isolated_job(CARBON)).query("length_h == 6")

        for row in isolated.itertuples():
            self.assertAlmostEqual(saving[row.slack_h, row.mode, "uniform"], row.jobs_saving_pct)

    def test_a_pause_never_saves_less(self):
        by_mode = self.saving.unstack("mode")

        self.assertTrue((by_mode.interruptible >= by_mode.deferrable - 1e-9).all())

    def test_rounding_to_instants_stays_close_to_the_exact_integrals(self):
        # relaxed_opportunity moves each job on its own, with exact times, from the start it is given.
        submission = self.jobs.submission_s
        at_submission = pd.DataFrame(
            {
                "submission_time": submission,
                "starting_time": submission,
                "execution_time": self.jobs.runtime_s,
                "requested_number_of_resources": self.jobs.nodes,
                "is_context": False,
            }
        )
        signal = helpers.load_signals(WINDOW.environmental_trace)["carbon"]
        machine = helpers.platform("../workloads/platforms/mustang.xml")
        exact = helpers.relaxed_opportunity(
            at_submission, signal, machine, signal["times"][-1], "carbon", av.SLACK_HOURS, allow_advance=False
        )

        for row in exact.itertuples():
            expected = 100 * (1 - row.relaxed_active_increment / row.easy_active_increment)
            self.assertAlmostEqual(self.saving[row.delay_hours, "deferrable", "real"], expected, delta=0.2)


class TraceCoverageTest(unittest.TestCase):
    def test_refuses_a_trace_that_ends_before_the_last_job(self):
        with self.assertRaisesRegex(ValueError, "the jobs need"):
            av.measure_isolated_job(CARBON[: ci.ARRIVAL_INSTANTS])


if __name__ == "__main__":
    unittest.main()
