"""Tests for available_saving, on the first tracked window.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import unittest

import numpy as np
import pandas as pd

import available_saving as av
import campaign_inputs as ci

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


class TraceCoverageTest(unittest.TestCase):
    def test_refuses_a_trace_that_ends_before_the_last_job(self):
        with self.assertRaisesRegex(ValueError, "the jobs need"):
            av.measure_isolated_job(CARBON[: ci.ARRIVAL_INSTANTS])


if __name__ == "__main__":
    unittest.main()
