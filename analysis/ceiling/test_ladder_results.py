"""Tests for the ceiling ladder.

Run from the ``experimental-artifacts`` repository root with::

    python -m unittest discover -s analysis/ceiling -v

They read the tracked intensity extracts and workloads. No network access or
simulation output is needed. The facility scenarios are tested with
helpers.load_signals in analysis/scripts/test_helpers.py.
"""

from __future__ import annotations

import dataclasses
import unittest

import numpy as np
import pandas as pd

import ladder_results as ladder
from ladder_results import helpers

CAMPAIGN = helpers.ROOT / "experiments" / "ccgrid27.toml"
MUSTANG_PLATFORM = "../workloads/platforms/mustang.xml"


def load_campaign_workload(name: str) -> ladder.Workload:
    return next(workload for workload in ladder.load_campaign_workloads(CAMPAIGN) if workload.name == name)


class InherentFootprintTest(unittest.TestCase):
    """T0: the grid means are the window descriptors of windows.csv."""

    def test_grid_means_match_the_window_descriptors(self) -> None:
        workload = load_campaign_workload("mustang-slack")
        for row in ladder.load_windows().itertuples(index=False):
            with self.subTest(trace=row.file):
                inherent = ladder.compute_inherent_footprint(ladder.load_trace(row), [workload])
                by_signal = {inherent_row["signal"]: inherent_row for inherent_row in inherent}
                self.assertAlmostEqual(by_signal["carbon"]["mean_intensity"], row.mean_carbon, delta=1e-4)
                self.assertAlmostEqual(by_signal["water"]["mean_intensity"], row.mean_water, delta=1e-4)


class SignalCeilingTest(unittest.TestCase):
    """T1: a toy signal and the invariants of a real window."""

    def test_toy_signal(self) -> None:
        intensity_by_instant = np.array([10, 10, 2, 10, 10, 2, 10, 10], dtype=float)
        first_arrival = np.array([0])
        # A 2-instant job may wait 3 instants: starting at instant 1 or 2 averages 10 and 2.
        mean_at_arrival, best_mean = ladder.find_best_deferrable_placement(
            intensity_by_instant, first_arrival, job_length=2, slack=3
        )
        self.assertEqual((mean_at_arrival[0], best_mean[0]), (10.0, 6.0))
        # Interrupted, the same job runs in instants 2 and 5 and skips the 10s between them.
        _, best_mean = ladder.find_best_interruptible_placement(
            intensity_by_instant, first_arrival, job_length=2, slack=4
        )
        self.assertEqual(best_mean[0], 2.0)

    def test_real_window_invariants(self) -> None:
        row = next(ladder.load_windows().itertuples(index=False))
        dry = pd.DataFrame(ladder.compute_signal_ceiling(ladder.load_trace(row, facility="dry"), "water"))
        continuous = pd.DataFrame(
            ladder.compute_signal_ceiling(ladder.load_trace(row, facility="continuous"), "water")
        )
        keys = ["length_h", "slack_h"]
        modes = dry.pivot_table(index=keys, columns="mode", values="reduction")

        self.assertTrue((modes["deferrable"] >= 0).all())
        # Interruption can always pick the best contiguous block, so it never does worse.
        self.assertTrue((modes["interruptible"] >= modes["deferrable"] - 1e-12).all())
        # More slack only adds options.
        for _, by_slack in dry.groupby(["length_h", "mode"]):
            self.assertTrue(np.all(np.diff(by_slack.sort_values("slack_h").reduction) >= -1e-12))
        # A constant WUE shifts every placement equally: same absolute ceiling, lower percentage.
        np.testing.assert_allclose(
            continuous.at_arrival - continuous.best, dry.at_arrival - dry.best, atol=1e-9
        )
        self.assertTrue((continuous.reduction <= dry.reduction + 1e-12).all())


class WorkloadCeilingTest(unittest.TestCase):
    """T2: consistent with T1, close to the exact integrals, and its invariants on a real window."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.window = next(ladder.load_windows().itertuples(index=False))
        cls.trace = ladder.load_trace(cls.window)
        cls.workload = load_campaign_workload("mustang-stress")

    def test_uniform_arrivals_of_one_length_are_the_signal_ceiling(self) -> None:
        six_hour_jobs = dataclasses.replace(
            self.workload, execution_time_s=np.full(len(self.workload.job_ids), 6 * 3600.0)
        )
        workload_rows = pd.DataFrame(ladder.compute_workload_ceiling(self.trace, "carbon", [six_hour_jobs]))
        signal_rows = pd.DataFrame(ladder.compute_signal_ceiling(self.trace, "carbon"))
        uniform = workload_rows[workload_rows.arrivals == "uniform"].set_index(["slack_h", "mode"])
        six_hours = signal_rows[signal_rows.length_h == 6].set_index(["slack_h", "mode"]).loc[uniform.index]
        np.testing.assert_allclose(uniform[["at_arrival", "best"]], six_hours[["at_arrival", "best"]])

    def test_real_deferrable_is_close_to_the_exact_integrals(self) -> None:
        # relaxed_opportunity moves each job alone to its cleanest start, with exact integrals of the
        # stepwise trace, up to a delay after the start it is given. Started at submission, that is T2.
        at_submission = pd.DataFrame(dict(
            submission_time=self.workload.submission_time_s,
            starting_time=self.workload.submission_time_s,
            execution_time=self.workload.execution_time_s,
            requested_number_of_resources=self.workload.nodes,
            is_context=False,
        ))
        signal = helpers.load_signals(f"../intensities/{self.window.file}")["carbon"]
        machine = helpers.platform(MUSTANG_PLATFORM)
        exact = helpers.relaxed_opportunity(
            at_submission, signal, machine, signal["times"][-1], "carbon",
            delay_hours=ladder.SLACK_HOURS, allow_advance=False,
        ).set_index("delay_hours")
        rows = pd.DataFrame(ladder.compute_workload_ceiling(self.trace, "carbon", [self.workload]))
        for slack_h in ladder.SLACK_HOURS:
            with self.subTest(slack_h=slack_h):
                expected = 1 - exact.relaxed_active_increment[slack_h] / exact.easy_active_increment[slack_h]
                rounded = rows.query("slack_h == @slack_h and mode == 'deferrable' and arrivals == 'real'")
                self.assertAlmostEqual(rounded.reduction.item(), expected, delta=0.002)

    def test_real_window_invariants(self) -> None:
        rows = pd.DataFrame(ladder.compute_workload_ceiling(self.trace, "water", [self.workload]))
        modes = rows.pivot_table(index=["slack_h", "arrivals"], columns="mode", values="reduction")

        self.assertTrue((modes["deferrable"] >= 0).all())
        self.assertTrue((modes["interruptible"] >= modes["deferrable"] - 1e-12).all())
        for _, by_slack in rows.groupby(["mode", "arrivals"]):
            self.assertTrue(np.all(np.diff(by_slack.sort_values("slack_h").reduction) >= -1e-12))


if __name__ == "__main__":
    unittest.main()
