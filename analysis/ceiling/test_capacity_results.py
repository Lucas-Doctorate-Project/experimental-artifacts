"""Tests for T3, the capacity step of the ceiling ladder.

Run from the ``experimental-artifacts`` repository root with::

    python -m unittest discover -s analysis/ceiling -v

Besides the tracked extracts and workloads, the real-window tests read the
EASY runs of analysis/outputs/original/ and the pricing runs of
analysis/outputs/green-window-scheduling/, and the campaign test the ccgrid27
EASY runs of analysis/outputs/ccgrid27/, skipped where they are absent.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import capacity_results as capacity
import ladder_results as ladder
from ladder_results import helpers

PRICING_GROUP = "green-window-scheduling"
CAMPAIGN = helpers.ROOT / "experiments" / "ccgrid27.toml"
CAMPAIGN_OUTPUTS = helpers.ROOT / "analysis" / "outputs" / "ccgrid27"
MUSTANG_PLATFORM = "../workloads/platforms/mustang.xml"


def make_toy_schedule() -> pd.DataFrame:
    """EASY on 2 nodes: A and B (2 h, 1 node) arrive at 0 and start at once, C (1 h) arrives at 1 and waits to 2."""
    return pd.DataFrame(dict(
        job_id=["A", "B", "C"],
        submission_time=[0.0, 0.0, 3600.0],
        starting_time=[0.0, 0.0, 7200.0],
        execution_time=[7200.0, 7200.0, 3600.0],
        finish_time=[7200.0, 7200.0, 10800.0],
        requested_number_of_resources=[1, 1, 1],
    ))


def compute_weighted_response_time_h(schedule: pd.DataFrame) -> float:
    """Area-weighted response time, as in greenfilling_weighted_response_time_analysis.py."""
    response = schedule.finish_time - schedule.submission_time
    return float(np.average(response, weights=schedule.requested_number_of_resources * schedule.execution_time)) / 3600


class ToyFrontierTest(unittest.TestCase):
    """The worked example: hours 3 and 4 are clean, every other hour costs 10."""

    INTENSITY = np.array([10, 10, 10, 4, 4, 10, 10, 10, 10], dtype=float)

    def setUp(self) -> None:
        self.lp = capacity.build_capacity_lp(make_toy_schedule(), machine_nodes=2, max_lateness_h=6)

    def test_easy_is_the_reference(self) -> None:
        self.assertEqual(self.lp.slots, len(self.INTENSITY))
        np.testing.assert_allclose(self.lp.easy_busy[:3], [7200, 7200, 3600])
        self.assertAlmostEqual(capacity.compute_delay_h(self.lp, self.lp.easy_busy), 0.0)

    def test_each_price_gives_its_frontier_point(self) -> None:
        # Filling the k-th clean node-hour shifts the busy profile by k node-hours of delay and saves 6,
        # so a price p per hour fills it when 6 > p x k. The delay is the total shift over the 5 node-hours.
        for price, delay_h, reduction in ((100.0, 0.0, 0.0), (4.0, 0.2, 0.12), (2.5, 0.6, 0.24),
                                          (1.6, 1.2, 0.36), (1e-3, 2.0, 0.48)):
            with self.subTest(price=price):
                busy = capacity.solve_busy_profile(self.lp, self.INTENSITY, price)
                self.assertAlmostEqual(capacity.compute_delay_h(self.lp, busy), delay_h)
                self.assertAlmostEqual(1 - self.INTENSITY @ busy / (self.INTENSITY @ self.lp.easy_busy), reduction)

    def test_delay_of_a_rigid_schedule_is_its_response_time_change(self) -> None:
        easy = make_toy_schedule()
        shifted = easy.assign(starting_time=[10800.0, 10800.0, 3600.0])
        shifted = shifted.assign(finish_time=shifted.starting_time + shifted.execution_time)
        busy = capacity.compute_busy_by_slot(shifted, self.lp.slots, capacity.SLOT_SECONDS)

        self.assertAlmostEqual(capacity.compute_delay_h(self.lp, busy), 2.2)
        self.assertAlmostEqual(
            capacity.compute_delay_h(self.lp, busy),
            compute_weighted_response_time_h(shifted) - compute_weighted_response_time_h(easy),
        )


class ToyBoundTest(unittest.TestCase):
    """T3 at a chosen delay, from the price points of the worked example."""

    # Prices per hour, in the signal's units, of the frontier points at 0, 0.2, 0.6, 1.2 and 2.0 h of delay.
    PRICES_PER_HOUR = (100.0, 4.0, 2.5, 1.6, 1e-3)

    @classmethod
    def setUpClass(cls) -> None:
        intensity = ToyFrontierTest.INTENSITY
        lp = capacity.build_capacity_lp(make_toy_schedule(), machine_nodes=2, max_lateness_h=6)
        intensity_std = capacity.select_scheduling_window(intensity).std()
        standardized = capacity.standardize(intensity)
        frontier = {
            ("toy", price / intensity_std): capacity.solve_busy_profile(lp, standardized, price / intensity_std)
            for price in cls.PRICES_PER_HOUR
        }
        cls.curve = pd.DataFrame(capacity.summarize_frontier({"toy": lp}, frontier, "carbon", intensity))

    def test_bounds_hold_the_curve_between_two_points(self) -> None:
        # With a budget of 1.0 h the LP reaches 32%, on the line from 0.6 h (24%) to 1.2 h (36%).
        # The point at 1.2 h, price 1.6, floors the mean intensity at 6.4 + 1.6 x 0.2 = 6.72, against 10 for EASY.
        reachable, guaranteed = capacity.bound_reduction_at_delay(self.curve, 1.0)
        self.assertAlmostEqual(reachable, 0.32)
        self.assertAlmostEqual(guaranteed, 0.328)

    def test_bounds_meet_at_a_point(self) -> None:
        reachable, guaranteed = capacity.bound_reduction_at_delay(self.curve, 0.6)
        self.assertAlmostEqual(reachable, 0.24)
        self.assertAlmostEqual(guaranteed, 0.24)

    def test_budgets_outside_the_points(self) -> None:
        reachable, _ = capacity.bound_reduction_at_delay(self.curve, -0.5)
        self.assertTrue(np.isnan(reachable))

        # Past the largest delay, only the point at price 1e-3 keeps a floor near its own: 5.2 - 0.001 x 1.0.
        reachable, guaranteed = capacity.bound_reduction_at_delay(self.curve, 3.0)
        self.assertAlmostEqual(reachable, 0.48)
        self.assertAlmostEqual(guaranteed, 0.4801)

    def test_rows_of_two_curves_are_rejected(self) -> None:
        other_curve = self.curve.assign(at_easy=2 * self.curve["at_easy"])
        with self.assertRaises(ValueError):
            capacity.bound_reduction_at_delay(pd.concat([self.curve, other_curve]), 1.0)


class CampaignEasyRunsTest(unittest.TestCase):
    """T3 finds one EASY run per workload and window of the campaign, without reading its outputs."""

    def test_finds_the_easy_run_of_each_workload_in_each_window(self) -> None:
        easy = capacity.locate_easy_runs(CAMPAIGN, Path("outputs"))

        self.assertEqual(len(easy), 36 * len(ladder.WORKLOAD_NAMES))
        run = easy.set_index("name").loc["easy_mustang-stress_PL_2020-07-20"]
        self.assertEqual((run.file, run.season, run.year), ("traces/PL_2020-07-20.csv", "summer", 2020))
        self.assertEqual(run.folder, Path("outputs") / "easy_mustang-stress_PL_2020-07-20")


@unittest.skipUnless(CAMPAIGN_OUTPUTS.is_dir(), "needs the ccgrid27 runs in analysis/outputs/ccgrid27")
class EasyRunMatchesWorkloadTest(unittest.TestCase):
    """T0 to T2 read the workload JSON and T3 the EASY runs, so both must hold the same jobs."""

    def test_easy_runs_replay_the_workload_jobs(self) -> None:
        easy_runs = capacity.locate_easy_runs(CAMPAIGN, CAMPAIGN_OUTPUTS)
        for workload in ladder.load_campaign_workloads(CAMPAIGN):
            order = np.argsort(workload.job_ids)
            for run in easy_runs.loc[easy_runs.workload == workload.name].itertuples():
                with self.subTest(run=run.name):
                    easy = capacity.load_easy_schedule(run.folder)
                    replay = easy[~easy.is_context].sort_values("job_id")

                    np.testing.assert_array_equal(replay.job_id, workload.job_ids[order])
                    np.testing.assert_array_equal(replay.requested_number_of_resources, workload.nodes[order])
                    np.testing.assert_array_equal(replay.submission_time, workload.submission_time_s[order])
                    # Batsim writes six decimals.
                    np.testing.assert_allclose(replay.execution_time, workload.execution_time_s[order], atol=1e-5)


class RealWindowTest(unittest.TestCase):
    """One Mustang window of the original campaign, on the jobs submitted in its first two days to keep the LPs small.

    They test the LP on real jobs, not how T3 finds its runs, so they keep the
    runs of the campaign that was here when they were written.
    """

    TRACE_NAME = "PL_2020-07-20"
    WORKLOAD_NAME = "mustang_stress"

    @classmethod
    def setUpClass(cls) -> None:
        window = next(row for _, row in ladder.load_windows().iterrows() if row.file.endswith(f"{cls.TRACE_NAME}.csv"))
        cls.carbon_by_instant = ladder.load_trace(window).carbon
        cls.machine_nodes = capacity.load_machine_nodes(MUSTANG_PLATFORM)
        cls.easy = helpers.load_jobs("original", f"easy_bf_{cls.WORKLOAD_NAME}_{cls.TRACE_NAME}", cls.machine_nodes)
        cls.early_easy = cls.easy[cls.easy.submission_time < 2 * 86400]

    def test_delay_matches_the_response_time_change_of_a_campaign_run(self) -> None:
        pricing_run = f"green_window_scheduling_carbon_h86400_{self.WORKLOAD_NAME}_{self.TRACE_NAME}"
        pricing = helpers.load_jobs(PRICING_GROUP, pricing_run, self.machine_nodes)
        lp = capacity.build_capacity_lp(self.easy, self.machine_nodes)
        replay = ~pricing.job_id.str.startswith("ctx_")
        busy = capacity.compute_busy_by_slot(pricing[replay], lp.slots, capacity.SLOT_SECONDS)

        is_easy_replay = ~self.easy.job_id.str.startswith("ctx_")
        expected = (compute_weighted_response_time_h(pricing[replay])
                    - compute_weighted_response_time_h(self.easy[is_easy_replay]))
        np.testing.assert_allclose(busy.sum(), lp.work.sum())
        # The slot centers stand for the exact start and finish times inside each hour; the gap is about 0.001 h.
        self.assertAlmostEqual(capacity.compute_delay_h(lp, busy), expected, delta=0.01)

    def test_curve_falls_with_the_price(self) -> None:
        lp = capacity.build_capacity_lp(self.early_easy, self.machine_nodes)
        intensity = capacity.average_by_slot(self.carbon_by_instant)
        standardized = capacity.standardize(intensity)

        points = []
        for price in (1e-4, 1e-2, 1.0):
            busy = capacity.solve_busy_profile(lp, standardized, price)
            np.testing.assert_allclose(busy.sum(), lp.work.sum())
            self.assertTrue(np.all(busy <= lp.free_capacity + 1e-6))
            points.append((capacity.compute_delay_h(lp, busy), 1 - intensity[: lp.slots] @ busy / (intensity[: lp.slots] @ lp.easy_busy)))

        delays, reductions = np.array(points).T
        self.assertGreater(reductions[0], 0.0)
        self.assertTrue(np.all(np.diff(delays) <= 1e-6), delays)
        self.assertTrue(np.all(np.diff(reductions) <= 1e-9), reductions)

    def test_hourly_slots_are_close_to_the_trace_instants(self) -> None:
        reductions = {}
        for slot_seconds, intensity in ((900, self.carbon_by_instant),
                                        (3600, capacity.average_by_slot(self.carbon_by_instant))):
            lp = capacity.build_capacity_lp(self.early_easy, self.machine_nodes, max_lateness_h=48, slot_seconds=slot_seconds)
            busy = capacity.solve_busy_profile(lp, intensity, price_per_hour=1e-6)
            reductions[slot_seconds] = 1 - intensity[: lp.slots] @ busy / (intensity[: lp.slots] @ lp.easy_busy)

        self.assertAlmostEqual(reductions[3600], reductions[900], delta=0.005)


if __name__ == "__main__":
    unittest.main()
