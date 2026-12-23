import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from cc_mean7_pilot import DAY, MEASURES, capacity_diagnostics, forecast_days, pair_case, plan_blocks


class PlansTest(unittest.TestCase):
    @patch("cc_mean7_pilot.dm.read_log_messages")
    def test_silent_drain_day(self, read):
        from cc_mean7_pilot import check_plans
        run = SimpleNamespace(name="test", folder=None, withheld_nodes=50, forecast="known_future")
        jobs = pd.DataFrame(dict(submission_time=[0], starting_time=[0], finish_time=[32 * DAY + 5]))
        signal = np.ones((55, 96))
        signal[39, -24:] = 2

        def check(days, nodes=50):
            read.return_value = [json.dumps(dict(issued=d * DAY, withheld_nodes=nodes,
                blocks=plan_blocks(signal[d+7:d+9], d * DAY))) for d in days]
            return check_plans(run, signal, None, jobs)

        days = [*range(31), 32]
        self.assertEqual(check(days)[1], 32)
        for invalid in (days + [32], days + [31], days[1:], days[:-1]):
            with self.assertRaises(ValueError):
                check(invalid)
        with self.assertRaises(ValueError):
            check(days, 100)
        jobs.loc[0, "starting_time"] = 31 * DAY
        with self.assertRaisesRegex(ValueError, "job event days"):
            check(days)

    def test_ties_earliest_and_merged_midnight(self):
        days = np.ones((2, 96))
        self.assertEqual(plan_blocks(days, 0), [[0, 21600], [DAY, DAY + 21600]])
        days[0, -24:] = 2
        self.assertEqual(plan_blocks(days, 0), [[DAY - 21600, DAY + 21600]])

    def test_tomorrow_changes_only_when_reissued(self):
        signal = np.zeros((55, 96), dtype=int)
        signal[7, -24:] = 1
        for method in ("mean_7_days", "previous_day"):
            first = forecast_days(signal, 0, method)
            np.testing.assert_array_equal(first, np.zeros((2, 96)))
            self.assertTrue((forecast_days(signal, 1, method)[:, -24:] == 1).all())
            self.assertEqual(len(forecast_days(signal, 47, method)), 2)
        self.assertEqual(len(forecast_days(signal, 47, "known_future")), 1)
        np.testing.assert_array_equal(forecast_days(signal, 0, "known_future"), signal[7:9])

    def test_support_uses_only_simulated_points_and_separate_components(self):
        points = []
        for mode in ("previous_day", "known_future", "mean_7_days"):
            for n, cost in zip((50, 100, 200), (1, 3, 6) if mode != "mean_7_days" else (.5, 2, 7)):
                row = dict.fromkeys(MEASURES, 0.)
                row.update(zone="DE", window="a", workload="b", name=mode + str(n), forecast=mode,
                           withheld_nodes=n, delta_wrt_h=cost, saving_pct=cost, saving_intraday_pct=2 * cost)
                if mode == "mean_7_days":
                    row["saving_pct"] += 1
                    row["saving_intraday_pct"] -= 1
                points.append(row)
        paired = pd.DataFrame(pair_case(pd.DataFrame(points)))
        self.assertEqual(paired.supported.sum(), 2)
        self.assertTrue(paired.loc[~paired.supported, "equal_delay_diff_saving_pct"].isna().all())
        for _, row in paired.loc[paired.supported].iterrows():
            self.assertEqual(row.equal_delay_diff_saving_pct, 1)
            self.assertEqual(row.equal_delay_diff_saving_intraday_pct, -1)
            self.assertEqual(row.same_r_diff_delta_wrt_h, -1)

    def test_idle_with_queue_and_net_occupancy_are_distinct(self):
        jobs = pd.DataFrame(dict(submission_time=[0], starting_time=[450], finish_time=[1350],
                                 requested_number_of_resources=[4]))
        easy = jobs.assign(starting_time=0, finish_time=900)
        d = capacity_diagnostics(easy, jobs, np.array([True]), 4, 1)
        self.assertEqual(d["planned_node_h"], .25)
        self.assertEqual(d["idle_up_to_r_with_queue_node_h"], .125)
        self.assertEqual(d["net_busy_drop_node_h"], .5)
        self.assertEqual(d["mean_waiting_jobs_dirty"], .5)
