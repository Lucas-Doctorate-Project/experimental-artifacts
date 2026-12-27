"""Tests for signal_swap, on the example of its docstring.

One job of 1 h on one node that draws almost nothing when idle, so the savings
are those of the job. EASY runs it at 19h.
"""

import unittest

import numpy as np
import pandas as pd

import evaluation_metrics as em
import helpers
import signal_swap as swap
from toy_schedules import HOUR, make_jobs, move_jobs

MACHINE = {"busy_w": 100.0, "idle_w": 1e-9, "nodes": 1}
EASY = make_jobs([("A", 1, 1, 0, 19)])
POLICIES = {"week 1": move_jobs(EASY, {"A": 27}), "week 2": move_jobs(EASY, {"A": 37})}
WEEKS = {"week 1": {3: 300, 13: 400}, "week 2": {3: 400, 13: 200}}


def build_week(name: str) -> dict:
    """500 g/kWh at every hour, except for those of WEEKS."""
    hours = np.arange(em.HORIZON_SECONDS // 3600)
    values = pd.Series(hours % 24).map(WEEKS[name]).fillna(500.0).to_numpy(dtype=float)
    return helpers.build_step_signal(hours * HOUR, values)


def swap_weeks(signals: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for week, signal in signals.items():
        savings = swap.count_in_window(EASY, POLICIES, MACHINE, "carbon", signal)
        rows += [{"counted_window": week} | saving for saving in savings]
    return pd.DataFrame(rows).assign(workload="w", config="c", signal="carbon", zone="DE")


class ExampleTest(unittest.TestCase):
    def setUp(self):
        self.swaps = swap_weeks({week: build_week(week) for week in WEEKS})
        self.total = self.swaps[self.swaps.scale == "total"]

    def test_each_schedule_is_counted_in_each_week(self):
        table = self.total.pivot(index="decided_window", columns="counted_window", values="saving_pct")
        np.testing.assert_allclose(table, [[40, 20], [20, 60]])

    def test_own_saving_is_the_one_of_the_evaluation(self):
        for week, policy in POLICIES.items():
            expected = em.measure_saving(EASY, policy, MACHINE, "carbon", build_week(week))
            own = self.swaps[self.swaps.decided_window.eq(week) & self.swaps.counted_window.eq(week)]
            own = own.set_index("scale").saving_pct
            self.assertAlmostEqual(own["total"], expected["saving_pct"])
            self.assertAlmostEqual(own["intraday"], expected["saving_intraday_pct"])

    def test_knowledge_is_own_minus_habit(self):
        rows = swap.split_saving(self.total).set_index("window")
        np.testing.assert_allclose(rows[["own_pct", "habit_pct", "knowledge_pp"]], [[40, 20, 20], [60, 20, 40]])

    def test_equal_weeks_leave_no_knowledge(self):
        """Week 1 again, with both schedules counted in it: the average own saving is the average habit."""
        swaps = swap_weeks({week: build_week("week 1") for week in WEEKS})
        self.assertAlmostEqual(swap.split_saving(swaps[swaps.scale == "total"]).knowledge_pp.mean(), 0)


class PValueTest(unittest.TestCase):
    def make_swaps(self, savings: np.ndarray) -> pd.DataFrame:
        decided, counted = np.indices(savings.shape)
        swaps = {"decided_window": decided.ravel(), "counted_window": counted.ravel(), "saving_pct": savings.ravel()}
        return pd.DataFrame(swaps).assign(zone="DE")

    def test_only_the_real_pairing_saves(self):
        """Eight windows have 40,320 pairings, so a random one almost never matches the real one."""
        self.assertLess(swap.compute_p_value(self.make_swaps(np.eye(8))), 0.001)

    def test_a_clock_saves_the_same_in_any_pairing(self):
        self.assertEqual(swap.compute_p_value(self.make_swaps(np.ones((8, 8)))), 1)

    def test_holm_corrects_by_rank(self):
        corrected = swap.correct_for_many_tests(pd.Series([0.04, 0.01, 0.03]))
        np.testing.assert_allclose(corrected, [0.06, 0.03, 0.06])


class InputTest(unittest.TestCase):
    def test_refuses_a_configuration_the_campaign_does_not_run(self):
        runs = pd.DataFrame({"config": ["a"], "workload": ["w"], "zone": ["DE"]})
        with self.assertRaises(ValueError):
            swap.select_groups(runs, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
