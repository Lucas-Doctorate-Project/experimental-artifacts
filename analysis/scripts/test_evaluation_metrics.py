"""Tests for the tables of evaluation_metrics, on a metrics table written by hand.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

One case and signal with two curves, listed out of order: EASY-CR at 6, 12
and 24 h, at (2 h, 1.0%), (5 h, 1.6%) and (11 h, 1.9%), and CATS at 6 h,
at (1 h, 0.8%).
"""

import unittest

import numpy as np
import pandas as pd

import evaluation_metrics as em
import helpers

HOUR = 3600.0
# For the context saving: intensity 10 except 4 from 3 h to 5 h, on a 2-node machine.
MACHINE = {"busy_w": 110.0, "idle_w": 10.0, "nodes": 2}
SIGNAL = helpers.build_step_signal(np.arange(24) * 900.0, np.repeat([10.0, 10, 10, 4, 4, 10], 4))


def make_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["cr_h24", "cats_h06", "cr_h06", "cr_h12"],
            "workload": "mustang-slack",
            "zone": "DE",
            "window": "2019-02-04",
            "signal": "carbon",
            "facility": "grid",
            "curve": ["EASY-CR", "CATS", "EASY-CR", "EASY-CR"],
            "delta_wrt_h": [11.0, 1.0, 2.0, 5.0],
            "saving_pct": [1.9, 0.8, 1.0, 1.6],
        }
    )


class CurveNameTest(unittest.TestCase):
    def test_names_leave_out_what_moves_a_run_along_its_curve(self):
        run = pd.Series({"policy": "EASY-CR", "forecast": "known_future", "score_idle_watts": "107"})
        self.assertEqual(em.name_policy_curve(run), "EASY-CR known_future idle 107 W")

        run = pd.Series({"policy": "EASY-CB", "forecast": "", "score_idle_watts": ""})
        self.assertEqual(em.name_policy_curve(run), "EASY-CB")


class ExchangeRateTableTest(unittest.TestCase):
    def test_each_run_gets_the_rates_of_its_own_curve(self):
        rated = em.add_exchange_rates(make_metrics()).set_index("name")

        np.testing.assert_allclose(
            rated.loc[["cr_h06", "cr_h12", "cr_h24", "cats_h06"], "marginal_rate_pp_per_h"],
            [1.0 / 2, 0.6 / 3, 0.3 / 6, 0.8 / 1],
        )
        self.assertAlmostEqual(rated.loc["cr_h12", "average_rate_pp_per_h"], 1.6 / 5)


class ComparisonTableTest(unittest.TestCase):
    def test_compares_each_run_with_the_other_curves_only(self):
        comparisons = em.compute_case_comparisons(make_metrics()).set_index(["name", "reference_curve"])

        self.assertEqual(len(comparisons), 4)
        # CATS at 1 h against EASY-CR, which saves 0.5% at 1 h on its line from EASY to 2 h.
        self.assertAlmostEqual(comparisons.loc[("cats_h06", "EASY-CR"), "gap_pp"], 0.3)
        # EASY-CR at 2 h and beyond lies past the end of the CATS curve.
        self.assertTrue(np.isnan(comparisons.loc[("cr_h06", "CATS"), "gap_pp"]))


class CeilingCurveTest(unittest.TestCase):
    def test_takes_t3_of_the_facility_the_footprint_is_measured_in(self):
        ceiling = pd.DataFrame(
            {
                "intensity_trace": "DE_2019-02-04",
                "signal": "water",
                "workload": "mustang-slack",
                "facility": ["grid", "economizer"],
                "at_easy": [1.4, 2.1],
            }
        )
        run = pd.Series({"zone": "DE", "window": "2019-02-04", "workload": "mustang-slack", "facility": "economizer"})

        self.assertEqual(em.select_ceiling_curve(ceiling, run, "water").at_easy.tolist(), [2.1])


class ContextSavingTest(unittest.TestCase):
    """Context job X and replay jobs A, B, C, 1 node each, on MACHINE under SIGNAL."""

    def make_schedule(self, starts_h: list[float]) -> pd.DataFrame:
        jobs = pd.DataFrame(
            {
                "job_id": ["ctx_X", "A", "B", "C"],
                "requested_number_of_resources": 1,
                "starting_time": np.array(starts_h) * HOUR,
                "execution_time": [HOUR, 2 * HOUR, 2 * HOUR, HOUR],
            }
        )
        return jobs.assign(finish_time=jobs.starting_time + jobs.execution_time, is_context=[True, False, False, False])

    def measure(self, policy_starts_h: list[float]) -> tuple[float, float]:
        """saving_pct and the context jobs' part of it, against EASY at X 0 h, A 0 h, B 1 h, C 3 h."""
        easy, policy = self.make_schedule([0.0, 0.0, 1.0, 3.0]), self.make_schedule(policy_starts_h)
        signals = {"carbon": SIGNAL}
        easy_total = helpers.physical_totals(easy, MACHINE, signals, 6 * HOUR)["carbon_g"]
        policy_total = helpers.physical_totals(policy, MACHINE, signals, 6 * HOUR)["carbon_g"]
        context = em.compute_context_saving_pct(easy, policy, MACHINE, SIGNAL, easy_total)
        return 100 * (1 - policy_total / easy_total), context

    def test_moving_only_a_context_job_is_all_context_saving(self):
        saving, context = self.measure([3.0, 0.0, 1.0, 3.0])

        self.assertGreater(saving, 0)
        self.assertAlmostEqual(context, saving)

    def test_moving_only_replay_jobs_leaves_no_context_saving(self):
        saving, context = self.measure([0.0, 0.0, 3.0, 2.0])

        self.assertGreater(saving, 0)
        self.assertEqual(context, 0.0)


if __name__ == "__main__":
    unittest.main()
