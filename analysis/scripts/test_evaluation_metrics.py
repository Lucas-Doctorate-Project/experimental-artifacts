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


def make_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["cr_h24", "cats_h06", "cr_h06", "cr_h12"],
            "workload": "mustang-slack",
            "zone": "DE",
            "window": "2019-02-04",
            "signal": "carbon",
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
        rated = em.add_exchange_rates(make_metrics(), min_delay_h=0.1).set_index("name")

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


if __name__ == "__main__":
    unittest.main()
