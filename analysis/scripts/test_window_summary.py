"""Tests for window_summary, on values that are easy to order.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import unittest

import numpy as np
import pandas as pd

import window_summary as ws


def make_table(saving: list[float], zone: str = "DE") -> pd.DataFrame:
    windows = [f"w{i}" for i in range(len(saving))]
    return pd.DataFrame({"config": "cats", "zone": zone, "window": windows, "saving_pct": saving})


class BoundRankTest(unittest.TestCase):
    def test_twelve_windows_use_the_third_and_tenth_values(self):
        self.assertEqual(ws.find_bound_rank(12), 3)

    def test_six_windows_need_the_two_extremes_and_five_are_too_few(self):
        self.assertEqual((ws.find_bound_rank(6), ws.find_bound_rank(5)), (1, 0))


class WindowsTest(unittest.TestCase):
    def test_summarizes_twelve_windows_in_any_order(self):
        summary = ws.summarize_windows(pd.Series(range(12, 0, -1)) - 2.0)

        self.assertEqual([summary[key] for key in ("q1", "median", "q3")], [1.75, 4.5, 7.25])
        self.assertEqual((summary["ci_low"], summary["ci_high"]), (1, 8))
        self.assertEqual(summary["above_zero"], 10)

    def test_leaves_out_the_windows_without_a_value(self):
        summary = ws.summarize_windows(pd.Series([1.0, 2.0, 3.0, np.nan]))

        self.assertEqual((summary["windows"], summary["defined"], summary["median"]), (4, 3, 2))

    def test_too_few_defined_windows_keep_only_the_counts(self):
        summary = ws.summarize_windows(pd.Series([1.0, 2.0, np.nan, np.nan]))

        self.assertEqual(summary, {"windows": 4, "defined": 2, "above_zero": 2})


class TableTest(unittest.TestCase):
    COUNTRIES = pd.concat([make_table([1, 2, 3]), make_table([10, 20, 30], zone="FR")])

    def test_keeps_the_countries_apart(self):
        summary = ws.summarize_table(self.COUNTRIES, ["config"], ["saving_pct"])

        self.assertEqual(summary.set_index("zone")["median"].to_dict(), {"DE": 2, "FR": 20})

    def test_pools_them_only_on_request(self):
        summary = ws.summarize_table(self.COUNTRIES, ["config"], ["saving_pct"], pool_countries=True)

        self.assertEqual(summary[["windows", "median"]].values.tolist(), [[6, 6.5]])

    def test_refuses_two_rows_of_the_same_window(self):
        table = pd.concat([make_table([1, 2]), make_table([3, 4])])

        with self.assertRaisesRegex(ValueError, "more than one row"):
            ws.summarize_table(table, ["config"], ["saving_pct"])


if __name__ == "__main__":
    unittest.main()
