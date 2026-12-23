"""Tests for window_aggregates, on a runs table written by hand.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

One workload, zone and signal in two windows. EASY-CR at 6 and 12 h is at
(2 h, 1.0%) and (4 h, 1.6%) in w1, (1 h, 0.4%) and (3 h, 0.9%) in w2. CATS at
6 h is at (1 h, 0.8%) in w1 and (5 h, 1.5%) in w2, and moves context jobs in w2.
EASY's bounded slowdown is 2 in w1 and 3 in w2, EASY-CR 6 h's 4 and 9.
"""

import unittest
from unittest import mock

import numpy as np
import pandas as pd

import evaluation_metrics as em
import window_aggregates as wa


def make_runs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["cr06_w1", "cr12_w1", "cats_w1", "cr06_w2", "cr12_w2", "cats_w2"],
            "workload": "mustang-slack",
            "zone": "DE",
            "window": ["w1"] * 3 + ["w2"] * 3,
            "signal": "carbon",
            "facility": "grid",
            "curve": ["EASY-CR", "EASY-CR", "CATS"] * 2,
            "delay_limit_h": [6.0, 12.0, 6.0] * 2,
            "smoothing_factor": np.nan,
            "delta_wrt_h": [2.0, 4.0, 1.0, 1.0, 3.0, 5.0],
            "saving_pct": [1.0, 1.6, 0.8, 0.4, 0.9, 1.5],
            "ceiling_reduction": np.nan,
            "ceiling_fraction_reachable": np.nan,
            "bounded_slowdown": [4.0, 5.0, 6.0, 9.0, 10.0, 12.0],
            "easy_bounded_slowdown": [2.0] * 3 + [3.0] * 3,
            "context_moved_area_share": [0.0, 0.0, 0.0, 0.0, 0.0, 0.2],
        }
    )


def make_ceiling() -> pd.DataFrame:
    """The same T3 in both windows. At 2 h it reaches 1 - (95 - 5 x 1.5 / 3.5) / 100 and guarantees 1 - 93.5 / 100."""
    return pd.DataFrame(
        {
            "intensity_trace": ["DE_w1", "DE_w1", "DE_w2", "DE_w2"],
            "facility": "grid",
            "signal": "carbon",
            "workload": "mustang-slack",
            "delay_h": [0.5, 4.0] * 2,
            "best": [95.0, 90.0] * 2,
            "at_easy": 100.0,
            "delay_price": [1.0, 0.1] * 2,
            "intensity_std": 1.0,
        }
    )


def select_row(table: pd.DataFrame, **values) -> pd.Series:
    matches = table.loc[np.logical_and.reduce([table[key] == value for key, value in values.items()])]
    assert len(matches) == 1, matches
    return matches.iloc[0]


class SummaryTest(unittest.TestCase):
    def test_twelve_windows_bound_the_median_by_their_third_and_tenth_values(self):
        self.assertEqual(wa.compute_median_interval_ranks(12), (3, 10))
        self.assertEqual(wa.compute_median_interval_ranks(6), (1, 6))
        self.assertIsNone(wa.compute_median_interval_ranks(5))

    def test_undefined_windows_are_left_out_of_n(self):
        summary = wa.summarize_windows(pd.Series([*range(12, 0, -1), np.nan], dtype=float))

        self.assertEqual((summary["windows"], summary["n"], summary["positive"]), (13, 12, 12))
        self.assertEqual((summary["median"], summary["q1"], summary["q3"]), (6.5, 3.75, 9.25))
        self.assertEqual((summary["ci_low"], summary["ci_high"]), (3, 10))


class TableTest(unittest.TestCase):
    def test_joint_weights_are_distinct_curves_and_not_metrics(self):
        cats = make_runs().query("curve == 'CATS'").assign(
            policy="CATS", forecast="previous_day", score_idle_watts="", score_signal="mixed",
            signal_weight=[.1, .3], signal_sigma=[.5, .8])
        runs = pd.concat([cats.assign(signal_alpha=a) for a in (.25, .5, .75)], ignore_index=True)
        runs["curve"] = runs.apply(em.name_policy_curve, axis=1)
        points = wa.summarize_points(runs)
        self.assertFalse(set(em.JOINT_COLUMNS).intersection(points.metric))
        savings = points.loc[points.metric == "saving_pct"]
        self.assertEqual(set(savings.curve), {f"CATS previous_day mixed alpha {a}" for a in (.25, .5, .75)})
        self.assertTrue(savings.windows.eq(2).all())


    def test_points_pair_each_setting_across_windows(self):
        points = wa.summarize_points(make_runs())

        saving = select_row(points, curve="EASY-CR", delay_limit_h=6.0, metric="saving_pct")
        self.assertAlmostEqual(saving["median"], 0.7)
        self.assertEqual((saving["windows"], saving["n"]), (2, 2))
        self.assertTrue(np.isnan(saving["ci_low"]))  # too few windows

    def test_bounded_slowdown_ratio_is_paired_by_window(self):
        points = wa.summarize_points(make_runs())

        # The ratios are 2 and 3; the ratio of the medians would be 6.5 / 2.5 = 2.6.
        ratio = select_row(points, curve="EASY-CR", delay_limit_h=6.0, metric="bounded_slowdown_ratio")
        self.assertAlmostEqual(ratio["median"], 2.5)

    def test_marks_the_settings_and_curves_that_move_context_jobs(self):
        runs = make_runs()
        points = wa.summarize_points(runs)
        self.assertTrue(select_row(points, curve="CATS", metric="saving_pct")["moves_context"])
        self.assertFalse(select_row(points, curve="EASY-CR", delay_limit_h=6.0, metric="saving_pct")["moves_context"])

        runs.loc[0, ["ceiling_reduction", "ceiling_fraction_reachable"]] = [0.05, 0.7]
        curves = wa.summarize_curves(wa.read_curves_on_delay_grid(runs, make_ceiling()), runs)
        self.assertTrue(select_row(curves, curve="CATS", measure="saving_pct", delay_h=2)["moves_context"])
        self.assertFalse(select_row(curves, curve="T3 reachable", delay_h=2)["moves_context"])

    def test_refuses_two_runs_of_a_curve_in_one_window(self):
        with self.assertRaisesRegex(ValueError, "two rows in one window"):
            wa.summarize_points(make_runs().assign(delay_limit_h=6.0))

    def test_wins_count_only_the_windows_with_a_gap(self):
        runs = make_runs()
        with mock.patch.object(wa, "MIN_WINDOW_SHARE", 0.5):
            gaps = wa.summarize_gaps(em.compute_case_comparisons(runs), runs)

        # In w1 EASY-CR saves 0.5% at 1 h. In w2 it stops at 3 h, short of CATS's 5 h.
        cats = select_row(gaps, curve="CATS", reference_curve="EASY-CR")
        self.assertEqual((cats["windows"], cats["n"], cats["positive"]), (2, 1, 1))
        self.assertAlmostEqual(cats["median"], 0.3)

    def test_gaps_from_too_few_windows_keep_only_n_and_wins(self):
        runs = make_runs()
        gaps = wa.summarize_gaps(em.compute_case_comparisons(runs), runs)

        cats = select_row(gaps, curve="CATS", reference_curve="EASY-CR")  # 1 of 2 windows, under 3/4
        self.assertEqual((cats["windows"], cats["n"], cats["positive"]), (2, 1, 1))
        self.assertTrue(cats[wa.STATISTICS].isna().all())

    def test_grid_points_reached_in_too_few_windows_keep_only_n(self):
        readings = wa.read_curves_on_delay_grid(make_runs(), None)
        curves = wa.summarize_groups(readings, [*wa.GROUP_KEYS, "curve", "measure", "delay_h"], "value", 0.75)

        at_2h = select_row(curves, curve="EASY-CR", measure="saving_pct", delay_h=2)
        self.assertAlmostEqual(at_2h["median"], (1.0 + 0.65) / 2)
        at_4h = select_row(curves, curve="EASY-CR", measure="saving_pct", delay_h=4)
        self.assertEqual((at_4h["windows"], at_4h["n"]), (2, 1))
        self.assertTrue(np.isnan(at_4h["median"]))
        self.assertNotIn("ceiling_reduction", set(curves.measure))  # runs.csv computed without T3

    def test_reads_t3_on_the_grid_from_the_table_the_runs_used(self):
        runs = make_runs()
        # 0.05 is 0.7 of T3's reachable 1/14 at the run's 2 h.
        runs.loc[0, ["ceiling_reduction", "ceiling_fraction_reachable"]] = [0.05, 0.7]
        readings = wa.read_curves_on_delay_grid(runs, make_ceiling())

        reachable = select_row(readings, window="w1", curve="T3 reachable", delay_h=2)
        self.assertAlmostEqual(reachable["value"], 1 - (95 - 5 * 1.5 / 3.5) / 100)
        self.assertAlmostEqual(select_row(readings, window="w1", curve="T3 guaranteed", delay_h=2)["value"], 0.065)

        runs.loc[0, "ceiling_fraction_reachable"] = 0.5
        with self.assertRaisesRegex(ValueError, "not the T3 table"):
            wa.read_curves_on_delay_grid(runs, make_ceiling())


if __name__ == "__main__":
    unittest.main()
