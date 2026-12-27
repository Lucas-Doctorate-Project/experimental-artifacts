"""Tests for policy_curves, on runs small enough to check by hand.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

CATS has three runs, at (2 h, 1.0%), (5 h, 1.6%) and (11 h, 1.9%).
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import policy_curves as pc


def make_runs(points: list[tuple[float, float]], **settings) -> pd.DataFrame:
    """The runs of one curve of one case, from (awrt_change_h, saving_pct), by default of CATS with known future."""
    runs = pd.DataFrame(points, columns=["awrt_change_h", "saving_pct"])
    case = dict(workload="mustang-slack", zone="DE", window="2019-02-04", signal="carbon", facility="grid")
    curve = dict.fromkeys(pc.CURVE_SETTINGS, "") | dict(policy="CATS", forecast="known_future", score_signal="carbon")
    names = [f"run_{i}" for i in range(len(runs))]
    runs = runs.assign(name=names, config=names, **case, **(curve | settings))
    return runs.assign(curve=runs.apply(pc.name_curve, axis=1))


CATS = make_runs([(2, 1.0), (5, 1.6), (11, 1.9)])


class CurveTest(unittest.TestCase):
    def read(self, awrt_change_h: float) -> float:
        return pc.read_curve(pc.build_curve(CATS), pd.Series([awrt_change_h]))[0]

    def test_starts_at_easy(self):
        self.assertAlmostEqual(self.read(1), 0.5)

    def test_joins_neighboring_runs(self):
        self.assertAlmostEqual(self.read(3.5), 1.3)

    def test_is_never_read_outside_its_points(self):
        self.assertTrue(np.isnan([self.read(-1), self.read(12)]).all())

    def test_is_named_by_what_does_not_move_a_run_along_it(self):
        runs = make_runs([(1, 1)], policy="EASY-CR", score_idle_watts="10")

        self.assertEqual(runs.curve[0], "EASY-CR known_future carbon idle 10 W")


class GapTest(unittest.TestCase):
    def test_compares_a_run_with_another_policy_at_its_own_delay(self):
        easy_cr = make_runs([(1, 0.8), (20, 2.5)], policy="EASY-CR")
        gaps = pc.compare_pair(easy_cr, CATS)

        self.assertAlmostEqual(gaps.gap_pp[0], 0.8 - 0.5)
        self.assertTrue(np.isnan(gaps.gap_pp[1]))

    def test_leaves_out_a_reference_with_a_single_run(self):
        # CATS has two runs or more, so it can be the reference of EASY-CR, and not the other way around.
        easy_cr = make_runs([(1, 0.8)], policy="EASY-CR")
        gaps = pc.compare_curves(pd.concat([CATS, easy_cr], ignore_index=True))

        self.assertEqual(gaps.reference_curve.unique().tolist(), ["CATS known_future carbon"])


class ComparableTest(unittest.TestCase):
    def compare(self, a: dict, b: dict) -> bool:
        return pc.are_comparable(*(make_runs([(1, 1)], **settings).iloc[0] for settings in (a, b)))

    def test_two_policies_with_the_same_forecast(self):
        self.assertTrue(self.compare({"policy": "CATS"}, {"policy": "EASY-CR", "score_idle_watts": "10"}))

    def test_two_policies_with_different_forecasts_are_refused(self):
        self.assertFalse(self.compare({"policy": "CATS"}, {"policy": "EASY-CR", "forecast": "previous_day"}))

    def test_two_policies_that_decide_on_different_signals_are_refused(self):
        self.assertFalse(self.compare({"policy": "CATS"}, {"policy": "EASY-CR", "score_signal": "water"}))

    def test_one_policy_with_two_forecasts(self):
        self.assertTrue(self.compare({}, {"forecast": "previous_day"}))

    def test_one_policy_with_two_changes_is_refused(self):
        self.assertFalse(self.compare({}, {"forecast": "previous_day", "score_signal": "water"}))

    def test_a_weight_and_its_signal_count_as_one_change(self):
        self.assertTrue(self.compare({"signal_alpha": "1.0"}, {"score_signal": "mixed", "signal_alpha": "0.5"}))

    def test_easy_cb_uses_no_forecast_and_is_compared_with_causal_ones(self):
        easy_cb = {"policy": "EASY-CB", "forecast": ""}

        self.assertTrue(self.compare(easy_cb, {"forecast": "previous_day"}))
        self.assertFalse(self.compare(easy_cb, {"forecast": "known_future"}))


class ExchangeRateTest(unittest.TestCase):
    def test_average_since_easy_and_in_the_last_step(self):
        rates = pc.measure_curve_rates(CATS)

        np.testing.assert_allclose(rates.average_rate_pp_per_h, [1.0 / 2, 1.6 / 5, 1.9 / 11])
        np.testing.assert_allclose(rates.marginal_rate_pp_per_h, [1.0 / 2, 0.6 / 3, 0.3 / 6])

    def test_is_unknown_where_no_delay_was_added(self):
        rates = pc.measure_curve_rates(make_runs([(-0.1, 0.5)]))

        self.assertTrue(np.isnan(rates.average_rate_pp_per_h.iloc[0]))


class LoadTest(unittest.TestCase):
    def test_fills_the_settings_that_a_campaign_does_not_have(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runs.csv"
            CATS.drop(columns=["signal_alpha", "curve"]).to_csv(path, index=False)

            self.assertEqual(pc.load_runs(path).curve.unique().tolist(), ["CATS known_future carbon"])


if __name__ == "__main__":
    unittest.main()
