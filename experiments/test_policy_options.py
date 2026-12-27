"""Tests of policy_options.py."""

import json
import unittest

import numpy as np

from policy_options import Config, RunInputs, build_options, combine_signals
from prepare_cats import EXPERIMENTS
from prepare_ccgrid27 import CONFIGS as CCGRID27_CONFIGS
from prepare_ccgrid27 import WORKLOADS

# Standard deviations: 50 for carbon, 2 for water.
PAST_MEANS = {"carbon": np.array([100.0, 200.0]), "water": np.array([1.0, 5.0])}
INPUTS = RunInputs("window.csv", "history.csv", "seven-days.csv", PAST_MEANS)


def build(policy: str, **settings) -> dict:
    return build_options(Config("name", policy, **settings), "mustang", INPUTS)


class PolicyOptionsTest(unittest.TestCase):
    def test_known_future_reads_the_window_and_previous_day_the_history(self):
        self.assertEqual(build("EASY-CC", forecast="known_future")["intensity_trace"], "window.csv")
        self.assertEqual(build("EASY-CC", forecast="previous_day")["intensity_trace"], "history.csv")

    def test_seven_day_mean_is_the_previous_day_of_its_own_file(self):
        for policy, trace in (("EASY-CC", "intensity_trace"), ("EASY-CR", "intensity_trace"), ("CATS", "history_file")):
            options = build(policy, forecast="seven_day_mean")
            self.assertEqual((options[trace], options["forecast"]), ("seven-days.csv", "previous_day"))

    def test_delay_price_scales_the_deviation_of_the_decision_signal(self):
        priced = {"forecast": "known_future", "delay_price_lambda": 0.1, "include_queue_delay": True}
        self.assertAlmostEqual(build("EASY-CR", signal="carbon", **priced)["delay_price"], 5.0)
        self.assertAlmostEqual(build("EASY-CR", signal="water", **priced)["delay_price"], 0.2)

    def test_joint_signal_states_its_weight_and_the_deviations(self):
        options = build("EASY-CC", forecast="known_future", signal="joint", signal_alpha=0.25)
        self.assertEqual([options[name] for name in ("signal", "alpha")], ["joint", 0.25])
        self.assertEqual([options[name] for name in ("carbon_sigma", "water_sigma")], [50.0, 2.0])

    def test_joint_signal_weighs_the_deviations(self):
        """At 0.5, one deviation of carbon counts as much as one of water, here in opposite directions."""
        carbon, water = np.array([100.0, 200.0]), np.array([5.0, 1.0])
        self.assertAlmostEqual(combine_signals(carbon, water, 0.5).std(), 0)
        np.testing.assert_allclose(combine_signals(carbon, water, 1), carbon)
        np.testing.assert_allclose(combine_signals(carbon, water, 0), water)

    def test_delay_price_uses_the_units_of_the_joint_signal(self):
        priced = {"forecast": "known_future", "delay_price_lambda": 0.1, "include_queue_delay": True}
        options = build("EASY-CR", signal="joint", signal_alpha=0.5, **priced)
        joint = combine_signals(PAST_MEANS["carbon"], PAST_MEANS["water"], 0.5)
        self.assertAlmostEqual(options["delay_price"], 0.1 * joint.std())

    def test_no_price_leaves_the_original_score(self):
        self.assertNotIn("delay_price", build("EASY-CR", forecast="known_future"))

    def test_mean_of_the_past_day_reads_the_history(self):
        options = build("EASY-CB", backfill_reference="past_day_mean", exempt_walltime_s=3600)
        self.assertEqual((options["intensity_trace"], options["exempt_walltime_seconds"]), ("history.csv", 3600))

    def test_easy_takes_no_options(self):
        self.assertIsNone(build("EASY"))

    def test_ccgrid27_configurations_keep_their_options(self):
        """The options of the paper, except for the history file, which has water too and another path."""
        window = "DE_2019-02-04"
        folder = EXPERIMENTS / "options" / "ccgrid27"
        inputs = RunInputs(f"../intensities/traces/{window}.csv", f"options/ccgrid27/history/{window}.csv", "", {})
        for name, (policy, _, forecast, limit, smoothing, idle) in CCGRID27_CONFIGS.items():
            for machine in sorted(set(WORKLOADS.values())):
                with self.subTest(config=name, machine=machine):
                    config = Config(
                        name, policy, forecast, delay_limit_s=limit, smoothing_factor=smoothing,
                        score_idle_watts=idle(machine) if callable(idle) else idle,
                    )  # fmt: skip
                    scope = f"{machine}_" if policy == "EASY-CR" else ""
                    path = folder / f"{name}_{scope}{window}.json"
                    published = json.loads(path.read_text()) if path.exists() else None
                    if policy == "CATS":
                        published["signal"] = "carbon"  # the default of Batsched, now written out
                    self.assertEqual(build_options(config, machine, inputs), published)


if __name__ == "__main__":
    unittest.main()
