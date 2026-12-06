"""Tests for the facility scenarios of helpers.load_signals.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

They read the tracked intensity and facility extracts of the 36 windows.
"""

import unittest

import numpy as np
import pandas as pd

import helpers


def load_windows():
    return pd.read_csv(helpers.ROOT / "intensities/windows.csv")


class FacilityScenarioTest(unittest.TestCase):
    def test_scenarios_follow_the_footprint_model(self):
        facilities = pd.read_csv(helpers.ROOT / "intensities/facility/facility.csv")
        facilities = facilities.set_index("zone")
        for row in load_windows().itertuples(index=False):
            with self.subTest(window=row.file):
                path = f"../intensities/{row.file}"
                site = facilities.loc[row.zone]
                scenarios = {"grid": helpers.load_signals(path)} | {
                    scenario: helpers.load_signals(path, facility=scenario)
                    for scenario in helpers.FACILITY_SCENARIOS
                }
                carbon = {name: signals["carbon"]["values"] for name, signals in scenarios.items()}
                water = {name: signals["water"]["values"] for name, signals in scenarios.items()}

                np.testing.assert_allclose(carbon["dry"], site.pue * carbon["grid"])
                np.testing.assert_allclose(water["dry"], site.pue * water["grid"])
                np.testing.assert_array_equal(carbon["continuous"], carbon["dry"])
                np.testing.assert_array_equal(carbon["economizer"], carbon["dry"])
                np.testing.assert_allclose(water["continuous"] - water["dry"], site.wue)

                # The economizer cools dry or evaporates all the heat; a winter window may never
                # evaporate.
                on_site = water["economizer"] - water["dry"]
                self.assertTrue(
                    np.all(np.isclose(on_site, 0.0) | np.isclose(on_site, site.wue_evap))
                )

    def test_integrals_scale_with_the_facility(self):
        path = f"../intensities/{load_windows().file.iloc[0]}"
        grid = helpers.load_signals(path)["carbon"]
        dry = helpers.load_signals(path, facility="dry")["carbon"]
        pue = dry["values"][0] / grid["values"][0]
        end = grid["times"][-1]

        ratio = helpers.integral(dry, 0.0, end) / helpers.integral(grid, 0.0, end)
        self.assertAlmostEqual(ratio, pue)

    def test_unknown_scenario_is_rejected(self):
        with self.assertRaises(ValueError):
            helpers.load_signals(f"../intensities/{load_windows().file.iloc[0]}", facility="wet")


class StepSignalTest(unittest.TestCase):
    def test_integral_covers_partial_steps_and_the_last_step(self):
        # 100 per second during [0, 10), then 300 per second during [10, 20).
        signal = helpers.build_step_signal([0.0, 10.0], [100.0, 300.0])

        self.assertAlmostEqual(helpers.integral(signal, 5.0, 15.0), 5 * 100 + 5 * 300)
        # The last value holds for one more step, up to t = 20.
        self.assertAlmostEqual(helpers.integral(signal, 0.0, 20.0), 10 * 100 + 10 * 300)


class PlatformTest(unittest.TestCase):
    def test_compute_nodes_and_their_speed(self):
        for name, nodes, speed in (("mustang", 1600, 110.4e9), ("trinity", 9408, 1177.6e9)):
            with self.subTest(platform=name):
                machine = helpers.platform(f"../workloads/platforms/{name}.xml")
                self.assertEqual(machine["nodes"], nodes)
                self.assertAlmostEqual(machine["speed_flops"], speed)



class CampaignRunsTest(unittest.TestCase):
    def test_reads_the_ccgrid27_runs_with_their_inputs(self):
        runs = helpers.read_campaign_runs(helpers.ROOT / "experiments" / "ccgrid27.toml")
        easy = runs.loc[(runs.workload == "mustang-slack") & (runs.policy == "EASY")].set_index(["zone", "window"])

        self.assertEqual(len(runs), 1296)
        self.assertEqual(
            easy.loc[("DE", "2019-02-04"), "environmental_trace"], "../intensities/traces/DE_2019-02-04.csv"
        )
        self.assertEqual(easy.workload_path.unique().tolist(), ["../workloads/ccgrid27/mustang-slack.json"])

if __name__ == "__main__":
    unittest.main()
