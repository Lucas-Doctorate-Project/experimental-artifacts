"""Tests for the signals and the campaign reader of helpers.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

The facility tests read the tracked intensity and facility extracts of the 36 windows.
"""

import tempfile
import unittest
from pathlib import Path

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
    def test_integrates_partial_steps(self):
        signal = helpers.build_step_signal([0, 900], [300.0, 280.0])

        self.assertAlmostEqual(helpers.integral(signal, 450, 1000), 450 * 300 + 100 * 280)


class SpeedTest(unittest.TestCase):
    def test_reads_the_speed_of_a_compute_node(self):
        self.assertAlmostEqual(helpers.platform("../workloads/platforms/mustang.xml")["speed_flops"], 110.4e9)

    def test_refuses_a_speed_it_cannot_read(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            helpers.parse_speed("fast")


class CampaignRunsTest(unittest.TestCase):
    """A campaign of two runs, easy and cats, listed in its TOML and described in its runs.csv."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.experiments = Path(folder.name)

    def write_campaign(self, listed, described):
        """A campaign whose TOML lists some runs and whose runs.csv describes others."""
        options = self.experiments / "options" / "toy"
        options.mkdir(parents=True)
        inputs = 'workload = "w.json"\nplatform = "p.xml"\nenvironmental_trace = "t.csv"\n'
        toml = "".join(f'[[experiment]]\nname = "{name}"\n{inputs}' for name in listed)
        (self.experiments / "toy.toml").write_text(toml)
        (options / "runs.csv").write_text("name,workload\n" + "".join(f"{name},stress\n" for name in described))
        return self.experiments / "toy.toml"

    def test_joins_what_a_run_is_with_the_inputs_it_reads(self):
        runs = helpers.read_campaign_runs(self.write_campaign(["easy", "cats"], ["cats", "easy"]))

        self.assertEqual(sorted(runs.name), ["cats", "easy"])
        self.assertEqual(runs.iloc[0][["workload", "workload_path", "platform"]].tolist(), ["stress", "w.json", "p.xml"])

    def test_refuses_a_run_that_runs_csv_does_not_describe(self):
        with self.assertRaisesRegex(ValueError, "1 runs are missing from runs.csv, such as .'cats'"):
            helpers.read_campaign_runs(self.write_campaign(["easy", "cats"], ["easy"]))

    def test_refuses_a_run_that_the_toml_does_not_list(self):
        with self.assertRaisesRegex(ValueError, "1 runs are missing from .*toy.toml, such as .'cats'"):
            helpers.read_campaign_runs(self.write_campaign(["easy"], ["easy", "cats"]))


if __name__ == "__main__":
    unittest.main()
