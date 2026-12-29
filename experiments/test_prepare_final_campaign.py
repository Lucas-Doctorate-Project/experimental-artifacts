"""Tests of prepare_final_campaign.py: the configurations, and one window written to a temporary folder."""

import csv
import json
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

import prepare_ccgrid27
import prepare_final_campaign
from policy_options import VARIANTS
from prepare_final_campaign import (
    DELAY_LIMITS_H, FORECASTS, JOINT_ALPHAS, WORKLOADS, list_configs, prepare_campaign,
)  # fmt: skip
from window_signals import read_windows


class ConfigurationsTest(unittest.TestCase):
    def test_grid_of_delay_limits_is_complete(self):
        ran = {
            (config.policy, config.forecast, config.delay_limit_s)
            for config in list_configs()
            if config.delay_price_lambda is None and config.signal == "carbon" and config.score_idle_watts in (None, 10)
        }
        for policy in ("EASY-CR", "CATS"):
            for forecast in FORECASTS:
                self.assertTrue({(policy, forecast, hours * 3600) for hours in DELAY_LIMITS_H} <= ran)

    def test_easy_cc_withholds_up_to_400_nodes_without_planning_ahead(self):
        for forecast in FORECASTS:
            for plan_ahead, expected in ((True, {50, 100, 200}), (False, {50, 100, 200, 400})):
                nodes = {
                    config.withheld_nodes
                    for config in list_configs()
                    if (config.forecast, config.plan_ahead, config.signal) == (forecast, plan_ahead, "carbon")
                }
                self.assertEqual(nodes, expected)

    def test_each_signal_runs_the_same_policies(self):
        """What schedules on water also schedules on each joint signal, and carbon has the same name with no suffix."""
        names = {config.name for config in list_configs()}
        water = {config.name.removesuffix("_water") for config in list_configs() if config.signal == "water"}
        self.assertEqual({config.policy for config in list_configs() if config.name in water}, set(VARIANTS) - {"EASY"})
        for alpha in JOINT_ALPHAS:
            joint = {config.name for config in list_configs() if config.signal_alpha == alpha}
            self.assertEqual(joint, {f"{name}_joint{alpha}" for name in water})
        self.assertLessEqual(water, names)

    def test_names_are_unique(self):
        names = [config.name for config in list_configs()]
        self.assertEqual(len(names), len(set(names)))

    def test_easy_cr_decides_with_idle_nodes_off_and_on(self):
        easy_cr = [config for config in list_configs() if config.policy == "EASY-CR" and config.signal == "carbon"]
        for forecast in FORECASTS:
            idle = {config.score_idle_watts for config in easy_cr if config.forecast == forecast}
            self.assertEqual(idle, {10, 160})


class CampaignFilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.folder)
        for module in (prepare_final_campaign, prepare_ccgrid27):
            patch = mock.patch.object(module, "EXPERIMENTS", cls.folder)
            patch.start()
            cls.addClassCleanup(patch.stop)
        prepare_campaign("campaign", list_configs(), read_windows()[:1])
        with (cls.folder / "options/campaign/runs.csv").open() as stream:
            cls.runs = {row["name"]: row for row in csv.DictReader(stream)}
        cls.experiments = tomllib.loads((cls.folder / "campaign.toml").read_text())["experiment"]

    def test_campaign_and_table_list_the_same_runs(self):
        self.assertEqual([run["name"] for run in self.experiments], list(self.runs))
        self.assertEqual(len(self.runs), len(WORKLOADS) * len(list_configs()))

    def test_every_option_file_exists(self):
        for run in self.experiments:
            if run["variant_name"] != "easy_bf":
                json.loads((self.folder / run["variant_options"]).read_text())

    def test_table_has_the_settings_of_the_run(self):
        run = self.runs["easy-cr_pd_h06_l0.1_queue_mustang-stress_DE_2019-02-04"]
        self.assertEqual((run["policy"], run["forecast"]), ("EASY-CR", "previous_day"))
        self.assertEqual((run["include_queue_delay"], run["withheld_nodes"]), ("True", ""))

    def test_refuses_to_replace_a_campaign(self):
        with self.assertRaises(FileExistsError):
            prepare_campaign("campaign", list_configs(), [])


if __name__ == "__main__":
    unittest.main()
