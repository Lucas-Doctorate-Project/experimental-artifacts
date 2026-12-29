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
    DELAY_LIMITS_H, FORECASTS, JOINT_ALPHAS, WORKLOADS, Study, choose_middle_windows, list_configs, list_parts,
    prepare_campaign,
)  # fmt: skip
from window_signals import name_window, read_windows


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

    def test_delay_prices_with_and_without_the_delay_of_the_queue(self):
        for forecast in FORECASTS:
            for queue, expected in ((True, {0.01, 0.03, 0.06}), (False, {0.03, 0.1})):
                prices = {
                    config.delay_price_lambda
                    for config in list_configs()
                    if (config.forecast, config.include_queue_delay, config.signal) == (forecast, queue, "carbon")
                    and config.delay_price_lambda is not None
                }
                self.assertEqual(prices, expected)

    def test_other_signals_use_one_delay_price(self):
        priced = [c for c in list_configs() if c.signal != "carbon" and c.delay_price_lambda is not None]
        self.assertEqual({(config.delay_price_lambda, config.include_queue_delay) for config in priced}, {(0.03, True)})
        self.assertEqual(len(priced), 12)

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


class PartsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts = list_parts(read_windows())
        cls.busy, cls.lighter = cls.parts["final-campaign"]
        [cls.lighter_ahead] = cls.parts["final-campaign-easy-cc-ahead"]
        [cls.lighter_signals] = cls.parts["final-campaign-lighter-signals"]
        [cls.priced] = cls.parts["final-campaign-delay-price"]

    def test_parts_together_run_every_configuration_once_on_the_busy_workloads(self):
        self.assertCountEqual(self.busy.configs + self.priced.configs[1:], list_configs())

    def test_only_one_part_depends_on_the_delay_price(self):
        self.assertEqual({config.delay_price_lambda for config in self.busy.configs + self.lighter.configs}, {None})
        self.assertTrue(all(config.delay_price_lambda for config in self.priced.configs[1:]))

    def test_every_study_runs_easy_once_in_each_case(self):
        for studies in self.parts.values():
            for study in studies:
                self.assertEqual([config.policy for config in study.configs].count("EASY"), 1)

    def test_lighter_workloads_run_in_the_middle_window_of_each_zone_and_season(self):
        expected = [
            "DE_2021-06-07", "DE_2021-10-25", "DE_2021-12-13", "DE_2023-05-29",
            "FR_2021-01-18", "FR_2021-03-29", "FR_2021-09-13", "FR_2022-08-01",
            "PL_2019-07-01", "PL_2021-12-13", "PL_2022-09-05", "PL_2023-05-01",
        ]  # fmt: skip
        for study in (self.lighter, self.lighter_ahead, self.lighter_signals):
            self.assertEqual([name_window(window) for window in study.windows], expected)

    def test_middle_window_does_not_depend_on_the_order(self):
        windows = read_windows()
        self.assertEqual(choose_middle_windows(windows[::-1]), choose_middle_windows(windows))

    def test_lighter_workloads_run_easy_cr_and_both_versions_of_easy_cc(self):
        configs = self.lighter.configs[1:] + self.lighter_ahead.configs[1:]
        ran = [(config.policy, config.plan_ahead, config.forecast) for config in configs]
        policies = (("EASY-CR", None), ("EASY-CC", False), ("EASY-CC", True))
        self.assertCountEqual(ran, [(*policy, forecast) for policy in policies for forecast in FORECASTS] * 3)

    def test_lighter_workloads_run_cats_and_easy_cb_on_carbon(self):
        ran = {config.name for config in self.lighter_signals.configs[1:] if config.signal == "carbon"}
        cats = {f"cats_{forecast}_h{hours}" for forecast in FORECASTS.values() for hours in ("06", "12", "24")}
        self.assertEqual(ran, cats | {"easy-cb_a050", "easy-cb_day_e0h"})

    def test_lighter_workloads_run_every_policy_on_water_and_on_the_joint_signal(self):
        for signal, alpha in (("water", None), ("joint", 0.5)):
            configs = [config for config in self.lighter_signals.configs if config.signal == signal]
            forecasts = [(policy, forecast) for policy in ("EASY-CR", "CATS", "EASY-CC") for forecast in FORECASTS]
            self.assertCountEqual([(c.policy, c.forecast) for c in configs], [("EASY-CB", None), *forecasts])
            self.assertEqual({config.signal_alpha for config in configs}, {alpha})

    def test_no_policy_run_is_in_two_parts_of_the_lighter_workloads(self):
        parts = (self.lighter, self.lighter_ahead, self.lighter_signals)
        names = [config.name for study in parts for config in study.configs[1:]]
        self.assertEqual(len(names), len(set(names)))

    def test_lighter_workloads_use_the_settings_of_the_busy_ones(self):
        for study in (self.lighter, self.lighter_ahead, self.lighter_signals):
            self.assertLessEqual(set(study.configs), set(self.busy.configs))

    def test_every_workload_file_exists_and_no_name_repeats(self):
        workloads = [WORKLOADS / workload for study in (self.busy, self.lighter) for workload in study.workloads]
        self.assertEqual([path for path in workloads if not path.exists()], [])
        self.assertEqual(len({path.stem for path in workloads}), 15)


class CampaignFilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.folder)
        for module in (prepare_final_campaign, prepare_ccgrid27):
            patch = mock.patch.object(module, "EXPERIMENTS", cls.folder)
            patch.start()
            cls.addClassCleanup(patch.stop)
        first, second = read_windows()[:2]
        easy = [config for config in list_configs() if config.name == "easy"]
        cls.studies = [
            Study(list_configs(), ["ccgrid27/mustang-slack.json", "ccgrid27/mustang-stress.json"], [first]),
            Study(easy, ["lighter/mustang-2011-12-12.json"], [first, second]),
        ]
        prepare_campaign("campaign", cls.studies)
        with (cls.folder / "options/campaign/runs.csv").open() as stream:
            cls.runs = {row["name"]: row for row in csv.DictReader(stream)}
        cls.experiments = tomllib.loads((cls.folder / "campaign.toml").read_text())["experiment"]

    def test_campaign_and_table_list_the_same_runs(self):
        self.assertEqual([run["name"] for run in self.experiments], list(self.runs))
        self.assertEqual(len(self.runs), 2 * len(list_configs()) + 2)

    def test_pilot_has_the_first_window_of_each_study(self):
        pilot = tomllib.loads((self.folder / "campaign-pilot.toml").read_text())["experiment"]
        self.assertEqual(len(pilot), 2 * len(list_configs()) + 1)
        self.assertEqual({run["name"][-13:] for run in pilot}, {"DE_2019-02-04"})

    def test_run_reads_the_file_of_its_workload(self):
        lighter = [run["workload"] for run in self.experiments if "2011-12-12" in run["name"]]
        self.assertEqual(set(lighter), {"../workloads/lighter/mustang-2011-12-12.json"})
        self.assertEqual(self.runs["easy_mustang-2011-12-12_DE_2019-02-04"]["workload"], "mustang-2011-12-12")

    def test_every_option_file_exists(self):
        for run in self.experiments:
            if run["variant_name"] != "easy_bf":
                json.loads((self.folder / run["variant_options"]).read_text())

    def test_table_has_the_settings_of_the_run(self):
        run = self.runs["easy-cr_pd_h06_l0.03_queue_mustang-stress_DE_2019-02-04"]
        self.assertEqual((run["policy"], run["forecast"]), ("EASY-CR", "previous_day"))
        self.assertEqual((run["include_queue_delay"], run["withheld_nodes"]), ("True", ""))

    def test_refuses_to_replace_a_campaign(self):
        with self.assertRaises(FileExistsError):
            prepare_campaign("campaign", [])


if __name__ == "__main__":
    unittest.main()
