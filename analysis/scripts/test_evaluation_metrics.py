"""Tests for the tables of evaluation_metrics, on a metrics table written by hand.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

One case and signal with two curves, listed out of order: EASY-CR at 6, 12
and 24 h, at (2 h, 1.0%), (5 h, 1.6%) and (11 h, 1.9%), and CATS at 6 h,
at (1 h, 0.8%).
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation_metrics as em
import footprint_scales as fs
import frontier_metrics as fm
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

        run = pd.Series(
            {"policy": "EASY-CC", "forecast": "previous_day", "score_idle_watts": "", "dirty_fraction": "0.5"}
        )
        self.assertEqual(em.name_policy_curve(run), "EASY-CC previous_day q 0.5")

        run = pd.Series({"policy": "CATS", "forecast": "previous_day", "score_idle_watts": "", "score_signal": "water"})
        self.assertEqual(em.name_policy_curve(run), "CATS previous_day water")

        run = pd.Series({"policy": "EASY-CR", "forecast": "known_future", "score_idle_watts": "10",
                         "delay_price": "9.17", "delay_price_lambda": "0.1", "price_queue_delay": "true"})
        self.assertEqual(em.name_policy_curve(run), "EASY-CR known_future idle 10 W delay price queue price")

        run = run.drop(["price_queue_delay"])
        self.assertEqual(em.name_policy_curve(run), "EASY-CR known_future idle 10 W delay price")

        run["delay_price_sigma"] = "past"
        self.assertEqual(em.name_policy_curve(run), "EASY-CR known_future idle 10 W delay price past sigma")
        run["delay_price_sigma"] = "window"
        self.assertEqual(em.name_policy_curve(run), "EASY-CR known_future idle 10 W delay price")


def write_campaign(experiments: Path, name: str, runs: dict[str, str]) -> Path:
    """A campaign TOML and its runs.csv, one run per name and policy, all in one workload and window."""
    (experiments / "options" / name).mkdir(parents=True)
    rows = [f"{run},{policy},mustang-slack,DE,2019-02-04" for run, policy in runs.items()]
    (experiments / "options" / name / "runs.csv").write_text(
        "name,policy,workload,zone,window,forecast,delay_limit_s,score_idle_watts\n"
        + "".join(f"{row},,,\n" for row in rows)
    )
    blocks = [f'[[experiment]]\nname = "{run}"\nworkload = "w"\nplatform = "p"\nenvironmental_trace = "t"\n'
                        for run in runs]
    (experiments / f"{name}.toml").write_text("\n".join(blocks))
    return experiments / f"{name}.toml"


class IncrementTest(unittest.TestCase):
    def test_pairs_the_increment_runs_with_the_easy_run_of_the_campaign(self):
        with tempfile.TemporaryDirectory() as folder:
            base = write_campaign(Path(folder), "base", {"easy": "EASY", "cr": "EASY-CR"})
            increment = write_campaign(Path(folder), "base-m1", {"m1": "EASY-CR"})
            runs = em.locate_policy_runs(base, Path("out/base"), [(increment, Path("out/m1"))])
        self.assertEqual(list(runs.name), ["cr", "m1"])
        self.assertEqual(list(runs.folder), [Path("out/base/cr"), Path("out/m1/m1")])
        self.assertEqual(list(runs.easy_folder), [Path("out/base/easy"), Path("out/base/easy")])

    def test_refuses_a_run_the_campaign_already_has(self):
        with tempfile.TemporaryDirectory() as folder:
            base = write_campaign(Path(folder), "base", {"easy": "EASY", "cr": "EASY-CR"})
            increment = write_campaign(Path(folder), "base-m1", {"cr": "EASY-CR"})
            with self.assertRaises(ValueError):
                em.locate_policy_runs(base, Path("out/base"), [(increment, Path("out/m1"))])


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


class OfflineCurveTest(unittest.TestCase):
    """Context job X at 0 h and replay job A at 1 h, 1 node each for 1 h, on MACHINE over 37 days.

    Carbon is clean from 3 h to 5 h and water from 6 h to 8 h of every day, and
    the rest is dirty, so A gains by moving to 3 h in carbon but only to 6 h in water.
    """

    def build_daily_signal(self, clean_from_h: int) -> dict:
        hours = np.arange(37 * 24 * 4) / 4 % 24
        clean = (hours >= clean_from_h) & (hours < clean_from_h + 2)
        return helpers.build_step_signal(np.arange(37 * 96) * 900.0, np.where(clean, 4.0, 10.0))

    def measure(self) -> pd.DataFrame:
        easy = pd.DataFrame(
            {
                "job_id": ["ctx_X", "A"],
                "requested_number_of_resources": 1,
                "submission_time": 0.0,
                "starting_time": [0.0, HOUR],
                "execution_time": HOUR,
                "waiting_time": [0.0, HOUR],
                "is_context": [True, False],
            }
        )
        easy["finish_time"] = easy.starting_time + easy.execution_time
        signals = {
            name: {
                "signal": signal,
                "parts": fs.split_signal_by_time_scale(signal),
                "hourly": fm.average_signal_by_hour(signal),
            }
            for name, signal in {"carbon": self.build_daily_signal(3), "water": self.build_daily_signal(6)}.items()
        }
        first = pd.Series(
            {"workload": "w", "zone": "DE", "window": "2019-02-04", "facility": "grid", "easy_name": "easy_w"}
        )
        return pd.DataFrame(em.measure_offline(first, easy, MACHINE, signals, None))

    def test_each_signal_gets_the_offline_curve_at_every_budget_shifted_on_that_signal(self):
        rows = self.measure().set_index(["signal", "delay_limit_h"])

        self.assertEqual(set(rows.curve), {"offline"})
        self.assertEqual(rows.loc["carbon"].index.tolist(), [3.0, 6.0, 12.0, 24.0])
        self.assertEqual(rows.loc[("carbon", 3.0), "name"], "offline_03h_easy_w")
        # A waits 2 h more to start at 3 h in carbon at any budget, and in water only from the 6 h budget (start at 6 h).
        self.assertAlmostEqual(rows.loc[("carbon", 3.0), "delta_wrt_h"], 2.0)
        self.assertEqual(rows.loc[("water", 3.0), "delta_wrt_h"], 0.0)
        self.assertAlmostEqual(rows.loc[("water", 6.0), "delta_wrt_h"], 5.0)
        self.assertTrue((rows.saving_pct[[("carbon", 3.0), ("water", 6.0)]] > 0).all())
        self.assertTrue(rows.hold_h.isna().all())

    def test_context_jobs_stay_where_easy_ran_them(self):
        self.assertEqual(self.measure().context_moved_area_share.max(), 0.0)


if __name__ == "__main__":
    unittest.main()
