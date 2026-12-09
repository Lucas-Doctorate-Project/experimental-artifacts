"""Tests for footprint_scales. Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

The unit tests use a 3-day hourly signal and two jobs. The regression test
compares two runs of the October campaign with the split the thesis notes made
on 2026-10-19, and is skipped where those outputs are absent.
"""

import unittest

import numpy as np
import pandas as pd

import footprint_scales as fs
import helpers

HOUR = 3600.0
MACHINE = {"nodes": 20, "idle_w": 100.0, "busy_w": 300.0}
TOTAL_KEYS = {"carbon": "carbon_g", "water": "water_l"}


def make_daily_signal(days: int = 3) -> dict:
    """Hourly carbon intensity: dirtiest at midnight, cleanest at noon, rising slowly over the days."""
    hours = np.arange(24 * days)
    values = 300 + 100 * np.cos(2 * np.pi * hours / 24) + 20 * hours / 24
    return helpers.build_step_signal(hours * HOUR, values)


def make_jobs(rows: list[tuple]) -> pd.DataFrame:
    """A job table like helpers.load_jobs, from (job_id, nodes, runtime_h, start_h)."""
    columns = ["job_id", "requested_number_of_resources", "runtime_h", "start_h"]
    jobs = pd.DataFrame(rows, columns=columns)
    return jobs.assign(
        execution_time=jobs.runtime_h * HOUR,
        starting_time=jobs.start_h * HOUR,
        finish_time=(jobs.start_h + jobs.runtime_h) * HOUR,
    )


class MovingAverageTest(unittest.TestCase):
    def test_window_is_cut_at_the_trace_edges(self):
        average = fs.compute_centered_moving_average(np.array([1.0, 5.0, 2.0, 8.0, 3.0]), 2)

        np.testing.assert_allclose(average, [3.0, 8 / 3, 5.0, 13 / 3, 5.5])


class SplitTest(unittest.TestCase):
    def test_parts_add_up_to_the_signal(self):
        signal = make_daily_signal()
        parts = fs.split_signal_by_time_scale(signal, long_average_days=2)

        np.testing.assert_allclose(sum(part["values"] for part in parts.values()), signal["values"])
        np.testing.assert_allclose(sum(part["prefix"] for part in parts.values()), signal["prefix"])

    def test_constant_signal_has_only_the_long_part(self):
        flat = helpers.build_step_signal(np.arange(72) * HOUR, np.full(72, 7.0))
        parts = fs.split_signal_by_time_scale(flat)

        np.testing.assert_allclose(parts["weeks"]["values"], 7.0)
        np.testing.assert_allclose(parts["days"]["values"], 0.0, atol=1e-12)
        np.testing.assert_allclose(parts["intraday"]["values"], 0.0, atol=1e-12)


class SavingTest(unittest.TestCase):
    def test_savings_add_up_to_the_total_saving(self):
        # A moves from midnight, the dirtiest hour, to 10 h, near the cleanest. B stays.
        easy = make_jobs([("A", 10, 2.0, 0.0), ("B", 4, 3.0, 30.0)])
        policy = make_jobs([("A", 10, 2.0, 10.0), ("B", 4, 3.0, 30.0)])
        signal = make_daily_signal()
        horizon = 72 * HOUR
        easy_total = helpers.physical_totals(easy, MACHINE, {"carbon": signal}, horizon)["carbon_g"]
        policy_total = helpers.physical_totals(policy, MACHINE, {"carbon": signal}, horizon)["carbon_g"]
        total_saving = 100 * (1 - policy_total / easy_total)

        saving = fs.compute_saving_by_scale(
            easy, policy, MACHINE, fs.split_signal_by_time_scale(signal), easy_total
        )

        self.assertGreater(total_saving, 0)
        self.assertAlmostEqual(sum(saving.values()), total_saving)


# Change per scale in pp of Batsim's EASY footprint, negative a reduction, from the
# 2026-10-19 split (decomposicao-campanha-7d.csv of the thesis notes).
OCTOBER_SPLIT = [
    {
        "easy": "easy_bf_mustang_slack_DE_2019-02-04",
        "policy": "green_window_scheduling_carbon_21600_mustang_slack_DE_2019-02-04",
        "trace": "../intensities/traces/DE_2019-02-04.csv",
        "signal": "carbon",
        "change_pp": {
            "weeks": 0.00816893101859981,
            "days": -0.5580767138692925,
            "intraday": -0.24524573733874674,
        },
    },
    {
        "easy": "easy_bf_mustang_stress_FR_2018-03-12",
        "policy": "green_window_scheduling_water_86400_mustang_stress_FR_2018-03-12",
        "trace": "../intensities/traces/FR_2018-03-12.csv",
        "signal": "water",
        "change_pp": {
            "weeks": 0.7202897770201346,
            "days": -0.030610753500651917,
            "intraday": -0.10122960297289553,
        },
    },
]
OCTOBER_GROUP = "original"
OCTOBER_HORIZON = 37 * 86400


def read_batsim_total(name: str, signal: str) -> float:
    """The footprint Batsim exported for a run, which accounts idle nodes up to the end of the trace."""
    schedule = pd.read_csv(helpers.ROOT / "analysis/outputs" / OCTOBER_GROUP / name / "out_schedule.csv")
    return float(schedule[f"total_{signal}_footprint"].iloc[0])


class OctoberRegressionTest(unittest.TestCase):
    def test_matches_the_october_split(self):
        machine = helpers.platform("../workloads/platforms/mustang.xml")
        for case in OCTOBER_SPLIT:
            with self.subTest(policy=case["policy"]):
                if not (helpers.ROOT / "analysis/outputs" / OCTOBER_GROUP / case["policy"]).exists():
                    self.skipTest("the October campaign outputs are not on this machine")
                easy = helpers.load_jobs(OCTOBER_GROUP, case["easy"], machine["nodes"])
                policy = helpers.load_jobs(OCTOBER_GROUP, case["policy"], machine["nodes"])
                signal = helpers.load_signals(case["trace"])[case["signal"]]
                totals = helpers.physical_totals(easy, machine, {case["signal"]: signal}, OCTOBER_HORIZON)
                easy_total = totals[TOTAL_KEYS[case["signal"]]]

                saving = fs.compute_saving_by_scale(
                    easy, policy, machine, fs.split_signal_by_time_scale(signal), easy_total
                )

                # October reported a change over Batsim's EASY total; here a saving over the 37-day total.
                to_october_pp = -easy_total / read_batsim_total(case["easy"], case["signal"])
                for scale, expected in case["change_pp"].items():
                    self.assertAlmostEqual(saving[scale] * to_october_pp, expected, places=9)


if __name__ == "__main__":
    unittest.main()
