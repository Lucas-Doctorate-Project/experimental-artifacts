"""Tests for joint_saving_tables, on the first committed window."""

import unittest

import numpy as np
import pandas as pd

import available_saving
import campaign_inputs as ci
import helpers
import joint_saving_tables as jt

WINDOW = ci.load_windows().iloc[0]
SLACK_H = 6


class WithoutPausesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workloads = ci.load_campaign_workloads(helpers.ROOT / "experiments/ccgrid27.toml")
        shares, tradeoff = jt.measure_window(WINDOW, cls.workloads, SLACK_H)
        cls.shares, cls.tradeoff = pd.DataFrame(shares).set_index("workload"), pd.DataFrame(tradeoff)

    def test_available_saving_is_the_one_of_available_saving_py(self):
        for signal, intensity in ci.load_intensities(WINDOW.environmental_trace, "grid").items():
            rows = pd.DataFrame(available_saving.measure_workloads(intensity, self.workloads))
            rows = rows[rows.slack_h.eq(SLACK_H) & rows["mode"].eq("deferrable") & rows.arrivals.eq("real")]
            expected = rows.set_index("workload").jobs_saving_pct
            pd.testing.assert_series_equal(self.shares[f"available_{signal}_pct"], expected, check_names=False)

    def test_tradeoff_goes_from_the_best_for_water_to_the_best_for_carbon(self):
        for workload, curve in self.tradeoff.groupby("workload"):
            self.assertTrue((np.diff(curve.carbon_saving_pct) >= -1e-9).all())
            self.assertTrue((np.diff(curve.water_saving_pct) <= 1e-9).all())
            self.assertAlmostEqual(curve.water_saving_pct.iloc[0], self.shares.available_water_pct[workload])
            self.assertAlmostEqual(curve.carbon_saving_pct.iloc[-1], self.shares.available_carbon_pct[workload])


if __name__ == "__main__":
    unittest.main()
