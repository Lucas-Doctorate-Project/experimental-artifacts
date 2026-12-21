import unittest

import numpy as np
import pandas as pd

from cc_mean7_sensitivity import compare_forecasts, reverse_pairs


class SensitivityTest(unittest.TestCase):
    def test_weekly_pattern_and_causal_history(self):
        days = np.ones((77, 96))
        for d, profile in enumerate(days):
            start = (d % 7) * 10
            profile[start:start + 24] += d + 1
        result = {r["forecast"]: r for r in compare_forecasts(days)}
        for name in ("previous_week", "mean_7_same_weekdays"):
            self.assertEqual(result[name]["quartile_hit_pct"], 100)
            self.assertLess(result[name]["predicted_premium_pct"], result[name]["realized_premium_pct"])
        self.assertLess(result["mean_7_days"]["quartile_hit_pct"], 100)
        with self.assertRaises(ValueError):
            list(compare_forecasts(days[1:]))

    def test_reverse_keeps_sign_and_refuses_extrapolation(self):
        rows = []
        for mode, delays in (("mean_7_days", [1, 4, 6]), ("previous_day", [.5, 2, 7])):
            for n, h in zip([50, 100, 200], delays):
                rows.append(dict(zone="PL", window="a", workload="b", name=mode + str(n), forecast=mode,
                                 withheld_nodes=n, delta_wrt_h=h, saving_pct=h + (mode == "mean_7_days"),
                                 saving_weeks_pct=0, saving_days_pct=0, saving_intraday_pct=h))
        result = list(reverse_pairs(pd.DataFrame(rows)))
        self.assertEqual([r["supported"] for r in result], [False, True, False])
        self.assertEqual(result[1]["m7_minus_pd_saving_pct"], 1)
        self.assertEqual(result[1]["m7_minus_pd_saving_intraday_pct"], 0)
