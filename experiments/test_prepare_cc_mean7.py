"""Run with PYTHONPATH=intensities venv/bin/python -m unittest discover -s experiments."""

import unittest

import numpy as np
import pandas as pd

from prepare_cc_mean7 import DAYS, SLOTS, interpolate, mean7_history


class Mean7Test(unittest.TestCase):
    def setUp(self):
        self.constant = np.full((DAYS + 7, SLOTS), 12.3456)

    def test_cut_before_interpolating_and_reopen_internal_gap(self):
        samples = pd.DataFrame({"Solar": [1, 0, 1], "Nuclear": [0, 1, 0]}, index=[0, 4, 8])
        frozen = interpolate(samples, 0, 4)
        np.testing.assert_array_equal(frozen, [210000] * 4)
        self.assertLess(interpolate(samples, 0, 8)[3], frozen[3])
        samples.loc[4:] = [[1, 0], [0, 1]]
        np.testing.assert_array_equal(interpolate(samples, 0, 4), frozen)
        samples.loc[3] = [0, 1]
        self.assertEqual(interpolate(samples.sort_index(), 0, 4)[-1], 51000)

    def test_no_observation_before_issue(self):
        with self.assertRaises(ValueError):
            interpolate(pd.DataFrame({"Solar": [1]}, index=[4]), 0, 4)

    def test_constant_and_tied_peak(self):
        values = mean7_history(self.constant)
        np.testing.assert_array_equal(values, self.constant[:DAYS])
        self.constant[0, :25] += 2
        self.constant[1, 24] += 1
        self.constant[2, :24] += 1
        peak = mean7_history(self.constant)[0]
        np.testing.assert_array_equal(np.argsort(-peak, kind="stable")[:24], np.arange(24))

    def test_first_day_drain_and_last_issue_on_linear_trend(self):
        days = np.arange(-7, DAYS) + 10
        history = np.repeat(days[:, None], SLOTS, axis=1)
        self.assertEqual(mean7_history(history).shape, (DAYS, SLOTS))
        np.testing.assert_array_equal(mean7_history(history)[:, 0], np.arange(DAYS) + 6)

    def test_one_spike_affects_exactly_next_seven_issues_at_same_slot(self):
        values = np.zeros_like(self.constant)
        values[7 + 2, 95] = 70
        expected = np.zeros((DAYS, SLOTS))
        expected[3:10, 95] = 10
        np.testing.assert_array_equal(mean7_history(values), expected)

    def test_future_cannot_change_any_row_available_to_previous_day(self):
        for issue in (0, 1, 27, 36, 47):
            altered = self.constant.copy()
            altered[7 + issue:] = np.arange(SLOTS) + 90
            np.testing.assert_array_equal(mean7_history(altered)[:issue + 1],
                                          mean7_history(self.constant)[:issue + 1])

    def test_missing_history_or_sample(self):
        with self.assertRaises(ValueError):
            mean7_history(self.constant[1:])
        self.constant[0, -1] = np.nan
        with self.assertRaises(ValueError):
            mean7_history(self.constant)


if __name__ == "__main__":
    unittest.main()
