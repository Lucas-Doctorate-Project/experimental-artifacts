"""Tests of window_signals.py on the committed traces."""

import unittest

import window_signals
from window_signals import (
    DAY, average_last_days, build_previous_day_history, build_seven_day_history, check_regional_values,
    read_days_before, read_past_hourly_means, read_signals, read_windows,
)  # fmt: skip

WINDOW = read_windows()[0]


class WindowSignalsTest(unittest.TestCase):
    def test_history_adds_one_day_to_the_window(self):
        history = build_previous_day_history(WINDOW)
        window = read_signals(window_signals.INTENSITIES / WINDOW["file"])
        for signal in window_signals.SIGNALS:
            self.assertEqual(min(history[signal]), -window_signals.DAY)
            self.assertEqual({t: value for t, value in history[signal].items() if t >= 0}, window[signal])

    def test_past_means_read_nothing_of_the_window(self):
        past = read_days_before(WINDOW, "carbon", window_signals.PAST_DAYS)
        self.assertEqual((min(past), max(past)), (-28 * window_signals.DAY, -window_signals.STEP))
        self.assertEqual(read_past_hourly_means(WINDOW, "carbon").size, 28 * 24)

    def test_seven_day_mean_averages_the_same_slot(self):
        values = {day * DAY + slot: str(day + slot) for day in range(8) for slot in (0, 900)}
        self.assertEqual(
            average_last_days(values),
            {6 * DAY: "3.000000", 6 * DAY + 900: "903.000000", 7 * DAY: "4.000000", 7 * DAY + 900: "904.000000"},
        )

    def test_seven_day_history_starts_one_day_before_the_window(self):
        history, previous_day = build_seven_day_history(WINDOW), build_previous_day_history(WINDOW)
        for signal in window_signals.SIGNALS:
            self.assertEqual(list(history[signal]), list(previous_day[signal]))

    def test_refuses_a_window_that_differs_from_the_region(self):
        with self.assertRaises(ValueError):
            check_regional_values(WINDOW, "carbon", {0: "-1"})


if __name__ == "__main__":
    unittest.main()
