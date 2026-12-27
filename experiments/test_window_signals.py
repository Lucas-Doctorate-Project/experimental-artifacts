"""Tests of window_signals.py on the committed traces."""

import unittest

import window_signals
from window_signals import (
    build_previous_day_history, check_regional_values, read_days_before, read_past_hourly_means,
    read_signals, read_windows,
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

    def test_refuses_a_window_that_differs_from_the_region(self):
        with self.assertRaises(ValueError):
            check_regional_values(WINDOW, "carbon", {0: "-1"})


if __name__ == "__main__":
    unittest.main()
