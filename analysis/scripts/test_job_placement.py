"""Tests for job_placement, on signals of a few instants.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import unittest

import numpy as np

import job_placement as jp


class DeferrableTest(unittest.TestCase):
    INTENSITY = np.array([10, 10, 2, 10, 10, 2, 10, 10], dtype=float)

    def place(self, arrivals: list[int], length: int, slack: int) -> tuple[list[float], list[float]]:
        at_arrival, best = jp.find_best_deferrable_placement(self.INTENSITY, np.array(arrivals), length, slack)
        return at_arrival.tolist(), best.tolist()

    def test_waits_for_the_cleanest_block(self):
        # Started at instant 1 or 2, the job runs in one 10 and one 2.
        self.assertEqual(self.place([0], length=2, slack=3), ([10], [6]))

    def test_does_not_wait_beyond_its_slack(self):
        self.assertEqual(self.place([0], length=1, slack=1), ([10], [10]))

    def test_places_each_arrival_on_its_own(self):
        self.assertEqual(self.place([0, 2, 3], length=1, slack=1), ([10, 2, 10], [10, 2, 10]))


class InterruptibleTest(unittest.TestCase):
    """The example of the module, a job of 2 instants that may wait 2."""

    INTENSITY = np.array([10, 4, 10, 4], dtype=float)
    ARRIVAL = np.array([0])

    def test_without_a_pause_there_is_nothing_to_save(self):
        at_arrival, best = jp.find_best_deferrable_placement(self.INTENSITY, self.ARRIVAL, length=2, slack=2)

        self.assertEqual((at_arrival[0], best[0]), (7, 7))

    def test_a_pause_skips_the_dirty_instants(self):
        at_arrival, best = jp.find_best_interruptible_placement(self.INTENSITY, self.ARRIVAL, length=2, slack=2)

        self.assertEqual((at_arrival[0], best[0]), (7, 4))


if __name__ == "__main__":
    unittest.main()
