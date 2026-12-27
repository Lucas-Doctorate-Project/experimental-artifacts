"""Tests for contention_loss, on two 1-hour jobs.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v

Under EASY, A runs in hour 0 and B in hour 1, on a machine of one node. Hour 2
is clean.
"""

import math
import unittest

import numpy as np

import capacity_lp as cl
import contention_loss as loss
from toy_schedules import make_jobs

EASY = make_jobs([("A", 1, 1, 0, 0), ("B", 1, 1, 0, 1)])
INTENSITY = np.array([10, 10, 0, 10], dtype=float)


def measure(nodes: int, intensity: np.ndarray = INTENSITY, slack_h: float = 2) -> dict:
    return loss.measure_loss(cl.build_capacity_lp(EASY, nodes, slack_h, "starting_time"), intensity)


class LossTest(unittest.TestCase):
    def test_one_node_leaves_room_for_only_one_job_in_the_clean_hour(self):
        row = measure(nodes=1)

        self.assertAlmostEqual(row["saving_without_contention_pct"], 100)
        self.assertAlmostEqual(row["saving_with_contention_pct"], 50)
        self.assertAlmostEqual(row["loss_pp"], 50)
        self.assertAlmostEqual(row["lost_share_pct"], 50)

    def test_enough_nodes_lose_nothing(self):
        self.assertAlmostEqual(measure(nodes=2)["loss_pp"], 0)

    def test_a_job_out_of_reach_of_the_clean_hour_does_not_compete_for_it(self):
        # With 1 h of slack only B reaches hour 2, and it fits.
        row = measure(nodes=1, slack_h=1)

        self.assertAlmostEqual(row["saving_without_contention_pct"], 50)
        self.assertAlmostEqual(row["loss_pp"], 0)

    def test_the_lost_share_is_unknown_when_there_is_nothing_to_save(self):
        self.assertTrue(math.isnan(measure(nodes=1, intensity=np.full(4, 10.0))["lost_share_pct"]))


if __name__ == "__main__":
    unittest.main()
