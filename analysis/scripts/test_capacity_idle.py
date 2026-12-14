"""Tests for capacity_idle, on a 2-node machine over 12 hours.

Run from the repository root with::

    python -m unittest discover -s analysis/scripts -v
"""

import unittest

import numpy as np
import pandas as pd

import capacity_idle as ci

HOUR = 3600.0


def mark_hours(blocks: list[tuple[float, float, float]]) -> list[int]:
    """The hours of [0, 12) h with a block in force, from (issued_h, begin_h, end_h) rows."""
    table = pd.DataFrame(blocks, columns=["issued", "begin", "end"]) * HOUR
    inside = ci.mark_blocks_in_force(table, 12 * HOUR)
    return sorted({int(step * ci.STEP_SECONDS // HOUR) for step in np.flatnonzero(inside)})


class BlocksInForceTest(unittest.TestCase):
    def test_a_new_plan_ends_the_blocks_of_the_previous_one(self):
        # The plan of 9 h drops [8, 10) h, so only its first hour was in force.
        self.assertEqual(mark_hours([(0, 8, 10), (9, 11, 12)]), [8, 11])


class IdleTest(unittest.TestCase):
    def test_idle_node_hours_by_part(self):
        # Block [8, 10) h: inside 2 h, before 6 h ([2, 8) h), rest 4 h. One node busy all along, the other 9-10 h.
        inside = ci.mark_blocks_in_force(
            pd.DataFrame({"issued": [0.0], "begin": [8 * HOUR], "end": [10 * HOUR]}), 12 * HOUR
        )
        jobs = pd.DataFrame(
            {
                "requested_number_of_resources": [1, 1],
                "starting_time": [0.0, 9 * HOUR],
                "finish_time": [12 * HOUR, 10 * HOUR],
            }
        )
        parts = ci.split_horizon(inside)

        self.assertEqual([parts[p].sum() * ci.STEP_SECONDS / HOUR for p in ci.PARTS], [2, 6, 4])
        self.assertEqual([ci.compute_idle_node_hours(jobs, 2, parts[p]) for p in ci.PARTS], [1, 6, 4])


if __name__ == "__main__":
    unittest.main()
