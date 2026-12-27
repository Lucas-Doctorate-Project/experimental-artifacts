"""Tests for extra_node, on the example of its docstring."""

import unittest

import numpy as np

import aggregate_saving as agg
import extra_node as node
from toy_schedules import make_jobs

EASY = make_jobs([("A", 1, 1, 0, 0), ("B", 1, 1, 0, 1)])
INTENSITY = np.array([500.0, 500, 0, 500])
YEAR = node.WINDOWS_PER_YEAR


def measure_moved(extra_nodes: int) -> float:
    options = [agg.build_work_limits(EASY, 1 + extra, 2, "starting_time") for extra in (0, extra_nodes)]
    return node.measure_cleaner_hours(*options, INTENSITY, delay_h=1)


class ExtraNodeTest(unittest.TestCase):
    def test_second_node_moves_half_an_hour_of_work(self):
        self.assertAlmostEqual(measure_moved(1), 0.5 * 500)

    def test_pays_off_only_with_a_low_idle_power(self):
        for idle_w, avoided_g, idle_g in ((10, 77.5, 15), (160, 40, 240)):
            row = node.describe_node(measure_moved(1), INTENSITY.sum(), busy_w=320, idle_w=idle_w)
            self.assertAlmostEqual(row["avoided_kg_per_year"], avoided_g / 1000 * YEAR)
            self.assertAlmostEqual(row["idle_kg_per_year"], idle_g / 1000 * YEAR)
            self.assertAlmostEqual(row["net_kg_per_year"], (avoided_g - idle_g) / 1000 * YEAR)

    def test_nothing_is_left_at_the_break_even_power(self):
        moved = measure_moved(1)
        break_even = node.describe_node(moved, INTENSITY.sum(), 320, 10)["break_even_idle_w"]
        self.assertAlmostEqual(node.describe_node(moved, INTENSITY.sum(), 320, break_even)["net_kg_per_year"], 0)

    def test_more_nodes_never_give_more_than_the_first(self):
        self.assertLessEqual(measure_moved(4) / 4, measure_moved(1) + 1e-9)


if __name__ == "__main__":
    unittest.main()
