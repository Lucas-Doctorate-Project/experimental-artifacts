"""Tests for joint_saving, on schedules small enough to check by hand."""

import unittest
from itertools import product

import numpy as np

import capacity_lp as cl
import joint_saving as js
from toy_schedules import make_jobs

# The example of the module docstring. EASY runs A and B in hours 0 and 1 on one node, or both in hour 0 on two.
CARBON = np.array([10.0, 10, 4, 8])
WATER = np.array([10.0, 10, 8, 4])
RNG = np.random.default_rng(7)


def share_two_jobs(nodes: int, carbon: np.ndarray = CARBON, water: np.ndarray = WATER) -> js.JointSaving:
    easy = make_jobs([("A", 1, 1, 0, 0), ("B", 1, 1, 0, 1)])
    lp = cl.build_capacity_lp(easy, nodes, 3, "submission_time")
    return js.share_with_pauses(lp, pad(carbon), pad(water), share_machine=True)


def pad(signal: np.ndarray) -> np.ndarray:
    """The signal with dirty hours after its end, so that no work goes there."""
    return np.append(signal, [100.0, 100.0])


def share_starts(carbon: np.ndarray, water: np.ndarray, jobs: int = 200, starts: int = 4) -> js.JointSaving:
    """Jobs of one hour and one node, all submitted at hour 0."""
    gains = [js.measure_gains(np.tile(signal[:starts], (jobs, 1)), np.ones(jobs)) for signal in (carbon, water)]
    return js.share_without_pauses(np.array(gains))


class ExampleTest(unittest.TestCase):
    def test_two_nodes_keep_two_thirds_of_both(self):
        result = share_two_jobs(nodes=2)
        np.testing.assert_allclose(result.available, [0.6, 0.6])
        np.testing.assert_allclose(result.joint, [0.4, 0.4])
        self.assertAlmostEqual(result.share, 2 / 3)

    def test_one_node_keeps_all_of_a_smaller_saving(self):
        result = share_two_jobs(nodes=1)
        np.testing.assert_allclose(result.available, [0.4, 0.4])
        self.assertAlmostEqual(result.share, 1)

    def test_starts_without_contention_give_the_same_share(self):
        result = share_starts(CARBON[1:], WATER[1:], starts=3)
        self.assertAlmostEqual(result.share, 2 / 3, places=2)
        self.assertGreaterEqual(result.share_limit + 1e-9, result.share)


class ShareTest(unittest.TestCase):
    """Properties that hold for any pair of signals, checked in both computations."""

    def shares(self, carbon: np.ndarray, water: np.ndarray) -> list[float]:
        return [share_two_jobs(2, carbon, water).share, share_starts(carbon, water).share]

    def test_equal_signals_keep_everything(self):
        np.testing.assert_allclose(self.shares(CARBON, CARBON), 1)

    def test_opposite_signals_keep_nothing(self):
        """EASY already pays the middle intensity, and what one signal gains the other loses."""
        signal = np.array([5.0, 5, 1, 9])
        np.testing.assert_allclose(self.shares(signal, 10 - signal), 0, atol=1e-6)

    def test_swapping_the_signals_changes_nothing(self):
        np.testing.assert_allclose(self.shares(CARBON, WATER), self.shares(WATER, CARBON), atol=1e-6)

    def test_scaling_or_shifting_a_signal_changes_nothing(self):
        np.testing.assert_allclose(self.shares(3 * CARBON + 20, WATER), self.shares(CARBON, WATER), atol=1e-6)

    def test_nothing_to_save_gives_no_share(self):
        self.assertTrue(np.isnan(self.shares(CARBON, np.full(4, 5.0))).all())


class RandomScheduleTest(unittest.TestCase):
    def test_limit_holds_for_every_schedule(self):
        """All 243 schedules of 5 jobs with 3 starts. The one found is among them, and none is above the limit."""
        for _ in range(100):
            means, nodes = RNG.uniform(1, 10, size=(2, 5, 3)), RNG.uniform(1, 5, size=5)
            means[:, :, 0] = 10  # so that both signals have something to save
            gains = np.array([js.measure_gains(signal, nodes) for signal in means])
            result = js.share_without_pauses(gains)
            shares = [self.share_of(gains, starts, result.available) for starts in product(range(3), repeat=5)]
            self.assertLessEqual(result.share, max(shares) + 1e-9)
            self.assertLessEqual(max(shares), result.share_limit + 1e-6)

    def test_many_jobs_reach_the_limit(self):
        means, nodes = RNG.uniform(1, 10, size=(2, 2000, 25)), RNG.uniform(1, 5, size=2000)
        result = js.share_without_pauses(np.array([js.measure_gains(signal, nodes) for signal in means]))
        self.assertAlmostEqual(result.share, result.share_limit, places=3)

    def share_of(self, gains: np.ndarray, starts: tuple[int, ...], available: np.ndarray) -> float:
        return (js.read_starts(gains, np.array(starts)).sum(axis=1) / available).min()


if __name__ == "__main__":
    unittest.main()
