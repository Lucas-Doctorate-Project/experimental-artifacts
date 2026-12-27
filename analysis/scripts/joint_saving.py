"""How much of the carbon saving and of the water saving a single schedule can keep.

The best schedule for carbon and the best one for water are not the same, and a
machine runs only one. Each schedule keeps a fraction of the available saving of
carbon and a fraction of that of water. The joint share is the largest value
that both fractions can reach together:

    joint share = max over schedules of min(carbon saving / available carbon saving,
                                            water saving / available water saving)

It gives both signals the same weight. That is a choice, the solution of Kalai
and Smorodinsky (1975), and it says nothing about how many liters are worth a
kilogram of CO2.

Example: two jobs of 1 h can run in two hours of intensities (4 g, 8 L) and
(8 g, 4 L) per kWh, and EASY runs both at (10 g, 10 L). On two nodes, the best
schedule for carbon saves 60% and 20%, and the best for water 20% and 60%. One
job in each hour saves 40% of both, so the joint share is 67%. On one node there
is no other choice, and the share is 100% of a smaller saving. A share must
always come with the savings it is a share of.

This module has the two ways to compute it. joint_saving_tables.py applies them
to the windows and the workloads.

- With pauses, from the linear program of capacity_lp.py (share_with_pauses).
- Without pauses and without contention, each job picks one start
  (share_without_pauses).
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog, minimize_scalar

import capacity_lp as cl

SHARE_TOLERANCE = 1e-4
WEIGHT_STEP = 1e-4


@dataclass(frozen=True)
class JointSaving:
    """Savings as fractions of the baseline footprint, carbon first and water second."""

    available: np.ndarray  # each with its own best schedule
    joint: np.ndarray  # both with the schedule of the joint share
    share: float  # NaN when one of the signals has nothing to save
    share_limit: float  # no schedule goes above it


# --- With pauses --------------------------------------------------------------


def share_with_pauses(lp: cl.CapacityLP, carbon: np.ndarray, water: np.ndarray, share_machine: bool) -> JointSaving:
    """The joint share in the hourly model, with or without the limit of nodes. The signals have one value per hour."""
    signals = [carbon[: lp.slots], water[: lp.slots]]
    best = [cl.solve_busy_profile(lp, signal, share_machine=share_machine) for signal in signals]
    available = np.array([compute_saving(lp, busy, signal) for busy, signal in zip(best, signals, strict=True)])
    if has_nothing_to_share(available):
        return JointSaving(available, np.full(2, np.nan), np.nan, np.nan)
    busy, share_limit = solve_joint_profile(lp, signals, available, share_machine)
    joint = np.array([compute_saving(lp, busy, signal) for signal in signals])
    share = float((joint / available).min())
    if abs(share - share_limit) > SHARE_TOLERANCE:
        raise RuntimeError(f"the LP reports a share of {share_limit} and its schedule reaches {share}")
    return JointSaving(available, joint, share, share_limit)


def solve_joint_profile(
    lp: cl.CapacityLP, signals: list[np.ndarray], available: np.ndarray, share_machine: bool
) -> tuple[np.ndarray, float]:
    """Node-seconds per slot of the schedule with the largest joint share, and that share.

    The program of capacity_lp.py gains one variable, the work that the share is worth in carbon, and one row
    per signal: saving >= share x available saving. Work is in units of the mean work of a slot, so that every
    coefficient is near one. The solver drops coefficients near 1e-10, as in a signal divided by the total
    footprint, and may call a program with very large ones infeasible.
    """
    unit = lp.easy_busy.mean()
    work = lp.easy_busy.sum() / unit
    saving_rows = [
        np.append(relate_to_easy(lp, signal)[lp.slot_of_variable], saving / available[0])
        for signal, saving in zip(signals, available, strict=True)
    ]
    machine = [append_empty_column(lp.machine_matrix)] if share_machine else []
    capacity = lp.free_capacity / unit if share_machine else np.empty(0)
    objective = np.zeros(len(lp.width) + 1)
    objective[-1] = -1
    result = linprog(
        objective,
        A_ub=sp.vstack([*machine, sp.csr_matrix(np.array(saving_rows))]),
        b_ub=np.concatenate([capacity, [work, work]]),
        A_eq=append_empty_column(lp.work_matrix),
        b_eq=lp.work / unit,
        bounds=np.column_stack([np.zeros(len(lp.width) + 1), np.append(lp.width / unit, np.inf)]),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"the LP failed: {result.message}")
    return lp.machine_matrix @ result.x[:-1] * unit, float(result.x[-1] / work / available[0])


def relate_to_easy(lp: cl.CapacityLP, signal: np.ndarray) -> np.ndarray:
    """The signal divided by the mean intensity that the jobs pay under EASY."""
    return signal / cl.compute_mean_intensity(lp.easy_busy, signal)


def append_empty_column(matrix: sp.csr_matrix) -> sp.csr_matrix:
    return sp.hstack([matrix, sp.csr_matrix((matrix.shape[0], 1))]).tocsr()


def compute_saving(lp: cl.CapacityLP, busy: np.ndarray, signal: np.ndarray) -> float:
    return 1 - cl.compute_mean_intensity(busy, relate_to_easy(lp, signal))


# --- Without pauses and without contention ------------------------------------


def share_without_pauses(gains: np.ndarray) -> JointSaving:
    """The joint share when each job picks one start and jobs do not compete for nodes.

    gains[signal, job, start] is what a start saves, as a fraction of the baseline footprint of all jobs
    (measure_gains). The share is that of a schedule that exists, and share_limit says how much better another
    one could be.

    Every schedule that is best for some weighted sum of the two savings is easy to find, because each job
    chooses alone. The limit is the smallest value of that best sum over the weights, the dual of the problem.
    """
    available = gains.max(axis=2).sum(axis=1)
    if has_nothing_to_share(available):
        return JointSaving(available, np.full(2, np.nan), np.nan, np.nan)
    kept = gains / available[:, None, None]
    dual = minimize_scalar(
        lambda weight: weigh(kept, weight).max(axis=1).sum(), bounds=(0, 1), method="bounded", options={"xatol": 1e-6}
    )
    savings = mix_neighbor_schedules(kept, dual.x)
    share = savings.min(axis=0).max()
    joint = savings[:, savings.min(axis=0).argmax()] * available
    return JointSaving(available, joint, float(share), float(dual.fun))


def mix_neighbor_schedules(kept: np.ndarray, weight: float) -> np.ndarray:
    """The carbon and water savings of schedules between the best one for a bit more carbon and for a bit more water.

    Column k takes the first k jobs from the second schedule and the others from the first. Near the weight of the
    dual the two are almost tied, so one of the columns has about the same share of both savings.
    """
    more_carbon, more_water = (
        read_starts(kept, pick_starts(kept, min(max(neighbor, 0), 1)))
        for neighbor in (weight + WEIGHT_STEP, weight - WEIGHT_STEP)
    )
    changes = np.cumsum(more_water - more_carbon, axis=1)
    return more_carbon.sum(axis=1)[:, None] + np.concatenate([np.zeros((2, 1)), changes], axis=1)


def pick_starts(kept: np.ndarray, weight: float) -> np.ndarray:
    """The best start of each job when carbon has this weight and water the rest."""
    return weigh(kept, weight).argmax(axis=1)


def read_starts(gains: np.ndarray, start: np.ndarray) -> np.ndarray:
    """gains[signal, job] of one start for each job."""
    return gains[:, np.arange(len(start)), start]


def weigh(kept: np.ndarray, weight: float) -> np.ndarray:
    return weight * kept[0] + (1 - weight) * kept[1]


def measure_gains(mean_by_start: np.ndarray, node_seconds: np.ndarray) -> np.ndarray:
    """What each start of each job saves in one signal, as a fraction of running every job at its first start.

    mean_by_start[job, start] is the mean intensity of the job when it starts there.
    """
    baseline = node_seconds @ mean_by_start[:, 0]
    return node_seconds[:, None] * (mean_by_start[:, :1] - mean_by_start) / baseline


# --- Both ---------------------------------------------------------------------


def has_nothing_to_share(available: np.ndarray) -> bool:
    return 100 * available.min() <= cl.SMALLEST_SAVING_PCT


def predict_share(correlation: float) -> float:
    """The joint share expected from the correlation of the two signals alone, sqrt((1 + correlation) / 2).

    It would be exact if the available saving were proportional to the deviation of the signal. Unrelated signals
    give 0.71, which helps to read a share.
    """
    return float(np.sqrt((1 + correlation) / 2))
