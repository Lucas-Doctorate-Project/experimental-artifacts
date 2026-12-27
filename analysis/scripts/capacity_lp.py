"""Linear program (LP) that spreads the jobs of an EASY schedule over the cleanest hours of a machine.

    variables  x[j, t], the node-seconds job j runs in hour t
    work       the hours of job j add up to its nodes x execution time
    width      in an hour, job j uses at most its own nodes
    machine    in an hour, all jobs together use at most the nodes that the
               context jobs leave free
    objective  minimize the footprint, plus an optional price per hour of delay

A job may run from its submission (or its EASY start) to its EASY finish plus a
maximum lateness. Context jobs keep their EASY start and are not part of the
result.

What the LP allows that a scheduler does not: pausing a job, running it on fewer
nodes for longer, and knowing the whole signal. It also counts time in whole
hours, with the mean intensity of each hour. Its optimum is therefore the best
of this hourly model. It is not a bound on real schedules, which can also gain
from moving a job inside an hour. See analysis/available-saving.md.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

import campaign_inputs as ci

SLOT_SECONDS = 3600
INSTANTS_PER_SLOT = SLOT_SECONDS // ci.INSTANT_SECONDS
# A saving below this, in %, is a rounding error of the solver, and no share of it means anything.
SMALLEST_SAVING_PCT = 1e-6


@dataclass(frozen=True)
class CapacityLP:
    """The constraints for the jobs of one EASY schedule. The signal and the price only change the objective."""

    slot_of_variable: np.ndarray
    work_matrix: sp.csr_matrix  # one row per job, adding up its variables
    machine_matrix: sp.csr_matrix  # one row per slot, adding up the jobs in it
    work: np.ndarray  # node-seconds of each job
    width: np.ndarray  # most node-seconds each variable can take
    free_capacity: np.ndarray  # node-seconds the context jobs leave free in each slot
    easy_busy: np.ndarray  # node-seconds the replay jobs run in each slot under EASY

    @property
    def slots(self) -> int:
        return len(self.free_capacity)


# --- Building the constraints -------------------------------------------------


def build_capacity_lp(easy: pd.DataFrame, machine_nodes: int, max_lateness_h: float, earliest: str) -> CapacityLP:
    """The LP for the replay jobs of an EASY schedule (cats.load).

    earliest is the column of the first moment a job may run at,
    "submission_time" or "starting_time". max_lateness_h counts from its EASY finish.
    """
    replay, context = easy[~easy.is_context], easy[easy.is_context]
    released = replay[earliest].to_numpy()
    deadline = replay.finish_time.to_numpy() + 3600 * max_lateness_h
    nodes = replay.requested_number_of_resources.to_numpy(dtype=float)
    job, slot = list_variables(released, deadline)
    slots = int(slot.max()) + 1
    return CapacityLP(
        slot_of_variable=slot,
        work_matrix=build_sum_matrix(job, len(replay)),
        machine_matrix=build_sum_matrix(slot, slots),
        work=nodes * replay.execution_time.to_numpy(),
        width=nodes[job] * measure_overlap(released[job], deadline[job], slot),
        free_capacity=machine_nodes * SLOT_SECONDS - compute_busy_by_slot(context, slots),
        easy_busy=compute_busy_by_slot(replay, slots),
    )


def list_variables(released: np.ndarray, deadline: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The job and the slot of each variable, one per slot that touches [released, deadline) of each job."""
    first = (released // SLOT_SECONDS).astype(int)
    end = np.ceil(deadline / SLOT_SECONDS).astype(int)
    job = np.repeat(np.arange(len(released)), end - first)
    return job, np.concatenate([np.arange(a, b) for a, b in zip(first, end, strict=True)])


def build_sum_matrix(row: np.ndarray, rows: int) -> sp.csr_matrix:
    """Matrix that adds each variable to its row. Example: build_sum_matrix([0, 0, 1], 2) @ x gives [x0 + x1, x2]."""
    variables = np.arange(len(row))
    return sp.csr_matrix((np.ones(len(row)), (row, variables)), shape=(rows, len(row)))


def measure_overlap(start: np.ndarray, end: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """Seconds of [start, end) that fall in each slot."""
    slot_start = slot * SLOT_SECONDS
    return np.maximum(0.0, np.minimum(end, slot_start + SLOT_SECONDS) - np.maximum(start, slot_start))


def compute_busy_by_slot(jobs: pd.DataFrame, slots: int) -> np.ndarray:
    """Node-seconds a schedule runs in each slot, from the exact start and finish of its jobs."""
    start, finish, nodes = (
        jobs[column].to_numpy(dtype=float)
        for column in ("starting_time", "finish_time", "requested_number_of_resources")
    )
    return np.array([nodes @ measure_overlap(start, finish, slot) for slot in range(slots)])


# --- Solving ------------------------------------------------------------------


def solve_busy_profile(
    lp: CapacityLP, intensity: np.ndarray, price_per_hour: float = 0.0, share_machine: bool = True
) -> np.ndarray:
    """Node-seconds per slot of the cleanest schedule, at a price per hour of delay in the unit of intensity.

    share_machine=False leaves the machine rows out, so jobs do not compete for nodes.
    """
    if len(intensity) < lp.slots:
        raise ValueError(f"the LP needs {lp.slots} hours of intensity and the trace has {len(intensity)}")
    cost = intensity[: lp.slots] + price_per_hour * compute_slot_centers_h(lp.slots)
    result = linprog(
        cost[lp.slot_of_variable],
        A_ub=lp.machine_matrix if share_machine else None,
        b_ub=lp.free_capacity if share_machine else None,
        A_eq=lp.work_matrix,
        b_eq=lp.work,
        bounds=np.column_stack([np.zeros_like(lp.width), lp.width]),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"the LP failed: {result.message}")
    return lp.machine_matrix @ result.x


# --- Reading a schedule of the hourly model -----------------------------------


def average_by_slot(intensity_by_instant: np.ndarray) -> np.ndarray:
    """Mean intensity of each whole hour of a trace."""
    slots = len(intensity_by_instant) // INSTANTS_PER_SLOT
    return intensity_by_instant[: slots * INSTANTS_PER_SLOT].reshape(slots, INSTANTS_PER_SLOT).mean(axis=1)


def compute_slot_centers_h(slots: int) -> np.ndarray:
    return np.arange(slots) + 0.5


def compute_mean_intensity(busy: np.ndarray, intensity: np.ndarray) -> float:
    """Mean intensity of the node-hours of a busy profile, per kWh of compute energy."""
    return float(intensity[: len(busy)] @ busy / busy.sum())


def compute_awrt_change_h(easy_busy: np.ndarray, busy: np.ndarray) -> float:
    """Change in AWRT between two busy profiles of the same jobs, in hours, as the hourly model counts it.

    With each job weighted by its node-hours, AWRT moves with the center of mass
    of the busy profile. Work counts at the center of its hour, so a move inside
    an hour is not seen, and a 15-minute move across two hours counts as 1 h.
    """
    centers = compute_slot_centers_h(len(busy))
    return float(centers @ (busy - easy_busy) / easy_busy.sum())
