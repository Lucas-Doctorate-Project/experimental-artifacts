"""How much could be saved if jobs did not compete for nodes, for every intensity window.

The available saving is the largest reduction that some schedule could reach,
for a given workload, signal, slack and machine. This script measures it with
every job alone on the machine.

Each row gives:

- at_arrival, best: mean intensity of the jobs started at their arrival and at
  their best placement, per kWh;
- jobs_saving_pct: 100 x (1 - best / at_arrival), the footprint saved over that
  of the jobs alone. It leaves out idle nodes, which draw the same power with or
  without the shift, so it is larger than the saving_pct of evaluation_metrics.
"""

from itertools import product

import numpy as np

import campaign_inputs as ci
from job_placement import PLACEMENT_FINDERS

LENGTH_HOURS = (0.25, 1, 3, 6, 12, 16, 24)
SLACK_HOURS = (6, 12, 24)  # the delay limits of the policies
EVERY_ARRIVAL = np.arange(ci.ARRIVAL_INSTANTS)


# --- An isolated job ----------------------------------------------------------


def measure_isolated_job(intensity: np.ndarray) -> list[dict]:
    """What the signal offers to one job, one row per job length, slack and mode.

    The job arrives once at every instant of the 28 days, and the row averages
    over those arrivals.
    """
    rows = []
    for length_h, slack_h, mode in product(LENGTH_HOURS, SLACK_HOURS, PLACEMENT_FINDERS):
        at_arrival, best = place_every_arrival(intensity, convert_to_instants(length_h), slack_h, mode)
        labels = {"length_h": length_h, "slack_h": slack_h, "mode": mode}
        rows.append(labels | describe_saving(at_arrival.mean(), best.mean()))
    return rows


def place_every_arrival(intensity: np.ndarray, length: int, slack_h: float, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean intensity at arrival and at the best placement of a job of length instants, for every arrival."""
    slack = convert_to_instants(slack_h)
    check_trace_coverage(intensity, length + slack)
    return PLACEMENT_FINDERS[mode](intensity, EVERY_ARRIVAL, length, slack)


def check_trace_coverage(intensity: np.ndarray, longest_stay: int) -> None:
    """Refuse a trace that ends before a job of the last arrival could finish."""
    needed = ci.ARRIVAL_INSTANTS + longest_stay - 1
    if len(intensity) < needed:
        raise ValueError(f"the trace has {len(intensity)} instants and the jobs need {needed}")


def convert_to_instants(hours: float) -> int:
    return round(hours * ci.INSTANTS_PER_HOUR)


def describe_saving(at_arrival: float, best: float) -> dict:
    return {"at_arrival": at_arrival, "best": best, "jobs_saving_pct": 100 * (1 - best / at_arrival)}
