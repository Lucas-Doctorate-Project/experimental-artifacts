"""How much could be saved if jobs did not compete for nodes, for every intensity window.

The available saving is the largest reduction that some schedule could reach,
for a given workload, signal, slack and machine. This script measures it with
every job alone on the machine, first for one job and then for a workload.

Each row gives:

- at_arrival, best: mean intensity of the jobs started at their arrival and at
  their best placement, per kWh;
- jobs_saving_pct: 100 x (1 - best / at_arrival), the footprint saved over that
  of the jobs alone. It leaves out idle nodes, which draw the same power with or
  without the shift, so it is larger than the saving_pct of evaluation_metrics.
"""

from itertools import product

import numpy as np
import pandas as pd

import campaign_inputs as ci
from job_placement import PLACEMENT_FINDERS

LENGTH_HOURS = (0.25, 1, 3, 6, 12, 16, 24)
SLACK_HOURS = (6, 12, 24)  # the delay limits of the policies
ARRIVAL_KINDS = ("real", "uniform")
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


# --- A workload without contention --------------------------------------------


def measure_workloads(intensity: np.ndarray, workloads: dict[str, pd.DataFrame]) -> list[dict]:
    """What the signal offers to the jobs of a workload, one row per slack, mode, workload and arrival kind.

    Each job keeps its length and weighs its node-hours. The arrivals are either
    those of the workload ("real") or every instant of the 28 days ("uniform"),
    as in measure_isolated_job. The difference between the two is the effect of
    when the jobs arrive. workloads comes from campaign_inputs.load_campaign_workloads.
    """
    jobs_by_workload = {name: convert_jobs_to_instants(jobs) for name, jobs in workloads.items()}
    lengths = np.unique(np.concatenate([jobs.length for jobs in jobs_by_workload.values()]))
    rows = []
    for slack_h, mode in product(SLACK_HOURS, PLACEMENT_FINDERS):
        at_arrival, best = tabulate_placements(intensity, lengths, slack_h, mode)
        for (name, jobs), arrivals in product(jobs_by_workload.items(), ARRIVAL_KINDS):
            labels = {"workload": name, "slack_h": slack_h, "mode": mode, "arrivals": arrivals}
            means = [average_over_jobs(table, lengths, jobs, arrivals) for table in (at_arrival, best)]
            rows.append(labels | describe_saving(*means))
    return rows


def convert_jobs_to_instants(jobs: pd.DataFrame) -> pd.DataFrame:
    """Arrival and length of each job, in instants, and its node-seconds.

    Submissions are rounded down and runtimes to the nearest instant, at least
    one. On the first window this stays within 0.2 percentage points of the exact
    integrals (test_available_saving.py).
    """
    return pd.DataFrame(
        {
            "arrival": (jobs.submission_s // ci.INSTANT_SECONDS).astype(int),
            "length": (jobs.runtime_s / ci.INSTANT_SECONDS).round().clip(lower=1).astype(int),
            "node_seconds": jobs.nodes * jobs.runtime_s,
        }
    )


def tabulate_placements(
    intensity: np.ndarray, lengths: np.ndarray, slack_h: float, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """place_every_arrival for many lengths: two tables with one row per length and one column per arrival.

    Jobs of the same length share a row, whatever their workload.
    """
    placements = [place_every_arrival(intensity, length, slack_h, mode) for length in lengths]
    at_arrival, best = zip(*placements, strict=True)
    return np.array(at_arrival), np.array(best)


def average_over_jobs(table: np.ndarray, lengths: np.ndarray, jobs: pd.DataFrame, arrivals: str) -> float:
    """Mean of a table of tabulate_placements over the jobs, each weighted by its node-hours."""
    row = np.searchsorted(lengths, jobs.length)
    by_job = table[row, jobs.arrival] if arrivals == "real" else table.mean(axis=1)[row]
    return float(np.average(by_job, weights=jobs.node_seconds))


# --- One placement ------------------------------------------------------------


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
