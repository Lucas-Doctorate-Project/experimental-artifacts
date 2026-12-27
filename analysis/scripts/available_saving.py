"""How much could be saved if jobs did not compete for nodes, for every intensity window.

The available saving is the largest reduction that some schedule could reach,
for a given workload, signal, slack and machine. This script measures it with
every job alone on the machine, first for one job and then for a workload.
analysis/available-saving.md says how each step is measured.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/available_saving.py experiments/ccgrid27.toml /tmp/available-saving

It reads only tracked files and writes isolated_job.csv and workload.csv, for
every window, facility and signal. Each row gives:

- at_arrival, best: mean intensity of the jobs started at their arrival and at
  their best placement, per kWh;
- jobs_saving_pct: 100 x (1 - best / at_arrival), the footprint saved over that
  of the jobs alone. It leaves out idle nodes, which draw the same power with or
  without the shift, so it is larger than the saving_pct of evaluation_metrics.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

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


# --- Command line -------------------------------------------------------------


def measure_window(window: pd.Series, workloads: dict[str, pd.DataFrame]) -> tuple[list[dict], list[dict]]:
    """The rows of isolated_job.csv and of workload.csv for one row of windows.csv."""
    isolated, by_workload = [], []
    for facility in ci.FACILITIES:
        for signal, intensity in ci.load_intensities(window.environmental_trace, facility).items():
            labels = ci.label_window(window) | {"facility": facility, "signal": signal}
            isolated += [labels | row for row in measure_isolated_job(intensity)]
            by_workload += [labels | row for row in measure_workloads(intensity, workloads)]
    return isolated, by_workload


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML that gives the workloads")
    parser.add_argument("output_dir", type=Path, help="a new directory for the two tables")
    parser.add_argument("--workers", type=int, default=4, help="windows measured at once (default %(default)s)")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists")
    return args


def main() -> None:
    args = parse_arguments()
    windows = [window for _, window in ci.load_windows().iterrows()]
    measure = partial(measure_window, workloads=ci.load_campaign_workloads(args.campaign))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        isolated, by_workload = zip(*pool.map(measure, windows), strict=True)
    args.output_dir.mkdir(parents=True)
    write_rows(isolated, args.output_dir / "isolated_job.csv")
    write_rows(by_workload, args.output_dir / "workload.csv")


def write_rows(rows_by_window: list[list[dict]], path: Path) -> None:
    pd.DataFrame(row for rows in rows_by_window for row in rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
