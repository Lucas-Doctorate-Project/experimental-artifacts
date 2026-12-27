"""The available saving computed from hourly totals, without looking at any job.

capacity_lp.py decides how many nodes each job uses in each hour. Here only the
total work of the machine in each hour is decided, under four limits that hold
for any set of jobs (WorkLimits):

- release   the work done by some hour is at most what would be done if every job
            ran as soon as it may, on all its nodes;
- deadline  and at least what must be done by then, when every job runs as late
            as it may;
- width     the work of an hour is at most the nodes of the jobs that may run in it;
- capacity  and at most the nodes that the context jobs leave free.

Adding up the jobs of any solution of capacity_lp.py gives totals within these
limits, with the same footprint and the same change in AWRT. The aggregate
saving is therefore never below the one of capacity_lp.py. If the two are close,
the saving depends on the machine and its queue, and not on which jobs are in it.

This makes the aggregate a check of the other tables. For each of their rows,
the script computes the aggregate saving under the same assumptions, and fails
if it is lower.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/aggregate_saving.py \\
      experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/aggregate-saving \\
      --contention-loss /tmp/contention-loss/contention_loss.csv \\
      --frontier /tmp/saving-frontier/saving_frontier.csv

Columns of aggregate_saving.csv, besides those that identify the row:

- source: the table the row comes from;
- awrt_change_h: the largest change in AWRT allowed. Empty means no limit;
- jobs_lp_saving_pct: the saving in that table, from capacity_lp.py;
- aggregate_saving_pct, and ratio, the aggregate over the other. The ratio is
  empty when there was nothing to save.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

import campaign_inputs as ci
import capacity_lp as cl
import cats
import helpers
from saving_frontier import MAX_LATENESS_H

# An aggregate saving below the other by more than this, in percentage points, means an error in one of the programs.
TOLERANCE_PP = 1e-3
ROW_LABELS = ["zone", "window", "workload", "easy_name", "facility", "signal"]


@dataclass(frozen=True)
class WorkLimits:
    """What the jobs of an EASY schedule allow the machine to do in each slot, in node-seconds."""

    released: np.ndarray  # done in each slot when every job runs as soon as it may
    due: np.ndarray  # done in each slot when every job runs as late as it may
    most: np.ndarray  # the smaller of the width and the capacity of each slot
    easy_busy: np.ndarray  # done in each slot under EASY


# --- The aggregate saving -----------------------------------------------------


def build_work_limits(easy: pd.DataFrame, machine_nodes: int, max_lateness_h: float, earliest: str) -> WorkLimits:
    """The limits for the replay jobs of an EASY schedule, with the arguments of capacity_lp.build_capacity_lp."""
    lp = cl.build_capacity_lp(easy, machine_nodes, max_lateness_h, earliest)
    replay = easy[~easy.is_context]
    width = np.bincount(lp.slot_of_variable, weights=lp.width, minlength=lp.slots)
    return WorkLimits(
        released=run_from(replay, replay[earliest], lp.slots),
        due=run_from(replay, replay.starting_time + 3600 * max_lateness_h, lp.slots),
        most=np.minimum(width, lp.free_capacity),
        easy_busy=lp.easy_busy,
    )


def run_from(jobs: pd.DataFrame, start: pd.Series, slots: int) -> np.ndarray:
    """Node-seconds per slot when each job starts at the given moment, on all its nodes."""
    return cl.compute_busy_by_slot(jobs.assign(starting_time=start, finish_time=start + jobs.execution_time), slots)


def solve_total_work(limits: WorkLimits, intensity: np.ndarray, awrt_change_h: float = np.inf) -> np.ndarray:
    """Node-seconds per slot of the cleanest totals within the limits, with at most this change in AWRT.

    The variables are the work of each slot and the backlog after it, the work released and not yet done. They are
    in units of the mean work of a slot. In node-seconds the delay limit is near 1e12, and the solver may then
    report that a program with a solution has none.
    """
    slots = len(limits.most)
    unit = limits.easy_busy.mean()
    identity = sp.identity(slots, format="csr")
    backlog_change = identity - sp.diags([1.0], [-1], shape=(slots, slots), format="csr")
    upper = np.concatenate([limits.most, compute_largest_backlog(limits)]) / unit
    result = linprog(
        np.concatenate([intensity[:slots], np.zeros(slots)]),
        **build_delay_limit(limits.easy_busy / unit, awrt_change_h),
        A_eq=sp.hstack([identity, backlog_change]),
        b_eq=limits.released / unit,
        bounds=np.column_stack([np.zeros(2 * slots), upper]),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"the LP failed: {result.message}")
    return result.x[:slots] * unit


def build_delay_limit(easy_busy: np.ndarray, awrt_change_h: float) -> dict:
    """The row that keeps the change in AWRT under its limit, divided by the length of the schedule."""
    if not np.isfinite(awrt_change_h):
        return {}
    slots = len(easy_busy)
    centers = cl.compute_slot_centers_h(slots) / slots
    row = np.concatenate([centers, np.zeros(slots)])[None, :]
    return {"A_ub": sp.csr_matrix(row), "b_ub": [centers @ easy_busy + awrt_change_h * easy_busy.sum() / slots]}


def compute_largest_backlog(limits: WorkLimits) -> np.ndarray:
    """Released work that may still wait after each slot. Nothing waits after the last."""
    backlog = np.maximum(np.cumsum(limits.released) - np.cumsum(limits.due), 0)
    backlog[-1] = 0
    return backlog


def compute_aggregate_saving_pct(limits: WorkLimits, intensity: np.ndarray, awrt_change_h: float = np.inf) -> float:
    """In % of the footprint of the jobs under EASY."""
    totals = solve_total_work(limits, intensity, awrt_change_h)
    at_easy = cl.compute_mean_intensity(limits.easy_busy, intensity)
    return 100 * (1 - cl.compute_mean_intensity(totals, intensity) / at_easy)


# --- Comparison with the tables of the per-job program ------------------------


def read_contention_loss(path: Path) -> pd.DataFrame:
    """The savings with contention, and what they assume, one row per saving to compare."""
    rows = pd.read_csv(path)
    return rows.assign(
        source="contention_loss", facility="grid", earliest="starting_time", lateness_h=rows.slack_h,
        awrt_change_h=np.inf, jobs_lp_saving_pct=rows.saving_with_contention_pct,
    )[LP_COLUMNS]  # fmt: skip


def read_frontier(path: Path) -> pd.DataFrame:
    """The points of the frontier, each the largest saving at its own delay, in the form of read_contention_loss."""
    rows = pd.read_csv(path)
    return rows.assign(
        source="saving_frontier", earliest="submission_time", lateness_h=MAX_LATENESS_H,
        jobs_lp_saving_pct=rows.jobs_saving_pct,
    )[LP_COLUMNS]  # fmt: skip


LP_COLUMNS = ["source", *ROW_LABELS, "earliest", "lateness_h", "awrt_change_h", "jobs_lp_saving_pct"]


def compare_easy_run(run: pd.Series, lp_rows: pd.DataFrame) -> pd.DataFrame:
    """The rows of aggregate_saving.csv for one EASY run."""
    easy = cats.load(run.folder / "out_jobs.csv")
    nodes = helpers.platform(run.platform)["nodes"]
    compared = []
    for (earliest, lateness_h, facility), rows in lp_rows.groupby(["earliest", "lateness_h", "facility"]):
        limits = build_work_limits(easy, nodes, lateness_h, earliest)
        intensities = ci.load_intensities(run.environmental_trace, facility)
        savings = [
            compute_aggregate_saving_pct(limits, cl.average_by_slot(intensities[row.signal]), row.awrt_change_h)
            for row in rows.itertuples()
        ]
        compared.append(rows.assign(aggregate_saving_pct=savings))
    print(run["name"], flush=True)
    return pd.concat(compared).assign(ratio=compute_ratio)


def compute_ratio(rows: pd.DataFrame) -> pd.Series:
    """The aggregate over the per-job saving, empty where there was nothing to save."""
    return (rows.aggregate_saving_pct / rows.jobs_lp_saving_pct).where(rows.jobs_lp_saving_pct > cl.SMALLEST_SAVING_PCT)


def check_never_below(rows: pd.DataFrame) -> None:
    """Refuse an aggregate saving below that of the jobs, which cannot happen if both programs are right."""
    below = rows[rows.aggregate_saving_pct < rows.jobs_lp_saving_pct - TOLERANCE_PP]
    if len(below):
        raise ValueError(f"the aggregate saving is below that of the jobs in {len(below)} rows:\n{below.to_string()}")


# --- Command line -------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML, such as experiments/ccgrid27.toml")
    parser.add_argument("outputs", type=Path, help="the folder with one subfolder per run")
    parser.add_argument("output_dir", type=Path, help="a new directory for aggregate_saving.csv")
    parser.add_argument("--contention-loss", type=Path, help="contention_loss.csv of the same campaign")
    parser.add_argument("--frontier", type=Path, help="saving_frontier.csv of the same campaign")
    parser.add_argument("--workers", type=int, default=2, help="EASY runs measured at once (default %(default)s)")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists")
    if args.contention_loss is None and args.frontier is None:
        parser.error("give --contention-loss, --frontier or both")
    return args


def main() -> None:
    args = parse_arguments()
    tables = [(read_contention_loss, args.contention_loss), (read_frontier, args.frontier)]
    lp_rows = pd.concat([read(path) for read, path in tables if path is not None], ignore_index=True)
    easy_runs = ci.locate_easy_runs(args.campaign, args.outputs, sorted(lp_rows.workload.unique()))
    runs = [run for _, run in easy_runs.iterrows()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        compared = list(pool.map(compare_easy_run, runs, [lp_rows[lp_rows.easy_name == run["name"]] for run in runs]))
    rows = pd.concat(compared, ignore_index=True)
    args.output_dir.mkdir(parents=True)
    rows.replace({"awrt_change_h": {np.inf: np.nan}}).to_csv(args.output_dir / "aggregate_saving.csv", index=False)
    check_never_below(rows)


if __name__ == "__main__":
    main()
