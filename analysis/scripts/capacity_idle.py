"""Where EASY-CC moved the idle nodes: inside its dirty blocks, in the 6 h before them, or elsewhere.

EASY-CC withholds nodes in the dirtiest slots of each day and plans jobs by
walltime around them. A job that would cross a block waits, so nodes can idle
before the block too. This measures it: for each EASY-CC run and its EASY run,
the idle node-hours per day in each part of the horizon, cut by the blocks of
the EASY-CC run's log (each plan's blocks from its issue to the next plan's).

Writes one row per EASY-CC run and part (inside, before, rest), with the hours
per day of that part and EASY's and EASY-CC's idle node-hours per day in it.

Usage, from the repository root, with a new output file:

    python analysis/scripts/capacity_idle.py \\
      experiments/capacity-smoke.toml analysis/outputs/capacity-smoke /tmp/capacity_idle.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import cats
import delay_metrics as dm
import evaluation_metrics as em
import helpers

STEP_SECONDS = 900
BEFORE_SECONDS = 6 * 3600
PARTS = ("inside", "before", "rest")


def mark_blocks_in_force(blocks: pd.DataFrame, horizon: float) -> np.ndarray:
    """Whether each 15-minute step of [0, horizon) is in a block of the plan in force then."""
    starts = np.arange(0, horizon, STEP_SECONDS)
    inside = np.zeros(len(starts), dtype=bool)
    plans = np.sort(blocks.issued.unique())
    next_issue = dict(zip(plans, np.r_[plans[1:], np.inf]))
    for issued, begin, end in blocks.itertuples(index=False):
        inside |= (starts >= max(begin, issued)) & (starts < min(end, next_issue[issued]))
    return inside


def split_horizon(inside: np.ndarray) -> dict[str, np.ndarray]:
    """The steps of each part: inside a block, in the 6 h before a block begins, and the rest."""
    before = np.zeros_like(inside)
    steps_before = BEFORE_SECONDS // STEP_SECONDS
    for first in np.flatnonzero(inside & ~np.r_[False, inside[:-1]]):
        before[max(0, first - steps_before) : first] = True
    before &= ~inside
    return {"inside": inside, "before": before, "rest": ~inside & ~before}


def compute_idle_node_hours(jobs: pd.DataFrame, nodes: int, part: np.ndarray) -> float:
    """Idle node-hours of a schedule in the steps of part. Busy time after the last step is not counted."""
    times = np.arange(len(part) + 1) * STEP_SECONDS
    indicator = helpers.build_step_signal(times, np.r_[part, False].astype(float))
    busy = np.dot(jobs.requested_number_of_resources, helpers.integral(indicator, jobs.starting_time, jobs.finish_time))
    return (nodes * part.sum() * STEP_SECONDS - busy) / 3600


def measure_run(run: pd.Series, horizon: float) -> list[dict]:
    """The rows of one EASY-CC run, one per part of the horizon."""
    nodes = helpers.platform(run.platform)["nodes"]
    easy = cats.load(run.easy_folder / "out_jobs.csv")
    policy = cats.load(run.folder / "out_jobs.csv")
    parts = split_horizon(mark_blocks_in_force(dm.read_capacity_blocks_from_log(run.folder), horizon))
    days = horizon / 86400
    return [
        run[["name", "easy_name", "curve", "withheld_nodes", "dirty_fraction", *em.CASE_KEYS]].to_dict()
        | {
            "part": name,
            "hours_per_day": part.sum() * STEP_SECONDS / 3600 / days,
            "easy_idle_nh_per_day": compute_idle_node_hours(easy, nodes, part) / days,
            "policy_idle_nh_per_day": compute_idle_node_hours(policy, nodes, part) / days,
        }
        for name, part in parts.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML, such as experiments/capacity-smoke.toml")
    parser.add_argument("outputs", type=Path, help="the folder with one subfolder per run")
    parser.add_argument("output", type=Path, help="a new CSV file")
    args = parser.parse_args()
    runs = em.locate_policy_runs(args.campaign, args.outputs)
    rows = [
        row for _, run in runs.loc[runs.policy == "EASY-CC"].iterrows() for row in measure_run(run, em.HORIZON_SECONDS)
    ]
    with args.output.open("x") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False)


if __name__ == "__main__":
    main()
