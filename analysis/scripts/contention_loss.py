"""How much of the available saving is lost because the jobs share the machine.

For every EASY run, capacity_lp.py finds the cleanest schedule twice: with as
many nodes as the jobs ask for, and with the nodes of the machine. Nothing else
changes between the two, so the difference is the loss to contention.

A job may start from its EASY start and finish up to slack-h after its EASY
finish. Counting from the EASY start keeps the time a job waits in the queue
from becoming slack.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/contention_loss.py \\
      experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/contention-loss

Columns of contention_loss.csv, besides the window, workload and signal:

- easy_name: the EASY run, the baseline of both savings;
- at_easy: mean intensity of the jobs under EASY, per kWh;
- saving_without_contention_pct, saving_with_contention_pct: over the footprint
  of the jobs alone, as jobs_saving_pct in saving_frontier.py;
- loss_pp: the first minus the second, in percentage points;
- lost_share_pct: 100 x loss_pp / saving_without_contention_pct. Empty when
  there was nothing to save.

The intensities are those of the grid. A constant PUE multiplies every footprint
and leaves the percentages as they are.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import campaign_inputs as ci
import capacity_lp as cl
import cats
import helpers


def measure_easy_run(run: pd.Series, slack_h: float) -> list[dict]:
    """The rows of contention_loss.csv for one EASY run of campaign_inputs.locate_easy_runs, one per signal."""
    easy = cats.load(run.folder / "out_jobs.csv")
    lp = cl.build_capacity_lp(easy, helpers.platform(run.platform)["nodes"], slack_h, "starting_time")
    labels = {"zone": run.zone, "window": run.window, "workload": run.workload, "easy_name": run["name"]}
    rows = [
        labels | {"signal": signal, "slack_h": slack_h} | measure_loss(lp, cl.average_by_slot(intensity))
        for signal, intensity in ci.load_intensities(run.environmental_trace, "grid").items()
    ]
    print(run["name"], flush=True)
    return rows


def measure_loss(lp: cl.CapacityLP, intensity: np.ndarray) -> dict:
    """The saving with and without contention, and the difference between the two."""
    without = compute_best_saving_pct(lp, intensity, share_machine=False)
    shared = compute_best_saving_pct(lp, intensity, share_machine=True)
    return {
        "at_easy": cl.compute_mean_intensity(lp.easy_busy, intensity),
        "saving_without_contention_pct": without,
        "saving_with_contention_pct": shared,
        "loss_pp": without - shared,
        "lost_share_pct": 100 * (1 - shared / without) if without > cl.SMALLEST_SAVING_PCT else np.nan,
    }


def compute_best_saving_pct(lp: cl.CapacityLP, intensity: np.ndarray, share_machine: bool) -> float:
    """The largest saving of the hourly model, in % of the footprint of the jobs under EASY."""
    busy = cl.solve_busy_profile(lp, intensity, share_machine=share_machine)
    return 100 * (1 - cl.compute_mean_intensity(busy, intensity) / cl.compute_mean_intensity(lp.easy_busy, intensity))


# --- Command line -------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML, such as experiments/ccgrid27.toml")
    parser.add_argument("outputs", type=Path, help="the folder with one subfolder per run")
    parser.add_argument("output_dir", type=Path, help="a new directory for contention_loss.csv")
    parser.add_argument("--slack-h", type=float, default=6, help="hours each job may wait (default %(default)s)")
    parser.add_argument(
        "--workloads", nargs="+", default=ci.WORKLOAD_NAMES, help="workloads to measure (default %(default)s)"
    )
    parser.add_argument("--workers", type=int, default=2, help="EASY runs solved at once (default %(default)s)")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists")
    return args


def main() -> None:
    args = parse_arguments()
    easy_runs = ci.locate_easy_runs(args.campaign, args.outputs, args.workloads)
    measure = partial(measure_easy_run, slack_h=args.slack_h)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for run_rows in pool.map(measure, [run for _, run in easy_runs.iterrows()]) for row in run_rows]
    args.output_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "contention_loss.csv", index=False)


if __name__ == "__main__":
    main()
