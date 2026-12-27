"""Whether one more node would avoid more carbon than it emits by standing idle.

A full machine keeps jobs out of the clean hours. One more node opens room in
them, and draws idle power all the time. This script compares the two, for every
EASY run, with the totals of aggregate_saving.py computed with and without the
extra node.

Example: two jobs of 1 h run in hours 0 and 1 of a one-node machine, and may be
delayed by 1 h on average. The intensity is 500 g/kWh, and zero in hour 2. A
second node moves half an hour of work more into hour 2. At 320 W busy and 10 W
idle it avoids 0.5 x 0.31 x 500 = 77.5 g and emits 0.01 x 1500 = 15 g, so it
pays off by 62.5 g. At 160 W idle it avoids 40 g and emits 240 g.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/extra_node.py \\
      experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/extra-node

Columns of extra_node.csv, besides the window and the workload, one row per
largest average delay (awrt_change_h) and idle power (idle_w):

- avoided_kg_per_year, idle_kg_per_year: of one node, from the 28 days of the
  window to a year;
- net_kg_per_year: the first minus the second. It has to pay for the emissions
  of making the node, which are not here;
- break_even_idle_w: the idle power at which the two are equal.

The extra node only receives work that was already in the schedule and moves
within slack-h. It would also shorten the queue, which is not counted. The
savings are those of a schedule that knows the future, so they say what the room
is worth to the best scheduler, and not to a policy.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import aggregate_saving as agg
import campaign_inputs as ci
import capacity_lp as cl
import cats
import helpers

DELAYS_H = (0.5, 1, 2)
IDLE_WATTS = (10, 160)
WINDOW_DAYS = 28
WINDOWS_PER_YEAR = 365 / WINDOW_DAYS


def measure_easy_run(run: pd.Series, slack_h: float) -> list[dict]:
    """The rows of extra_node.csv for one EASY run of campaign_inputs.locate_easy_runs."""
    easy = cats.load(run.folder / "out_jobs.csv")
    machine = helpers.platform(run.platform)
    limits, more_limits = (
        agg.build_work_limits(easy, machine["nodes"] + extra, slack_h, "starting_time") for extra in (0, 1)
    )
    carbon = cl.average_by_slot(ci.load_intensities(run.environmental_trace, "grid")["carbon"])
    window_hours = carbon[: WINDOW_DAYS * 24].sum()
    labels = {"zone": run.zone, "window": run.window, "workload": run.workload, "easy_name": run["name"]}
    rows = []
    for delay_h in DELAYS_H:
        moved = measure_cleaner_hours(limits, more_limits, carbon, delay_h)
        rows += [
            labels | {"awrt_change_h": delay_h} | describe_node(moved, window_hours, machine["busy_w"], idle_w)
            for idle_w in IDLE_WATTS
        ]
    print(run["name"], flush=True)
    return rows


def measure_cleaner_hours(
    limits: agg.WorkLimits, more_limits: agg.WorkLimits, intensity: np.ndarray, delay_h: float
) -> float:
    """How much the extra node lowers the sum of intensity x node-hours of the jobs, in (g/kWh) h."""
    before, after = (
        intensity[: len(option.most)] @ agg.solve_total_work(option, intensity, delay_h) / cl.SLOT_SECONDS
        for option in (limits, more_limits)
    )
    return float(before - after)


def describe_node(moved: float, window_hours: float, busy_w: float, idle_w: float) -> dict:
    """What one more node avoids and emits in a year. window_hours is the sum of the hourly intensity of the window."""
    avoided, idle = convert_to_kg_per_year(moved, busy_w - idle_w), convert_to_kg_per_year(window_hours, idle_w)
    return {
        "idle_w": idle_w,
        "avoided_kg_per_year": avoided,
        "idle_kg_per_year": idle,
        "net_kg_per_year": avoided - idle,
        "break_even_idle_w": busy_w * moved / (moved + window_hours),
    }


def convert_to_kg_per_year(exposure: float, watts: float) -> float:
    """Yearly kg CO2eq of a power held for an exposure, in (g/kWh) h, in each window."""
    return exposure * watts / 1000 / 1000 * WINDOWS_PER_YEAR


# --- Command line -------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML, such as experiments/ccgrid27.toml")
    parser.add_argument("outputs", type=Path, help="the folder with one subfolder per run")
    parser.add_argument("output_dir", type=Path, help="a new directory for extra_node.csv")
    parser.add_argument("--slack-h", type=float, default=6, help="hours each job may wait (default %(default)s)")
    parser.add_argument("--workers", type=int, default=2, help="EASY runs measured at once (default %(default)s)")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists")
    return args


def main() -> None:
    args = parse_arguments()
    runs = [run for _, run in ci.locate_easy_runs(args.campaign, args.outputs).iterrows()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for run_rows in pool.map(partial(measure_easy_run, slack_h=args.slack_h), runs) for row in run_rows]
    args.output_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "extra_node.csv", index=False)


if __name__ == "__main__":
    main()
