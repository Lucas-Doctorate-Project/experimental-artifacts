"""The saving frontier: the most that can be saved for each average delay, with the jobs sharing the machine.

For every EASY run of the Mustang workloads in a campaign, facility and signal,
capacity_lp.py finds the cleanest schedule at several prices per hour of delay.
A low price gives the largest saving, a high price the smallest delay, and the
points in between draw the frontier. A policy is a point below it.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/saving_frontier.py \\
      experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/saving-frontier

Columns of saving_frontier.csv, besides the window, workload, facility and signal:

- easy_name: the EASY run, the baseline of the saving and of the delay;
- delay_price: in standard deviations of the intensity per hour of delay, so it
  means the same in every signal;
- intensity_std: that standard deviation, which turns the price into the unit of
  the signal per hour;
- awrt_change_h: change in AWRT against EASY, as the hourly model counts it;
- at_easy, best: mean intensity of the jobs under EASY and in the LP, per kWh;
- jobs_saving_pct: 100 x (1 - best / at_easy), over the footprint of the jobs
  alone, as in available_saving.py.

The LP of mustang-slack has about 2.9 million variables and takes 3.4 GB of
memory, once per worker.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import campaign_inputs as ci
import capacity_lp as cl
import cats
import helpers

# A job may finish up to 11 days after its EASY finish. It is an assumption of the frontier: a schedule that
# delays some job more than this can save more. evaluation_metrics.py checks that the policies respect it.
MAX_LATENESS_H = 11 * 24
# Most prices fall where the policies delay, from 0 to about 40 h. The price of a given delay changes with the
# window: no delay costs about 7e-3 in the water of FR_2018-03-12 and 1.7e-2 in the carbon of DE_2019-02-04. In
# the latter, with mustang-stress, bound_saving is at most 2% above the line that joins the points up to 40 h.
DELAY_PRICES = (2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7.5e-3, 1e-2, 1.25e-2, 1.5e-2, 1.75e-2, 3e-2)


# --- Measuring the frontier ---------------------------------------------------


def measure_easy_run(run: pd.Series) -> list[dict]:
    """The rows of saving_frontier.csv for one EASY run of campaign_inputs.locate_easy_runs."""
    easy = cats.load(run.folder / "out_jobs.csv")
    lp = cl.build_capacity_lp(easy, helpers.platform(run.platform)["nodes"], MAX_LATENESS_H, "submission_time")
    rows, solved = [], []
    for facility, signal in product(ci.FACILITIES, ("carbon", "water")):
        labels = {"zone": run.zone, "window": run.window, "workload": run.workload, "easy_name": run["name"]}
        intensity = cl.average_by_slot(ci.load_intensities(run.environmental_trace, facility)[signal])
        profiles = reuse_or_solve(lp, standardize(intensity), solved)
        points = describe_points(lp, profiles, intensity)
        rows += [labels | {"facility": facility, "signal": signal} | point for point in points]
    print(run["name"], flush=True)
    return rows


def reuse_or_solve(lp: cl.CapacityLP, standardized: np.ndarray, solved: list[tuple]) -> list[np.ndarray]:
    """Busy profile at each of DELAY_PRICES, solving only signals that are new to solved, which it updates.

    A facility with a constant PUE and WUE scales and shifts the grid signal. The
    standardized signal is then the same, and so are the LP solutions. Only the
    water of the economizer needs solutions of its own.
    """
    for known, profiles in solved:
        if np.allclose(known, standardized):
            return profiles
    profiles = [cl.solve_busy_profile(lp, standardized, price) for price in DELAY_PRICES]
    solved.append((standardized, profiles))
    return profiles


def standardize(intensity: np.ndarray) -> np.ndarray:
    """Intensity in standard deviations from the mean of the 28 days in which jobs arrive.

    Every schedule does the same work, so the cleanest one stays the same.
    """
    arrival_days = select_arrival_days(intensity)
    return (intensity - arrival_days.mean()) / arrival_days.std()


def select_arrival_days(intensity: np.ndarray) -> np.ndarray:
    return intensity[: ci.ARRIVAL_INSTANTS // cl.INSTANTS_PER_SLOT]


def describe_points(lp: cl.CapacityLP, profiles: list[np.ndarray], intensity: np.ndarray) -> list[dict]:
    """One row per price, with the delay and the saving of its busy profile in the unit of intensity."""
    at_easy = cl.compute_mean_intensity(lp.easy_busy, intensity)
    rows = []
    for price, busy in zip(DELAY_PRICES, profiles, strict=True):
        best = cl.compute_mean_intensity(busy, intensity)
        rows.append(
            {
                "delay_price": price,
                "intensity_std": select_arrival_days(intensity).std(),
                "awrt_change_h": cl.compute_awrt_change_h(lp.easy_busy, busy),
                "at_easy": at_easy,
                "best": best,
                "jobs_saving_pct": 100 * (1 - best / at_easy),
            }
        )
    return rows


# --- Reading the frontier at any delay -----------------------------------------


def bound_saving(curve: pd.DataFrame, awrt_change_h: float) -> float:
    """Saving, in %, that no schedule of the hourly model exceeds with at most this change in AWRT.

    curve holds the rows of saving_frontier.csv of one EASY run, facility and
    signal. Each point is the optimum at its price p. Therefore no schedule within the
    delay has a mean intensity below best + p x (its delay - awrt_change_h). The
    highest of these floors gives the bound. At a point it is the saving of the
    point. Between two points it is above the line that joins them, and closer
    prices bring the two together.
    """
    price_per_hour = curve.delay_price * curve.intensity_std
    floor = (curve.best + price_per_hour * (curve.awrt_change_h - awrt_change_h)).max()
    return float(100 * (1 - floor / curve.at_easy.iloc[0]))


# --- Command line -------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML, such as experiments/ccgrid27.toml")
    parser.add_argument("outputs", type=Path, help="the folder with one subfolder per run")
    parser.add_argument("output_dir", type=Path, help="a new directory for saving_frontier.csv")
    parser.add_argument("--workers", type=int, default=2, help="EASY runs solved at once (default %(default)s)")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists")
    return args


def main() -> None:
    args = parse_arguments()
    easy_runs = [run for _, run in ci.locate_easy_runs(args.campaign, args.outputs).iterrows()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for run_rows in pool.map(measure_easy_run, easy_runs) for row in run_rows]
    args.output_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "saving_frontier.csv", index=False)


if __name__ == "__main__":
    main()
