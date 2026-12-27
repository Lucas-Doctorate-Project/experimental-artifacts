"""The joint share of carbon and water for every window and workload (joint_saving.py).

Usage, from the repository root, with a new output directory:

    python analysis/scripts/joint_saving_tables.py experiments/ccgrid27.toml /tmp/joint-saving
    python analysis/scripts/joint_saving_tables.py experiments/ccgrid27.toml /tmp/joint-saving \\
      --outputs analysis/outputs/ccgrid27

The first form reads only tracked files. With --outputs it also reads the EASY
runs of the campaign, to add the rows with pauses. It writes:

- joint_saving.csv, one row per window, workload and mode;
- tradeoff.csv, for the mode without pauses, the savings of the best schedule for
  each of 21 weights of carbon, from 0 (water alone) to 1 (carbon alone).

The modes differ in more than one thing, so their savings must not be subtracted:

- deferrable: every job starts up to slack-h after its submission, without a
  pause and alone on the machine. The baseline starts it at its submission;
- interruptible: jobs may pause between their EASY start and slack-h after their
  EASY finish. The baseline is EASY. contention says whether they share the nodes.

Columns of joint_saving.csv:

- available_carbon_pct, available_water_pct: the saving with the best schedule
  for that signal, over the footprint of the jobs alone;
- joint_carbon_pct, joint_water_pct: both savings of the schedule with the
  largest joint share;
- joint_share_pct: the smaller of the two fractions kept. joint_share_limit_pct
  is above the share of every schedule. Both are empty when one of the signals
  has nothing to save;
- correlation: of the two signals over the 28 days. predicted_share_pct is what
  it alone would predict.

The intensities are those of the grid. A constant PUE does not change a share.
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
import joint_saving as js
from available_saving import convert_jobs_to_instants, convert_to_instants
from job_placement import compute_mean_by_start

WEIGHTS = np.linspace(0, 1, 21)


# --- Without pauses, from the workloads ---------------------------------------


def measure_window(
    window: pd.Series, workloads: dict[str, pd.DataFrame], slack_h: float
) -> tuple[list[dict], list[dict]]:
    """The deferrable rows of joint_saving.csv and the rows of tradeoff.csv for one row of windows.csv."""
    signals = ci.load_intensities(window.environmental_trace, "grid")
    shares, tradeoff = [], []
    for name, jobs in workloads.items():
        labels = ci.label_window(window) | {"workload": name}
        gains = np.array([tabulate_gains(intensity, jobs, slack_h) for intensity in signals.values()])
        mode = {"mode": "deferrable", "contention": False, "slack_h": slack_h}
        shares.append(labels | mode | describe_joint_saving(js.share_without_pauses(gains), signals))
        tradeoff += [labels | row for row in trace_tradeoff(gains)]
    return shares, tradeoff


def tabulate_gains(intensity: np.ndarray, jobs: pd.DataFrame, slack_h: float) -> np.ndarray:
    """js.measure_gains for the replay jobs of a workload, with one start per instant of slack."""
    jobs = convert_jobs_to_instants(jobs)
    waits = np.arange(convert_to_instants(slack_h) + 1)
    mean_by_start = np.empty((len(jobs), len(waits)))
    for length, group in jobs.reset_index(drop=True).groupby("length"):
        mean_by_start[group.index] = compute_mean_by_start(intensity, length)[group.arrival.to_numpy()[:, None] + waits]
    return js.measure_gains(mean_by_start, jobs.node_seconds.to_numpy())


def trace_tradeoff(gains: np.ndarray) -> list[dict]:
    """What the best schedule for each weighted sum of the savings saves. Carbon grows with its weight, water falls."""
    kept = gains / gains.max(axis=2).sum(axis=1)[:, None, None]
    savings = [js.read_starts(gains, js.pick_starts(kept, weight)).sum(axis=1) for weight in WEIGHTS]
    return [
        {"carbon_weight": weight, "carbon_saving_pct": 100 * carbon, "water_saving_pct": 100 * water}
        for weight, (carbon, water) in zip(WEIGHTS, savings, strict=True)
    ]


# --- With pauses, from the EASY runs ------------------------------------------


def measure_easy_run(run: pd.Series, slack_h: float) -> list[dict]:
    """The interruptible rows of joint_saving.csv for one EASY run, without and with contention."""
    easy = cats.load(run.folder / "out_jobs.csv")
    lp = cl.build_capacity_lp(easy, helpers.platform(run.platform)["nodes"], slack_h, "starting_time")
    signals = ci.load_intensities(run.environmental_trace, "grid")
    hourly = [cl.average_by_slot(intensity) for intensity in signals.values()]
    labels = {"zone": run.zone, "window": run.window, "workload": run.workload, "mode": "interruptible"}
    return [
        labels
        | {"contention": contention, "slack_h": slack_h}
        | describe_joint_saving(js.share_with_pauses(lp, *hourly, share_machine=contention), signals)
        for contention in (False, True)
    ]


# --- Both ---------------------------------------------------------------------


def describe_joint_saving(result: js.JointSaving, signals: dict[str, np.ndarray]) -> dict:
    correlation = correlate_signals(signals)
    return {
        "available_carbon_pct": 100 * result.available[0],
        "available_water_pct": 100 * result.available[1],
        "joint_carbon_pct": 100 * result.joint[0],
        "joint_water_pct": 100 * result.joint[1],
        "joint_share_pct": 100 * result.share,
        "joint_share_limit_pct": 100 * result.share_limit,
        "correlation": correlation,
        "predicted_share_pct": 100 * js.predict_share(correlation),
    }


def correlate_signals(signals: dict[str, np.ndarray]) -> float:
    """Pearson correlation of carbon and water over the 28 days of the window."""
    carbon, water = (intensity[: ci.ARRIVAL_INSTANTS] for intensity in signals.values())
    return float(np.corrcoef(carbon, water)[0, 1])


# --- Command line -------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML, such as experiments/ccgrid27.toml")
    parser.add_argument("output_dir", type=Path, help="a new directory for the two tables")
    parser.add_argument("--outputs", type=Path, help="the folder of the campaign's runs, for the rows with pauses")
    parser.add_argument("--slack-h", type=float, default=6, help="hours each job may wait (default %(default)s)")
    parser.add_argument("--workers", type=int, default=2, help="cases measured at once (default %(default)s)")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists")
    return args


def main() -> None:
    args = parse_arguments()
    windows = [window for _, window in ci.load_windows().iterrows()]
    without_pauses = partial(
        measure_window, workloads=ci.load_campaign_workloads(args.campaign), slack_h=args.slack_h
    )
    easy_runs = [] if args.outputs is None else list_easy_runs(args.campaign, args.outputs)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        shares, tradeoff = zip(*pool.map(without_pauses, windows), strict=True)
        with_pauses = list(pool.map(partial(measure_easy_run, slack_h=args.slack_h), easy_runs))
    args.output_dir.mkdir(parents=True)
    write_rows([*shares, *with_pauses], args.output_dir / "joint_saving.csv")
    write_rows(tradeoff, args.output_dir / "tradeoff.csv")


def list_easy_runs(campaign: Path, outputs: Path) -> list[pd.Series]:
    return [run for _, run in ci.locate_easy_runs(campaign, outputs).iterrows()]


def write_rows(rows_by_case: list[list[dict]], path: Path) -> None:
    pd.DataFrame(row for rows in rows_by_case for row in rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
