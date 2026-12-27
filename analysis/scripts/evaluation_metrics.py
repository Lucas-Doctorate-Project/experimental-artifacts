"""What each policy run of a campaign saved against EASY, and the delay it cost.

Writes runs.csv to a new directory, with one row per policy run and footprint
signal (carbon, water). analysis/README.md lists its columns.

A case is a workload in a window. Every run is compared with the EASY run of its
case, so both execute the same jobs under the same signal. Footprints cover the
whole machine over 37 days, idle nodes and context jobs included, and both runs
of a pair use the same horizon.

Footprints are those of the grid, as the campaigns simulate them (PUE 1, WUE 0).
With --facility they are those of a scenario of helpers.load_signals, per kWh of
IT energy. No policy reads the PUE or the WUE, so the schedules are the same and
only the count changes. Run once per facility, into separate directories.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/evaluation_metrics.py \\
      experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/evaluation

The campaign's prepare script writes the runs.csv that describes each run to
experiments/options/<campaign>/. Its columns are copied to the output.
"""

import argparse
from pathlib import Path

import pandas as pd

import cats
import delay_decisions
import delay_metrics as dm
import footprint_scales as fs
import helpers

# Footprints over 37 days, as for the original campaigns and in ccgrid27_data.py.
HORIZON_SECONDS = 37 * 86400
# The delay limits of CATS and EASY-CR.
THRESHOLDS_H = (6, 12, 24)
CASE_KEYS = ["workload", "zone", "window"]
FACILITIES = ("grid", *helpers.FACILITY_SCENARIOS)
# Where helpers.physical_totals puts the footprint of each signal, and what turns it into kg CO2eq or L.
TOTAL_KEYS = {"carbon": "carbon_g", "water": "water_l"}
REPORTED_PER_UNIT = {"carbon": 1e-3, "water": 1.0}
# What a run needs to be measured but its row of the output does not repeat.
PATH_COLUMNS = ["folder", "easy_folder", "workload_path", "platform", "environmental_trace"]


# --- Which runs to compare ----------------------------------------------------


def locate_policy_runs(campaign_path: Path, outputs: Path) -> pd.DataFrame:
    """One row per policy run: its row of helpers.read_campaign_runs, its folder and its EASY run.

    Example: locate_policy_runs(Path("experiments/ccgrid27.toml"), Path("analysis/outputs/ccgrid27")).
    """
    runs = helpers.read_campaign_runs(campaign_path)
    return attach_easy_runs(runs.assign(folder=[outputs / name for name in runs.name]))


def attach_easy_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """The policy runs, each with the name and folder of the EASY run of its case."""
    is_easy = runs.policy == "EASY"
    easy = runs.loc[is_easy, [*CASE_KEYS, "name", "folder"]]
    easy = easy.rename(columns={"name": "easy_name", "folder": "easy_folder"})
    policies = runs.loc[~is_easy].merge(easy, on=CASE_KEYS, how="left", validate="many_to_one")
    if policies.easy_name.isna().any():
        raise ValueError("some policy runs have no EASY run in their workload and window")
    return policies


# --- Metrics of each run ------------------------------------------------------


def measure_campaign(runs: pd.DataFrame, facility: str = "grid") -> pd.DataFrame:
    """One row per policy run and footprint signal, from the runs of locate_policy_runs."""
    rows = []
    for _, case_runs in runs.assign(facility=facility).groupby(CASE_KEYS):
        rows += measure_case(case_runs)
        print(case_runs.easy_name.iloc[0], flush=True)
    return pd.DataFrame(rows)


def measure_case(case_runs: pd.DataFrame) -> list[dict]:
    """Rows of the policy runs of one case, all against the same EASY run."""
    check_same_inputs(case_runs)
    first = case_runs.iloc[0]
    machine = helpers.platform(first.platform)
    signals = helpers.load_signals(first.environmental_trace, None if first.facility == "grid" else first.facility)
    easy = load_jobs(first.easy_folder)
    return [row for _, run in case_runs.iterrows() for row in measure_run(run, easy, machine, signals)]


def check_same_inputs(case_runs: pd.DataFrame) -> None:
    """Refuse a case whose runs do not share the machine, the trace and the EASY run."""
    if case_runs[["platform", "environmental_trace", "easy_name"]].nunique().max() > 1:
        raise ValueError(f"the runs compared with {case_runs.easy_name.iloc[0]} use different inputs")


def load_jobs(folder: Path) -> pd.DataFrame:
    return cats.load(folder / "out_jobs.csv")


def measure_run(run: pd.Series, easy: pd.DataFrame, machine: dict, signals: dict[str, dict]) -> list[dict]:
    """The rows of one policy run, one per footprint signal. The delay is the same in both."""
    policy = load_jobs(run.folder)
    cats.check_schedule(policy, easy, machine["nodes"])
    description = run.drop(PATH_COLUMNS).to_dict()
    delay = measure_delay(run, easy, policy)
    return [
        description | {"signal": name} | delay | measure_saving(easy, policy, machine, name, signal)
        for name, signal in signals.items()
    ]


def measure_delay(run: pd.Series, easy: pd.DataFrame, policy: pd.DataFrame) -> dict:
    """The delay a policy run cost against EASY: on average, by origin, in the most delayed work and per job."""
    paired = dm.pair_jobs_with_easy(easy, policy)
    decisions = delay_decisions.read_decisions(run.policy, run.folder, paired)
    return (
        {"awrt_change_h": dm.compute_awrt_change_h(paired)}
        | dm.split_awrt_change(paired, decisions)
        | measure_most_delayed_work(paired)
        | {
            "largest_delay_h": dm.compute_largest_delay_h(paired),
            "bounded_slowdown_ratio": compute_slowdown_ratio(easy, policy),
            "moved_context_pct": 100 * dm.compute_share_of_moved_context(easy, policy),
        }
    )


def measure_most_delayed_work(paired: pd.DataFrame) -> dict:
    return {
        f"delayed_above_{hours}h_pct": 100 * dm.compute_share_delayed_above(paired, hours) for hours in THRESHOLDS_H
    }


def compute_slowdown_ratio(easy: pd.DataFrame, policy: pd.DataFrame) -> float:
    """Mean bounded slowdown of the replay jobs under the policy, over the one under EASY."""
    return helpers.performance(policy)["bounded_slowdown"] / helpers.performance(easy)["bounded_slowdown"]


def measure_saving(easy: pd.DataFrame, policy: pd.DataFrame, machine: dict, name: str, signal: dict) -> dict:
    """What a policy run saved of the EASY footprint, in %, in kg CO2eq or L, and in % by time scale."""
    easy_total = compute_footprint(easy, machine, name, signal)
    saving = easy_total - compute_footprint(policy, machine, name, signal)
    by_scale = fs.compute_saving_by_scale(easy, policy, machine, fs.split_signal_by_time_scale(signal), easy_total)
    return {
        "jobs_saving_pct": compute_jobs_saving_pct(easy, policy, signal),
        "saving_pct": 100 * saving / easy_total,
        "saving_kg_or_l": saving * REPORTED_PER_UNIT[name],
    } | {f"saving_{scale}_pct": scale_saving for scale, scale_saving in by_scale.items()}


def compute_jobs_saving_pct(easy: pd.DataFrame, policy: pd.DataFrame, signal: dict) -> float:
    """What the replay jobs saved of their own footprint, without idle nodes and context jobs."""
    return 100 * (1 - compute_jobs_exposure(policy, signal) / compute_jobs_exposure(easy, signal))


def compute_jobs_exposure(jobs: pd.DataFrame, signal: dict) -> float:
    """Sum of nodes x integral of the intensity over the replay jobs. Their footprint is this times the busy power."""
    replay = jobs[~jobs.is_context]
    return float(
        replay.requested_number_of_resources @ helpers.integral(signal, replay.starting_time, replay.finish_time)
    )


def compute_footprint(jobs: pd.DataFrame, machine: dict, name: str, signal: dict) -> float:
    """Footprint of the whole machine over the horizon, in g CO2eq (carbon) or L (water)."""
    return helpers.physical_totals(jobs, machine, {name: signal}, HORIZON_SECONDS)[TOTAL_KEYS[name]]


# --- Command line -------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML, such as experiments/ccgrid27.toml")
    parser.add_argument("outputs", type=Path, help="the folder with one subfolder per run")
    parser.add_argument("output_dir", type=Path, help="a new directory for runs.csv")
    parser.add_argument(
        "--facility",
        choices=FACILITIES,
        default="grid",
        help="the scenario the footprint is counted in (default %(default)s, as simulated)",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists")
    return args


def main() -> None:
    args = parse_arguments()
    metrics = measure_campaign(locate_policy_runs(args.campaign, args.outputs), args.facility)
    args.output_dir.mkdir(parents=True)
    metrics.to_csv(args.output_dir / "runs.csv", index=False)


if __name__ == "__main__":
    main()
