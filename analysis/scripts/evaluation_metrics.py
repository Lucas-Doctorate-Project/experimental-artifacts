"""Evaluation metrics of a campaign: each policy run against EASY, and the policies against each other.

Writes two tables to a new directory:

- runs.csv, one row per policy run and footprint signal (carbon, water): the
  delay the run cost (ΔWRT, its held and queue parts, the area with extra
  delay above 6, 12 and 24 h, bounded slowdown), the footprint it saved (total,
  by time scale and the context jobs' part), its exchange rates, the share of
  the context jobs' area it moved and, with --ceiling, the fraction of T3 it
  captured at its own ΔWRT;
- comparisons.csv, one row per policy run and other policy curve of the same
  case and signal, with the gap to that curve at the run's ΔWRT.

With --offline, every case also gets the "offline" curve, one run per budget of
offline_shifting.BUDGET_HOURS (delay_limit_h is the budget). It is the EASY
schedule with its replay jobs moved after the fact, with their real runtimes,
into cleaner free capacity, each by at most the budget and context jobs fixed.
The shift is optimized on the signal measured, so carbon and water rows come
from different schedules. It has no decision log, so its hold and queue are NaN.
Comparisons and aggregates read it like any policy curve.

Footprints are those of the grid, as the campaigns simulated them (PUE 1, WUE
0). With --facility they are those of a facility scenario of
helpers.load_signals, per kWh of IT energy with the country's PUE and on-site
WUE, and the fraction of T3 uses T3's curve of the same facility. Both tables
name the facility, so run once per facility, into separate directories.

A case is a workload in a window. A curve joins the runs of one policy that
differ only in how much delay they allow: the delay limit, the delay price,
the smoothing factor or, for EASY-CC, the withheld nodes. delay_metrics,
footprint_scales and frontier_metrics define the metrics.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/evaluation_metrics.py \\
      experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/evaluation \\
      --ceiling analysis/ceiling/t3_capacity.csv --facility economizer

The campaign's prepare script writes runs.csv, which says which policy each
run is, to experiments/options/<campaign>/. --increment adds the runs of a
campaign written as an increment of this one (write_campaign_files with base,
in prepare_victor_masters_final.py), paired with this campaign's EASY runs.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import cats
import delay_metrics as dm
import footprint_scales as fs
import frontier_metrics as fm
import helpers
import offline_shifting as osh

# Footprints over 37 days, as for the original campaigns and in ccgrid27_data.py.
HORIZON_SECONDS = 37 * 86400
TOTAL_KEYS = {"carbon": "carbon_g", "water": "water_l"}
# The delay limits of the policies (decision 6 of the metrics plan).
THRESHOLDS_H = (6, 12, 24)
DECISION_READERS = {"CATS": dm.read_cats_admissions_from_log, "EASY-CR": dm.read_window_decisions_from_log}
CASE_KEYS = ["workload", "zone", "window"]
CURVE_KEYS = [*CASE_KEYS, "signal", "curve"]
# Settings only some campaigns describe, empty in the others' runs.csv.
OPTIONAL_COLUMNS = [
    "delay_price", "delay_price_lambda", "price_queue_delay", "delay_price_sigma", "withheld_nodes", "dirty_fraction",
    "score_signal",
]  # fmt: skip
JOINT_COLUMNS = ["signal_alpha", "signal_sigma", "signal_weight"]
DESCRIPTION_COLUMNS = [
    "name", "easy_name", "config", "policy", "curve", "forecast",
    "delay_limit_h", "smoothing_factor", "score_idle_watts", *OPTIONAL_COLUMNS, *CASE_KEYS, "facility",
]  # fmt: skip
NO_CEILING = {
    "ceiling_reduction": np.nan,
    "ceiling_fraction_reachable": np.nan,
    "ceiling_fraction_guaranteed": np.nan,
}
COMPARISON_COLUMNS = [
    "name", *CASE_KEYS, "signal", "facility", "curve", "reference_curve",
    "delta_wrt_h", "saving_pct", "reference_saving_pct", "gap_pp",
]  # fmt: skip


# --- Which runs to compare ----------------------------------------------------


def locate_policy_runs(
    campaign_path: Path, outputs: Path, increments: Sequence[tuple[Path, Path]] = ()
) -> pd.DataFrame:
    """One row per policy run: its row of helpers.read_campaign_runs, delay limit in hours, curve and EASY run.

    increments holds the campaign TOML and outputs folder of each increment of this campaign, whose runs
    join this campaign's, so every curve is compared with every other and paired with the same EASY run.
    Example: locate_policy_runs(Path("experiments/ccgrid27.toml"), Path("analysis/outputs/ccgrid27")).
    """
    tables = []
    for path, folder in [(campaign_path, outputs), *increments]:
        runs = helpers.read_campaign_runs(path)
        tables.append(runs.assign(folder=[folder / name for name in runs.name]))
    # A column only newer campaigns describe is empty in the older ones' runs.
    runs = pd.concat(tables, ignore_index=True).fillna("")
    if runs.name.duplicated().any():
        raise ValueError(f"runs listed twice: {sorted(set(runs.name[runs.name.duplicated()]))[:5]}")
    runs = runs.assign(**{column: runs.get(column, "") for column in OPTIONAL_COLUMNS})
    runs["delay_limit_h"] = pd.to_numeric(runs.delay_limit_s.replace("", np.nan)) / 3600
    runs["curve"] = runs.apply(name_policy_curve, axis=1)
    return attach_easy_runs(runs)


def name_policy_curve(run: pd.Series) -> str:
    """The curve of a run, from its policy, forecast, score idle power, dirty fraction and score signal.

    Example: 'EASY-CR known_future idle 10 W', 'EASY-CC known_future q 0.25',
    'CATS previous_day water' (a policy scheduling on water; carbon, the default, is not named),
    'EASY-CR known_future idle 10 W delay price' (M1: its score differs from EASY-CR's without it, so it is
    its own curve, along which λ moves), 'EASY-CR known_future idle 10 W delay price queue price' (M1 with
    price_queue_delay), 'EASY-CR previous_day idle 10 W delay price queue price past sigma' (M1 priced on the
    σ of the 28 days before the window: the window's σ, unnamed, gives other prices at the same λ).
    Each mixed weight has a separate curve. The relative weight is fixed across windows.
    The delay limit, the delay price, the smoothing factor and the withheld
    nodes are left out, because they move a run along its policy's curve.
    """
    idle = f"idle {run.score_idle_watts} W" if run.score_idle_watts else ""
    dirty = f"q {run.dirty_fraction}" if run.get("dirty_fraction") else ""
    signal = run.get("score_signal") if run.get("score_signal") == "water" else ""
    if run.get("score_signal") == "mixed":
        alpha = float(run["signal_alpha"])
        if not 0 < alpha < 1:
            raise ValueError("mixed decision signal requires 0 < signal_alpha < 1")
        signal = f"mixed alpha {alpha}"
    priced = "delay price" if pd.notna(run.get("delay_price")) and str(run.get("delay_price")) != "" else ""
    queue = "queue price" if str(run.get("price_queue_delay")).lower() == "true" else ""
    sigma = "past sigma" if run.get("delay_price_sigma") == "past" else ""
    return " ".join(part for part in (run.policy, run.forecast, idle, dirty, signal, priced, queue, sigma) if part)


def attach_easy_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """The policy runs, each with the name and folder of the EASY run of its workload and window."""
    easy = runs.loc[runs.policy == "EASY", [*CASE_KEYS, "name", "folder"]]
    easy = easy.rename(columns={"name": "easy_name", "folder": "easy_folder"})
    policies = runs.loc[runs.policy != "EASY"].merge(easy, on=CASE_KEYS, how="left", validate="many_to_one")
    if policies.easy_name.isna().any():
        raise ValueError("some policy runs have no EASY run in their workload and window")
    return policies


# --- Metrics of each run ------------------------------------------------------


def compute_run_metrics(runs: pd.DataFrame, ceiling: pd.DataFrame | None, offline: bool = False) -> pd.DataFrame:
    """One row per policy run and footprint signal. ceiling is t3_capacity.csv, or None to skip T3.

    With offline, each case also gets the rows of the offline shift of its EASY run.
    """
    rows = []
    for _, case_runs in runs.groupby(CASE_KEYS):
        rows += measure_case(case_runs, ceiling, offline)
        print(case_runs.easy_name.iloc[0], flush=True)
    return pd.DataFrame(rows)


def measure_case(case_runs: pd.DataFrame, ceiling: pd.DataFrame | None, offline: bool = False) -> list[dict]:
    """Metrics of the policy runs of one workload in one window, all against the same EASY run."""
    if case_runs[["platform", "environmental_trace", "easy_name"]].nunique().max() > 1:
        raise ValueError(f"the runs of {case_runs.easy_name.iloc[0]} use different inputs")
    first = case_runs.iloc[0]
    machine = helpers.platform(first.platform)
    easy = cats.load(first.easy_folder / "out_jobs.csv")
    signals = prepare_signals(first.environmental_trace, first.facility)
    rows = []
    for _, run in case_runs.iterrows():
        policy = cats.load(run.folder / "out_jobs.csv")
        rows += measure_run(run, easy, policy, machine, signals, ceiling)
    if offline:
        rows += measure_offline(first, easy, machine, signals, ceiling)
    return rows


def measure_offline(first: pd.Series, easy, machine: dict, signals: dict, ceiling: pd.DataFrame | None) -> list[dict]:
    """The rows of the offline curve of a case, one per signal and budget, each from the schedule shifted on that signal.

    first is any policy run of the case, which gives its workload, window and facility.
    """
    rows = []
    for name, prepared in signals.items():
        for budget in osh.BUDGET_HOURS:
            starts, _ = osh.shift_jobs(easy, prepared["signal"], machine, HORIZON_SECONDS, budget)
            shifted = easy.assign(
                starting_time=starts,
                finish_time=starts + easy.execution_time,
                waiting_time=starts - easy.submission_time,
            )
            run = describe_offline_run(first, budget)
            rows += measure_run(run, easy, shifted, machine, {name: prepared}, ceiling)
    return rows


def describe_offline_run(first: pd.Series, budget_h: int) -> pd.Series:
    """The description of an offline run, as locate_policy_runs describes a policy run. The budget is its delay limit."""
    description = dict.fromkeys(DESCRIPTION_COLUMNS, "")
    description |= first[[*CASE_KEYS, "facility", "easy_name"]].to_dict()
    return pd.Series(
        description
        | {
            "name": f"offline_{budget_h:02d}h_{first.easy_name}",
            "policy": "offline",
            "curve": "offline",
            "delay_limit_h": float(budget_h),
        }
    )


def prepare_signals(trace_path: str, facility: str) -> dict[str, dict]:
    """Per footprint signal of a window in a facility: the 15-minute signal, its time-scale parts and its hourly means."""
    return {
        name: {
            "signal": signal,
            "parts": fs.split_signal_by_time_scale(signal),
            "hourly": fm.average_signal_by_hour(signal),
        }
        for name, signal in helpers.load_signals(trace_path, None if facility == "grid" else facility).items()
    }


def measure_run(run, easy, policy, machine, signals, ceiling) -> list[dict]:
    """The rows of one policy run, one per footprint signal. The delay is the same in both."""
    description = run[DESCRIPTION_COLUMNS].to_dict()
    for key in JOINT_COLUMNS:
        if key in run:
            description[key] = run[key]
    delay = measure_delay(easy, policy, read_held_jobs(run, easy, policy))
    delay["context_moved_area_share"] = fm.compute_context_moved_area_share(easy, policy)
    rows = []
    for name, prepared in signals.items():
        footprint = measure_footprint(easy, policy, machine, name, prepared)
        if ceiling is None:
            position = NO_CEILING
        else:
            curve = select_ceiling_curve(ceiling, run, name)
            position = measure_ceiling(easy, policy, prepared["hourly"], curve, delay["delta_wrt_h"])
        rows.append(description | {"signal": name} | delay | footprint | position)
    return rows


def read_held_jobs(run: pd.Series, easy: pd.DataFrame, policy: pd.DataFrame) -> pd.DataFrame | None:
    """Jobs the policy held on purpose, from its decision log. None for a policy without a log, such as EASY-CB.

    EASY-CC logs where it withheld nodes, not whom it held, so its holds also need both schedules.
    """
    if run.policy == "EASY-CC":
        blocks = dm.read_capacity_blocks_from_log(run.folder)
        return dm.select_held_jobs(dm.select_capacity_holds(dm.pair_jobs_with_easy(easy, policy), blocks))
    reader = DECISION_READERS.get(run.policy)
    return None if reader is None else dm.select_held_jobs(reader(run.folder))


def measure_delay(easy: pd.DataFrame, policy: pd.DataFrame, held: pd.DataFrame | None) -> dict:
    """The delay a policy run cost against EASY. Hold and queue are NaN without a decision log."""
    easy_service, policy_service = helpers.performance(easy), helpers.performance(policy)
    delta_wrt_h = (
        policy_service["weighted_response_seconds"] - easy_service["weighted_response_seconds"]
    ) / dm.SECONDS_PER_HOUR
    paired = dm.pair_jobs_with_easy(easy, policy)
    split = (
        {"hold_h": np.nan, "queue_h": np.nan}
        if held is None
        else dm.split_delay_into_hold_and_queue(paired, dm.compute_hold_h(paired, held))
    )
    shares = {f"area_share_above_{h}h": dm.compute_area_share_above(paired, h) for h in THRESHOLDS_H}
    return {
        "delta_wrt_h": delta_wrt_h,
        "hold_h": split["hold_h"],
        "queue_h": split["queue_h"],
        **shares,
        "bounded_slowdown": policy_service["bounded_slowdown"],
        "easy_bounded_slowdown": easy_service["bounded_slowdown"],
    }


def measure_footprint(easy: pd.DataFrame, policy: pd.DataFrame, machine: dict, name: str, prepared: dict) -> dict:
    """Footprint saving of a policy run against EASY, total, by time scale and the context jobs' part, in % of the EASY footprint."""
    signals = {name: prepared["signal"]}
    easy_total = helpers.physical_totals(easy, machine, signals, HORIZON_SECONDS)[TOTAL_KEYS[name]]
    policy_total = helpers.physical_totals(policy, machine, signals, HORIZON_SECONDS)[TOTAL_KEYS[name]]
    by_scale = fs.compute_saving_by_scale(easy, policy, machine, prepared["parts"], easy_total)
    return {
        "saving_pct": 100 * (1 - policy_total / easy_total),
        **{f"saving_{scale}_pct": saving for scale, saving in by_scale.items()},
        "context_saving_pct": compute_context_saving_pct(easy, policy, machine, prepared["signal"], easy_total),
    }


def compute_context_saving_pct(easy, policy, machine: dict, signal: dict, easy_total: float) -> float:
    """The part of the saving that came from moving context jobs, in % of the EASY footprint.

    Idle power is the same in both runs, so the saving is the sum of each job's
    emission change (helpers.emission_change), and saving_pct minus this part is
    the saving of the replay jobs alone. It does not undo what moving the
    context jobs did to the replay jobs, which ran on the nodes they left.
    """
    if not easy.job_id.equals(policy.job_id):
        raise ValueError("EASY and the policy list different jobs, or in a different order")
    change = helpers.emission_change(easy, policy, machine, signal)
    return float(-100 * change[easy.is_context.to_numpy()].sum() / easy_total)


def select_ceiling_curve(ceiling: pd.DataFrame, run: pd.Series, signal_name: str) -> pd.DataFrame:
    """The rows of t3_capacity.csv for the run's window, workload, signal and facility.

    Empty for a workload T3 does not cover, such as Trinity. Refuses a covered
    workload without a curve in this window and signal, a table from another campaign.
    """
    curve = ceiling.loc[
        (ceiling.intensity_trace == f"{run.zone}_{run.window}")
        & (ceiling.facility == run.facility)
        & (ceiling.signal == signal_name)
        & (ceiling.workload == run.workload)
    ]
    if curve.empty and run.workload in set(ceiling.workload):
        raise ValueError(f"T3 has no {run.facility} {signal_name} curve for {run.workload} in {run.zone}_{run.window}")
    return curve


def measure_ceiling(easy, policy, hourly_signal: dict, curve: pd.DataFrame, delay_h: float) -> dict:
    """The policy's reduction on T3's base and the fraction of T3 it captured. NaN where T3 has no curve."""
    if curve.empty:
        return NO_CEILING  # no T3 for this workload or window, such as Trinity
    check_ceiling_matches_easy(curve, easy, hourly_signal)
    reduction = fm.compute_reduction_on_ceiling_base(easy, policy, hourly_signal)
    over_reachable, over_guaranteed = fm.compute_ceiling_fraction(reduction, delay_h, curve)
    return {
        "ceiling_reduction": reduction,
        "ceiling_fraction_reachable": over_reachable,
        "ceiling_fraction_guaranteed": over_guaranteed,
    }


def check_ceiling_matches_easy(curve: pd.DataFrame, easy: pd.DataFrame, hourly_signal: dict) -> None:
    """Refuse a T3 curve computed from another EASY run than this campaign's, which bounds another schedule."""
    if not np.isclose(curve.at_easy.iloc[0], fm.compute_busy_weighted_intensity(easy, hourly_signal), rtol=1e-6):
        raise ValueError("t3_capacity.csv was computed from another EASY run than this campaign's")


# --- Rates and comparisons, from the runs of each case ------------------------


def add_exchange_rates(metrics: pd.DataFrame) -> pd.DataFrame:
    """metrics with each run's average exchange rate and the marginal rate of the step of its curve ending at it."""
    average = [
        fm.compute_average_exchange_rate(saving, delay_h)
        for saving, delay_h in zip(metrics.saving_pct, metrics.delta_wrt_h)
    ]
    marginal = pd.concat([compute_curve_marginal_rates(runs) for _, runs in metrics.groupby(CURVE_KEYS)])
    return metrics.assign(average_rate_pp_per_h=average, marginal_rate_pp_per_h=marginal)


def compute_curve_marginal_rates(runs: pd.DataFrame) -> pd.Series:
    """Marginal rate of each run of one curve, indexed like runs."""
    curve = fm.build_policy_curve(as_curve_points(runs).assign(row=runs.index))
    rates = fm.compute_marginal_exchange_rates(curve)
    is_run = curve.row.notna()  # the curve's first point is EASY
    return pd.Series(rates[is_run].to_numpy(), index=curve.row[is_run].astype(int).to_numpy())


def as_curve_points(runs: pd.DataFrame) -> pd.DataFrame:
    """Rows of the metrics table as points of frontier_metrics, which call ΔWRT delay_h."""
    return runs.assign(delay_h=runs.delta_wrt_h)


def compute_case_comparisons(metrics: pd.DataFrame) -> pd.DataFrame:
    """Each run against every other policy curve of its case and signal, at the run's own ΔWRT."""
    tables = []
    for _, case in metrics.groupby([*CASE_KEYS, "signal"]):
        for reference_name, reference_runs in case.groupby("curve"):
            reference = fm.build_policy_curve(as_curve_points(reference_runs))
            others = as_curve_points(case.loc[case.curve != reference_name])
            tables.append(fm.compare_at_equal_delay(reference, others).assign(reference_curve=reference_name))
    if not tables:
        return pd.DataFrame(columns=COMPARISON_COLUMNS)
    return pd.concat(tables, ignore_index=True)[COMPARISON_COLUMNS]


# --- Command line -------------------------------------------------------------


def write_tables(metrics: pd.DataFrame, comparisons: pd.DataFrame, output_dir: Path) -> None:
    """runs.csv and comparisons.csv in a new directory, so an earlier result is never overwritten."""
    output_dir.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(output_dir / "runs.csv", index=False)
    comparisons.to_csv(output_dir / "comparisons.csv", index=False)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML, such as experiments/ccgrid27.toml")
    parser.add_argument("outputs", type=Path, help="the folder with one subfolder per run")
    parser.add_argument("output_dir", type=Path, help="a new directory for runs.csv and comparisons.csv")
    parser.add_argument("--ceiling", type=Path, help="t3_capacity.csv computed from this campaign's EASY runs")
    parser.add_argument(
        "--facility",
        choices=("grid", *helpers.FACILITY_SCENARIOS),
        default="grid",
        help="the footprint's facility scenario (default %(default)s, the grid as simulated)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="add the offline shift of each EASY run as a curve, one run per budget (slow)",
    )
    parser.add_argument(
        "--increment",
        nargs=2,
        type=Path,
        action="append",
        default=[],
        metavar=("CAMPAIGN", "OUTPUTS"),
        help="an increment of the campaign and its outputs folder, whose runs join the campaign's (repeatable)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    runs = locate_policy_runs(args.campaign, args.outputs, args.increment).assign(facility=args.facility)
    ceiling = pd.read_csv(args.ceiling) if args.ceiling else None
    metrics = add_exchange_rates(compute_run_metrics(runs, ceiling, args.offline))
    write_tables(metrics, compute_case_comparisons(metrics), args.output_dir)


if __name__ == "__main__":
    main()
