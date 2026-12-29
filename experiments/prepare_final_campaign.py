"""Prepare the final campaign of Victor Lima's master's thesis.

Usage, from any directory, once for each part:

    python experiments/prepare_final_campaign.py final-campaign

The campaign has parts (list_parts), so that one can run while another waits for a
decision. Each part has its own EASY runs and is generated, run and measured alone:

- final-campaign: every policy on the two busy Mustang workloads, in the 36 windows
  of intensities/windows.csv, and some of them, with the same settings, on the 13
  lighter workloads, in 12 of those windows;
- final-campaign-easy-cc-ahead: EASY-CC planning ahead, on the lighter workloads;
- final-campaign-lighter-signals: CATS and EASY-CB on the lighter workloads, and the
  four policies there scheduling on water and on the joint signal;
- final-campaign-delay-price: EASY-CR with a delay price, on the busy workloads.

The values each policy takes are the constants below. Change them before
generating: the script refuses to replace a part.

It writes, under experiments/, for a part called NAME:

- NAME.toml, and NAME-pilot.toml with one window of each study;
- options/NAME/, the Batsched options of each run, the history files, and
  runs.csv, which describes every run for analysis/scripts/evaluation_metrics.py.

These files are large and follow from this script, so they are not committed.
"""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from policy_options import Config, RunInputs, build_options
from prepare_cats import EXPERIMENTS
from prepare_ccgrid27 import BUSY_WATTS, write_campaign
from window_signals import (
    SIGNALS, build_previous_day_history, build_seven_day_history, name_window, read_past_hourly_means, read_windows,
    write_signals,
)  # fmt: skip

NAME = "final-campaign"
WORKLOADS = EXPERIMENTS.parent / "workloads"
BUSY_WORKLOADS = ("ccgrid27/mustang-slack.json", "ccgrid27/mustang-stress.json")
MACHINE = "mustang"
HOUR = 3600

FORECASTS = {"known_future": "kf", "previous_day": "pd", "seven_day_mean": "m7"}
SMOOTHING_FACTORS = (0.3, 0.5, 0.8)
# Fixed before the campaign ran. They are three points of one curve, not candidates to choose from.
EXEMPT_WALLTIMES_H = (0, 1, 4)
DELAY_LIMITS_H = (6, 12, 24)
# Only EASY-CR reads the idle power when it decides. Idle nodes are off, or on at half of the busy power.
IDLE_OFF_WATTS = 10
IDLE_ON_WATTS = BUSY_WATTS[MACHINE] // 2
# By include_queue_delay. Chosen for the delays that they lead to, not for the savings, in a pilot on 12 windows that do
# not overlap those of the campaign. With the delay of the queue, each value delays the jobs about a third of the one
# before, and 0.1 would be EASY. Without it, the two values lead to about the same delays as 0.01 and 0.03 with it.
DELAY_PRICE_LAMBDAS = {True: (0.01, 0.03, 0.06), False: (0.03, 0.1)}
# By plan_ahead. Without it, EASY-CC delays jobs less with the same number of nodes, so one more point brings its curve
# closer to the delays of the other.
WITHHELD_NODES = {True: (50, 100, 200), False: (50, 100, 200, 400)}
DIRTY_FRACTION = 0.25
# The weight of carbon in the joint signal of carbon and water. 0 is water alone and 1 is carbon alone.
JOINT_ALPHAS = (0.25, 0.5, 0.75)
# The configurations that also schedule on water and on the joint signal, by their names with the known future.
MULTI_SIGNAL_CONFIGS = (
    "easy-cb_a050", "easy-cr_kf_h06", "easy-cr_kf_h06_l0.03_queue", "cats_kf_h06", "easy-cc_kf_r100_current",
)  # fmt: skip
# The configurations that also run on the lighter workloads, by their names with the known future: a policy that delays
# jobs and one that withholds nodes. EASY-CC planning ahead is a part of its own.
LIGHTER_WORKLOAD_CONFIGS = (
    "easy-cr_kf_h06", "easy-cr_kf_h12", "easy-cr_kf_h24",
    "easy-cc_kf_r50_current", "easy-cc_kf_r100_current", "easy-cc_kf_r200_current",
)  # fmt: skip
# The choice of the signal changes the footprints more on a machine that is less busy, so these run there too: the
# policies missing above, on carbon, and one configuration of each policy on water and on the joint signal, with equal
# weights.
LIGHTER_WORKLOAD_SIGNAL_CONFIGS = (
    "cats_kf_h06", "cats_kf_h12", "cats_kf_h24", "easy-cb_a050", "easy-cb_day_e0h",
    "easy-cb_a050_water", "easy-cr_kf_h06_water", "cats_kf_h06_water", "easy-cc_kf_r100_current_water",
    "easy-cb_a050_joint0.5", "easy-cr_kf_h06_joint0.5", "cats_kf_h06_joint0.5", "easy-cc_kf_r100_current_joint0.5",
)  # fmt: skip
LIGHTER_WORKLOAD_AHEAD_CONFIGS = ("easy-cc_kf_r50_ahead", "easy-cc_kf_r100_ahead", "easy-cc_kf_r200_ahead")

# What every run is compared with, so each study has it.
EASY = Config("easy", "EASY")

# The settings of a Config that become columns of runs.csv under their own names.
SETTING_COLUMNS = (
    "signal_alpha", "delay_limit_s", "score_idle_watts", "delay_price_lambda", "include_queue_delay", "withheld_nodes",
    "dirty_fraction", "plan_ahead", "backfill_reference", "smoothing_factor", "exempt_walltime_s",
)  # fmt: skip


# --- Parts and studies --------------------------------------------------------


@dataclass(frozen=True)
class Study:
    """Every one of these configurations on every workload in every window. Workloads are paths in workloads/."""

    configs: list[Config]
    workloads: list[str]
    windows: list[dict[str, str]]


def list_parts(windows: list[dict[str, str]]) -> dict[str, list[Study]]:
    """The studies of each part, by the name of the part. No policy run is in two parts."""
    configs = list_configs()
    priced = [config for config in configs if config.delay_price_lambda is not None]
    return {
        NAME: [
            study_busy_workloads([config for config in configs if config not in priced], windows),
            study_lighter_workloads(LIGHTER_WORKLOAD_CONFIGS, windows),
        ],
        f"{NAME}-easy-cc-ahead": [study_lighter_workloads(LIGHTER_WORKLOAD_AHEAD_CONFIGS, windows)],
        f"{NAME}-lighter-signals": [study_lighter_workloads(LIGHTER_WORKLOAD_SIGNAL_CONFIGS, windows)],
        f"{NAME}-delay-price": [study_busy_workloads([EASY, *priced], windows)],
    }


def study_busy_workloads(configs: list[Config], windows: list[dict[str, str]]) -> Study:
    return Study(configs, list(BUSY_WORKLOADS), windows)


def study_lighter_workloads(known_future_names: tuple[str, ...], windows: list[dict[str, str]]) -> Study:
    """EASY and these configurations, with every forecast and the settings that the busy workloads use."""
    configs = [EASY, *pick_configs(list_configs(), known_future_names)]
    return Study(configs, list_lighter_workloads(), choose_middle_windows(windows))


def list_lighter_workloads() -> list[str]:
    with (WORKLOADS / "lighter/lighter.csv").open() as stream:
        return [f"lighter/{row['workload']}.json" for row in csv.DictReader(stream)]


def choose_middle_windows(windows: list[dict[str, str]]) -> list[dict[str, str]]:
    """The middle one, by date, of the windows of each zone and season."""
    groups = defaultdict(list)
    for window in sorted(windows, key=lambda window: window["start_date"]):
        groups[window["zone"], window["season"]].append(window)
    middle = [group[len(group) // 2] for group in groups.values()]
    return sorted(middle, key=name_window)


# --- Configurations -----------------------------------------------------------


def list_configs() -> list[Config]:
    configs = [EASY, *list_easy_cb_configs()]
    for forecast in FORECASTS:
        configs += list_delay_limit_configs(forecast)
        configs += [build_idle_on_config(forecast)]
        configs += list_delay_price_configs(forecast)
        configs += list_easy_cc_configs(forecast)
    return configs + list_signal_configs(configs)


def list_easy_cb_configs() -> list[Config]:
    """EASY-CB against its moving average, and against the mean of the past day.

    With the second, jobs up to some requested walltime always backfill.
    """
    moving_average = [
        Config(f"easy-cb_a{factor * 100:03.0f}", "EASY-CB", smoothing_factor=factor) for factor in SMOOTHING_FACTORS
    ]
    past_day = [
        Config(f"easy-cb_day_e{hours}h", "EASY-CB", backfill_reference="past_day_mean", exempt_walltime_s=hours * HOUR)
        for hours in EXEMPT_WALLTIMES_H
    ]
    return moving_average + past_day


def list_delay_limit_configs(forecast: str) -> list[Config]:
    """EASY-CR and CATS at each delay limit."""
    configs = []
    for hours in DELAY_LIMITS_H:
        label, limit = f"{FORECASTS[forecast]}_h{hours:02}", hours * HOUR
        configs += [
            Config(f"easy-cr_{label}", "EASY-CR", forecast, delay_limit_s=limit, score_idle_watts=IDLE_OFF_WATTS),
            Config(f"cats_{label}", "CATS", forecast, delay_limit_s=limit),
        ]
    return configs


def build_idle_on_config(forecast: str) -> Config:
    """EASY-CR at 6 h, deciding as if the idle nodes stayed on."""
    return Config(
        f"easy-cr_{FORECASTS[forecast]}_h06_idle{IDLE_ON_WATTS}", "EASY-CR", forecast,
        delay_limit_s=6 * HOUR, score_idle_watts=IDLE_ON_WATTS,
    )  # fmt: skip


def list_signal_configs(configs: list[Config]) -> list[Config]:
    """MULTI_SIGNAL_CONFIGS, with every forecast, scheduling on water and on the joint signal instead of carbon."""
    return [variant for config in pick_configs(configs, MULTI_SIGNAL_CONFIGS) for variant in vary_signal(config)]


def pick_configs(configs: list[Config], known_future_names: tuple[str, ...]) -> list[Config]:
    """The configurations with these names, and the same ones with the other forecasts."""
    by_name = {config.name: config for config in configs}
    names = {name.replace("_kf_", f"_{short}_"): None for name in known_future_names for short in FORECASTS.values()}
    return [by_name[name] for name in names]


def vary_signal(config: Config) -> list[Config]:
    """A configuration that schedules on carbon, scheduling on water and on the joint signal."""
    water = replace(config, name=f"{config.name}_water", signal="water")
    joint = [
        replace(config, name=f"{config.name}_joint{alpha}", signal="joint", signal_alpha=alpha)
        for alpha in JOINT_ALPHAS
    ]
    return [water, *joint]


def list_delay_price_configs(forecast: str) -> list[Config]:
    """EASY-CR at 6 h with an explicit price for the delay, with and without the delay of the queue."""
    return [
        Config(
            f"easy-cr_{FORECASTS[forecast]}_h06_l{price}" + ("_queue" if queue else ""), "EASY-CR", forecast,
            delay_limit_s=6 * HOUR, score_idle_watts=IDLE_OFF_WATTS,
            delay_price_lambda=price, include_queue_delay=queue,
        )
        for queue in (False, True)
        for price in DELAY_PRICE_LAMBDAS[queue]
    ]  # fmt: skip


def list_easy_cc_configs(forecast: str) -> list[Config]:
    """EASY-CC withholding nodes ahead of the dirty blocks, or only while one runs."""
    return [
        Config(
            f"easy-cc_{FORECASTS[forecast]}_r{nodes}_{'ahead' if ahead else 'current'}", "EASY-CC", forecast,
            withheld_nodes=nodes, dirty_fraction=DIRTY_FRACTION, plan_ahead=ahead,
        )
        for ahead in (True, False)
        for nodes in WITHHELD_NODES[ahead]
    ]  # fmt: skip


# --- Runs ---------------------------------------------------------------------


def write_run(config: Config, workload: str, window: dict, inputs: RunInputs, options_dir: Path) -> tuple[dict, dict]:
    """Write the options of one run and return its entry in the campaign file and its row of runs.csv."""
    name = f"{config.name}_{Path(workload).stem}_{name_window(window)}"
    options = build_options(config, MACHINE, inputs)
    options_file = "" if options is None else str(options_dir / f"{name}.json")
    if options is not None:
        (EXPERIMENTS / options_file).write_text(json.dumps(options, indent=2) + "\n")
    experiment = {
        "name": name,
        "workload": f"../workloads/{workload}",
        "platform": f"../workloads/platforms/{MACHINE}.xml",
        "environmental_trace": inputs.trace,
        "variant_name": config.variant,
        "variant_options": options_file,
    }
    return experiment, describe_run(name, config, options or {}, Path(workload).stem, window)


def describe_run(name: str, config: Config, options: dict, workload: str, window: dict) -> dict:
    """The run's row of runs.csv. Settings that do not apply to the policy stay empty."""
    return {
        "name": name,
        "config": config.name,
        "policy": config.policy,
        "forecast": config.forecast,
        "score_signal": None if config.policy == "EASY" else config.signal,
        **{column: getattr(config, column) for column in SETTING_COLUMNS},
        "delay_price": options.get("delay_price"),
        "workload": workload,
        "machine": MACHINE,
        "zone": window["zone"],
        "window": window["start_date"],
    }


def write_window_inputs(window: dict, options_dir: Path) -> RunInputs:
    """Write the history files of a window and gather what the options of its runs need."""
    history = options_dir / "history" / f"{name_window(window)}.csv"
    seven_day_history = history.with_stem(f"{history.stem}_m7")
    write_signals(build_previous_day_history(window), EXPERIMENTS / history)
    write_signals(build_seven_day_history(window), EXPERIMENTS / seven_day_history)
    return RunInputs(
        trace=f"../intensities/{window['file']}",
        history=str(history),
        seven_day_history=str(seven_day_history),
        past_means={signal: read_past_hourly_means(window, signal) for signal in SIGNALS},
    )


# --- Campaign -----------------------------------------------------------------


def prepare_campaign(name: str, studies: list[Study]) -> None:
    refuse_existing_campaign(name)
    options_dir = Path("options") / name
    (EXPERIMENTS / options_dir / "history").mkdir(parents=True)
    windows = {name_window(window): window for study in studies for window in study.windows}
    inputs = {key: write_window_inputs(window, options_dir) for key, window in windows.items()}
    runs, pilot = [], []
    for study in studies:
        for window in study.windows:
            window_runs = [
                write_run(config, workload, window, inputs[name_window(window)], options_dir)
                for config in study.configs
                for workload in study.workloads
            ]
            runs += window_runs
            if window is study.windows[0]:
                pilot += window_runs
    write_runs_table([row for _, row in runs], EXPERIMENTS / options_dir / "runs.csv")
    write_campaign(name, [experiment for experiment, _ in runs])
    write_campaign(f"{name}-pilot", [experiment for experiment, _ in pilot])


def refuse_existing_campaign(name: str) -> None:
    for path in (f"{name}.toml", f"{name}-pilot.toml", f"options/{name}"):
        if (EXPERIMENTS / path).exists():
            raise FileExistsError(EXPERIMENTS / path)


def write_runs_table(rows: list[dict], path: Path) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parts = list_parts(read_windows())
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("part", choices=parts, help="the part of the campaign to generate")
    name = parser.parse_args().part
    prepare_campaign(name, parts[name])


if __name__ == "__main__":
    main()
