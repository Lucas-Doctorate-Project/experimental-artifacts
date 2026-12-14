"""Prepare the EASY-CC smoke test: capacity withholding against EASY-CR (M1) and CATS.

Runs mustang-slack and mustang-stress of workloads/ccgrid27/ in DE 2019-02-04 and
PL 2020-07-20, on carbon, 16 configurations per case (64 runs):

- EASY;
- EASY-CC (capacity_withholding) with q = 0.25 of each day dirty and r = 50, 100,
  200 and 400 withheld nodes, with the known-future and the previous-day forecast;
- EASY-CC, known future, at the budget of r = 200 with q = 0.25 (1,200 node-hours
  a day) spent as r = 400 with q = 0.125 and r = 100 with q = 0.5;
- EASY-CR (green_window_scheduling, heads_behind_displacement = easy), known future,
  6 h, with delay_price = λ σ for λ in 0, 0.003, 0.01 and 0.03, σ the standard
  deviation of the hourly carbon intensity over the 28 days of arrivals (T3's
  unit, capacity_results.standardize);
- CATS, known future, 6 h.

Context jobs are non-deferrable in the workloads, so no policy delays them. The
previous-day forecast reads the window traces with their previous day, which
prepare_ccgrid27.py wrote to options/ccgrid27/history/.

Writes capacity-smoke.toml and options/capacity-smoke/, including runs.csv, which
describes every run. Run from any directory.
"""

import csv
import json
from pathlib import Path

import numpy as np

from prepare_cats import EXPERIMENTS, INTENSITIES, read_carbon

NAME = "capacity-smoke"
OPTIONS = Path("options") / NAME
HISTORY = Path("options") / "ccgrid27" / "history"
WINDOWS = ("DE_2019-02-04", "PL_2020-07-20")
WORKLOADS = ("mustang-slack", "mustang-stress")
BUSY_WATTS = 320
IDLE_WATTS = 10
SIX_HOURS = 21600
# The arrival window of T3's standardization, in 15-minute steps.
SCHEDULING_STEPS = 28 * 96

# config: (policy, variant, forecast, withheld nodes, dirty fraction, λ)
CONFIGS = {"easy": ("EASY", "easy_bf", None, None, None, None)}
for forecast, short in (("known_future", "kf"), ("previous_day", "pd")):
    for nodes in (50, 100, 200, 400):
        CONFIGS[f"easy-cc_{short}_r{nodes}_q0.25"] = ("EASY-CC", "capacity_withholding", forecast, nodes, 0.25, None)
for nodes, fraction in ((400, 0.125), (100, 0.5)):
    CONFIGS[f"easy-cc_kf_r{nodes}_q{fraction}"] = (
        "EASY-CC",
        "capacity_withholding",
        "known_future",
        nodes,
        fraction,
        None,
    )
for price in (0, 0.003, 0.01, 0.03):
    CONFIGS[f"easy-cr_kf_h06_l{price}"] = ("EASY-CR", "green_window_scheduling", "known_future", None, None, price)
CONFIGS["cats_kf_h06"] = ("CATS", "cats", "known_future", None, None, None)


def compute_hourly_std(trace: Path) -> float:
    """σ of the hourly mean carbon intensity over the 28 days of arrivals, as capacity_results.standardize."""
    carbon = read_carbon(trace)
    steps = np.array([float(carbon[t]) for t in sorted(carbon)][:SCHEDULING_STEPS])
    return float(steps.reshape(-1, 4).mean(axis=1).std())


def options(config, trace, history, sigma):
    _, variant, forecast, nodes, fraction, price = CONFIGS[config]
    if variant == "easy_bf":
        return None
    if variant == "cats":
        return {"history_file": history, "max_delay_seconds": SIX_HOURS, "forecast": forecast}
    if variant == "capacity_withholding":
        return {
            "intensity_trace": trace if forecast == "known_future" else history,
            "intensity_zone": "AS0",
            "signal": "carbon",
            "forecast": forecast,
            "withheld_nodes": nodes,
            "dirty_fraction": fraction,
        }
    return {
        "intensity_trace": trace,
        "intensity_zone": "AS0",
        "signal": "carbon",
        "planning_horizon_seconds": SIX_HOURS,
        "computing_watts": BUSY_WATTS,
        "idle_watts": IDLE_WATTS,
        "green_window_scheduling_debug": True,
        "forecast": forecast,
        "heads_behind_displacement": "easy",
        "min_relative_gain": 0.0,
        "delay_price": price * sigma,
    }


def prepare():
    campaign = EXPERIMENTS / f"{NAME}.toml"
    if campaign.exists():
        raise FileExistsError(campaign)
    (EXPERIMENTS / OPTIONS).mkdir(parents=True, exist_ok=False)
    rows, described = [], []
    for window in WINDOWS:
        trace = f"../intensities/traces/{window}.csv"
        history = str(HISTORY / f"{window}.csv")
        if not (EXPERIMENTS / history).exists():
            raise FileNotFoundError(f"run prepare_ccgrid27.py first: {history} is missing")
        sigma = compute_hourly_std(INTENSITIES / "traces" / f"{window}.csv")
        for config, (policy, variant, forecast, nodes, fraction, price) in CONFIGS.items():
            content = options(config, trace, history, sigma)
            option_file = ""
            if content is not None:
                option_file = str(OPTIONS / f"{config}_{window}.json")
                (EXPERIMENTS / option_file).write_text(json.dumps(content, indent=2) + "\n")
            for workload in WORKLOADS:
                name = f"{config}_{workload}_{window}"
                rows.append(
                    {
                        "name": name,
                        "workload": f"../workloads/ccgrid27/{workload}.json",
                        "platform": "../workloads/platforms/mustang.xml",
                        "environmental_trace": trace,
                        "variant_name": variant,
                        "variant_options": option_file,
                    }
                )
                described.append(
                    {
                        "name": name,
                        "config": config,
                        "policy": policy,
                        "forecast": forecast or "",
                        "delay_limit_s": SIX_HOURS if policy in ("EASY-CR", "CATS") else "",
                        "smoothing_factor": "",
                        "score_idle_watts": IDLE_WATTS if policy == "EASY-CR" else "",
                        "delay_price": "" if price is None else content["delay_price"],
                        "withheld_nodes": nodes or "",
                        "dirty_fraction": fraction or "",
                        "workload": workload,
                        "machine": "mustang",
                        "zone": window.split("_")[0],
                        "window": window.split("_")[1],
                    }
                )

    if len(rows) != 64:
        raise ValueError(f"expected 64 runs, got {len(rows)}")
    with (EXPERIMENTS / OPTIONS / "runs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(described[0]))
        writer.writeheader()
        writer.writerows(described)
    lines = [f'output_dir = "../analysis/outputs/{NAME}"']
    for row in rows:
        lines.extend(["", "[[experiment]]"])
        lines.extend(f"{key} = {json.dumps(value)}" for key, value in row.items())
    campaign.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    prepare()
