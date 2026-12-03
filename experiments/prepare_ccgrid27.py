"""Prepare the CCGrid 2027 campaign on the workloads aligned to local time.

Pairs the three extracts of workloads/ccgrid27/ (mustang-slack, mustang-stress, trinity)
with the 36 intensity windows and runs 12 configurations on each pair:

- EASY;
- EASY-CB (greenfilling) with smoothing factor 0.3, 0.5 and 0.8;
- EASY-CR (green_window_scheduling, heads_behind_displacement = easy) with the known-future
  forecast at delay limits of 6, 12 and 24 h, and the previous-day forecast at 6 h;
- EASY-CR at 6 h with both forecasts and idle power at a third of busy power (107 W on
  Mustang, 90 W on Trinity) in its score;
- CATS at 6 h with both forecasts.

EASY-CR always writes its decision log. Context jobs are never delayed: CATS admits them at
once, and EASY-CR starts them as soon as they fit (Batsched 3d61d14).

Writes ccgrid27-pilot.toml (one window, 36 runs), ccgrid27.toml (all 1,296 runs) and
options/ccgrid27/, including runs.csv, which describes every run, and history/, the window
traces with the previous day prepended for the previous-day forecast. Run from any directory.
"""

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from prepare_cats import EXPERIMENTS, INTENSITIES, ZONES, read_carbon

NAME = "ccgrid27"
OPTIONS = Path("options") / NAME
HISTORY = OPTIONS / "history"
PILOT_WINDOW = "DE_2019-02-04"
DAY = 86400
WORKLOADS = {
    "mustang-slack": "mustang",
    "mustang-stress": "mustang",
    "trinity": "trinity",
}
BUSY_WATTS = {"mustang": 320, "trinity": 270}
IDLE_WATTS = 10


def idle_third(machine):
    return round(BUSY_WATTS[machine] / 3)


# config: (policy, variant, forecast, delay limit in s, smoothing factor, idle watts in the score)
CONFIGS = {
    "easy": ("EASY", "easy_bf", None, None, None, None),
    "easy-cb_a030": ("EASY-CB", "greenfilling", None, None, 0.3, None),
    "easy-cb_a050": ("EASY-CB", "greenfilling", None, None, 0.5, None),
    "easy-cb_a080": ("EASY-CB", "greenfilling", None, None, 0.8, None),
    "easy-cr_kf_h06": ("EASY-CR", "green_window_scheduling", "known_future", 21600, None, IDLE_WATTS),
    "easy-cr_kf_h12": ("EASY-CR", "green_window_scheduling", "known_future", 43200, None, IDLE_WATTS),
    "easy-cr_kf_h24": ("EASY-CR", "green_window_scheduling", "known_future", 86400, None, IDLE_WATTS),
    "easy-cr_pd_h06": ("EASY-CR", "green_window_scheduling", "previous_day", 21600, None, IDLE_WATTS),
    "easy-cr_kf_h06_idle3": ("EASY-CR", "green_window_scheduling", "known_future", 21600, None, idle_third),
    "easy-cr_pd_h06_idle3": ("EASY-CR", "green_window_scheduling", "previous_day", 21600, None, idle_third),
    "cats_kf_h06": ("CATS", "cats", "known_future", 21600, None, None),
    "cats_pd_h06": ("CATS", "cats", "previous_day", 21600, None, None),
}


def write_history(window):
    """The window's carbon trace with the 24 h before it, as prepare_cats.py builds it."""
    zone, start = window["zone"], window["start_date"]
    tz = ZoneInfo(ZONES[zone])
    full = read_carbon(INTENSITIES / "traces" / f"{zone}.csv")
    origin = datetime(2018, 1, 1, tzinfo=tz).timestamp()
    offset = int(datetime.fromisoformat(start).replace(tzinfo=tz).timestamp() - origin)
    actual = read_carbon(INTENSITIES / window["file"])
    for t, value in actual.items():
        if not math.isclose(float(value), float(full[offset + t]), abs_tol=1e-8):
            raise ValueError(f"{zone}_{start}: regional trace mismatch at {t}")
    history = {t: full[offset + t] for t in range(-DAY, 0, 900)}
    path = HISTORY / f"{zone}_{start}.csv"
    with (EXPERIMENTS / path).open("x") as stream:
        stream.write("timestamp,zone,property,value\n")
        for t, v in (history | actual).items():
            stream.write(f"{t},AS0,carbon_intensity,{v}\n")
    return path


def options(config, machine, trace, history):
    policy, variant, forecast, limit, alpha, idle = CONFIGS[config]
    if variant == "easy_bf":
        return None
    if variant == "greenfilling":
        return {
            "intensity_trace": trace,
            "intensity_zone": "AS0",
            "signal": "carbon",
            "smoothing_factor": alpha,
            "greenfilling_debug": False,
        }
    if variant == "cats":
        return {"history_file": str(history), "max_delay_seconds": limit, "forecast": forecast}
    return {
        "intensity_trace": trace if forecast == "known_future" else str(history),
        "intensity_zone": "AS0",
        "signal": "carbon",
        "planning_horizon_seconds": limit,
        "computing_watts": BUSY_WATTS[machine],
        "idle_watts": idle(machine) if callable(idle) else idle,
        "green_window_scheduling_debug": True,
        "forecast": forecast,
        "heads_behind_displacement": "easy",
        "min_relative_gain": 0.0,
    }


def write_campaign(name, rows):
    lines = [f'output_dir = "../analysis/outputs/{name}"']
    for row in rows:
        lines.extend(["", "[[experiment]]"])
        lines.extend(f"{key} = {json.dumps(value)}" for key, value in row.items())
    (EXPERIMENTS / f"{name}.toml").write_text("\n".join(lines) + "\n")


def prepare():
    for path in (EXPERIMENTS / f"{NAME}.toml", EXPERIMENTS / f"{NAME}-pilot.toml"):
        if path.exists():
            raise FileExistsError(path)
    (EXPERIMENTS / HISTORY).mkdir(parents=True, exist_ok=False)
    with (INTENSITIES / "windows.csv").open() as stream:
        windows = list(csv.DictReader(stream))
    if len(windows) != 36:
        raise ValueError(f"expected 36 windows, got {len(windows)}")

    rows, described, written = [], [], set()
    for window in windows:
        key = f"{window['zone']}_{window['start_date']}"
        history = write_history(window)
        trace = f"../intensities/{window['file']}"
        for workload, machine in WORKLOADS.items():
            for config, (policy, variant, forecast, limit, alpha, idle) in CONFIGS.items():
                name = f"{config}_{workload}_{key}"
                row = {
                    "name": name,
                    "workload": f"../workloads/ccgrid27/{workload}.json",
                    "platform": f"../workloads/platforms/{machine}.xml",
                    "environmental_trace": trace,
                    "variant_name": variant,
                    "variant_options": "",
                }
                content = options(config, machine, trace, history)
                if content is not None:
                    # EASY-CR's options depend on the machine, the others' only on the window
                    scope = f"{machine}_" if variant == "green_window_scheduling" else ""
                    option_file = OPTIONS / f"{config}_{scope}{key}.json"
                    if option_file not in written:
                        (EXPERIMENTS / option_file).write_text(json.dumps(content, indent=2) + "\n")
                        written.add(option_file)
                    row["variant_options"] = str(option_file)
                rows.append(row)
                described.append(
                    {
                        "name": name,
                        "config": config,
                        "policy": policy,
                        "forecast": forecast or "",
                        "delay_limit_s": limit or "",
                        "smoothing_factor": alpha or "",
                        "score_idle_watts": (idle(machine) if callable(idle) else idle) or "",
                        "workload": workload,
                        "machine": machine,
                        "zone": window["zone"],
                        "window": window["start_date"],
                    }
                )

    expected_options = 36 * (3 + 2 + 6 * 2)
    if (len(rows), len(written)) != (36 * 3 * len(CONFIGS), expected_options):
        raise ValueError(f"got {len(rows)} runs and {len(written)} option files")
    with (EXPERIMENTS / OPTIONS / "runs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(described[0]))
        writer.writeheader()
        writer.writerows(described)
    write_campaign(NAME, rows)
    write_campaign(f"{NAME}-pilot", [r for r in rows if r["name"].endswith(PILOT_WINDOW)])


if __name__ == "__main__":
    prepare()
