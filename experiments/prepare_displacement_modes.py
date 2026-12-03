"""Prepare the 6 h carbon runs of Victor Lima's displacement modes easy and score at θ = 0.

Copies the 6 h decision-log campaign of job shifting (known future, carbon) and
adds batsched's heads_behind_displacement and min_relative_gain options. Writes
displacement-modes-6h.toml and options/displacement-modes-6h/. Run from any directory.
"""

import json
import tomllib
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parent
TEMPLATE = "green-window-scheduling-debug-6h"
NAME = "displacement-modes-6h"
OPTIONS = Path("options") / NAME
PREFIX = "green_window_scheduling_carbon_h21600_"
# accepted values are backfill (the template's default), easy and score
MODES = ("easy", "score")
# min_relative_gain must be in [0, 1), 0 displaces at any gain
THETA = 0.0


def write_campaign(rows):
    lines = [f'output_dir = "../analysis/outputs/{NAME}"']
    for row in rows:
        lines.extend(["", "[[experiment]]"])
        lines.extend(f"{key} = {json.dumps(value)}" for key, value in row.items())
    (EXPERIMENTS / f"{NAME}.toml").write_text("\n".join(lines) + "\n")


def mode_options(source, mode):
    options = json.loads((EXPERIMENTS / source).read_text())
    expected = {
        "signal": "carbon",
        "planning_horizon_seconds": 21600,
        "green_window_scheduling_debug": True,
    }
    if any(options.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{source}: expected {expected}, got {options}")
    # an absent forecast means known future
    for key in ("forecast", "heads_behind_displacement", "min_relative_gain"):
        if key in options:
            raise ValueError(f"{source}: unexpected {key} in {options}")
    return options | {"heads_behind_displacement": mode, "min_relative_gain": THETA}


def prepare():
    campaign = EXPERIMENTS / f"{NAME}.toml"
    if campaign.exists():
        raise FileExistsError(campaign)
    (EXPERIMENTS / OPTIONS).mkdir(parents=True, exist_ok=False)
    template = tomllib.loads((EXPERIMENTS / f"{TEMPLATE}.toml").read_text())[
        "experiment"
    ]
    rows, written = [], set()
    for mode in MODES:
        for experiment in template:
            if not experiment["name"].startswith(PREFIX):
                raise ValueError(f"unexpected experiment {experiment['name']}")
            case = experiment["name"].removeprefix(PREFIX)
            source = Path(experiment["variant_options"])
            option_file = OPTIONS / f"{mode}_{source.name}"
            if option_file not in written:
                (EXPERIMENTS / option_file).write_text(
                    json.dumps(mode_options(source, mode), indent=2) + "\n"
                )
                written.add(option_file)
            rows.append(
                experiment
                | {
                    "name": f"green_window_scheduling_{mode}_theta0_carbon_h21600_{case}",
                    "variant_options": str(option_file),
                }
            )
    # 36 windows (12 per country) x 4 workloads per mode, slack and stress share options
    if (len(template), len(rows), len(written)) != (144, 288, 144):
        raise ValueError(
            f"expected 144 template runs, 288 runs and 144 option files, got "
            f"{len(template)}, {len(rows)} and {len(written)}"
        )
    write_campaign(rows)


if __name__ == "__main__":
    prepare()
