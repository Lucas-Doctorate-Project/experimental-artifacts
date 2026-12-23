"""Prepare the master's thesis campaign, victor-masters-final, on the workloads aligned to local time.

Every window of intensities/windows.csv runs:

- on the three workloads of workloads/ccgrid27/, the 12 configurations of prepare_ccgrid27.py,
  unchanged, so the thesis can be compared with the CCGrid 2027 paper;
- on the two Mustang workloads only:
  - EASY-CR with the previous-day forecast at 12 and 24 h, and CATS with both forecasts at 12
    and 24 h, which complete the forecast x delay limit grid of the carbon runs;
  - EASY-CR and CATS at 6 h with both forecasts scoring water instead of carbon;
  - EASY-CC (capacity_withholding) with both forecasts, chosen from the capacity-smoke campaign;
  - the M1 delay price of EASY-CR, chosen from the m1-sweep campaign, with σ from the window
    (see read_past_hourly_means for the past σ of the increments);
  - EASY-CP, still to choose.

Runs added after the campaign ran go into increments: write_campaign_files with base, as in
prepare_m1_past_sigma.py. An increment is a campaign of its own, with its own TOML, options and
outputs, that reads this campaign's history files and is paired with this campaign's EASY runs
by evaluation_metrics.py --increment, so this campaign's files are never rewritten.

Context jobs are non-deferrable in the workloads, so no policy delays them. The history files
hold the window's carbon and water traces with the previous day prepended, for the
previous-day forecast of both signals.

Writes victor-masters-final-pilot.toml (one window), victor-masters-final.toml and
options/victor-masters-final/, including runs.csv, which describes every run. score_signal
in runs.csv is the signal a policy schedules on; the footprints are computed for both.
Run from any directory.
"""

import csv
import json
import math
from datetime import datetime
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from prepare_capacity_smoke import SCHEDULING_STEPS, compute_hourly_std
from prepare_cats import EXPERIMENTS, INTENSITIES, ZONES
from prepare_ccgrid27 import BUSY_WATTS, CONFIGS as CCGRID27_CONFIGS, DAY, IDLE_WATTS, PILOT_WINDOW, WORKLOADS
from prepare_ccgrid27 import write_campaign

NAME = "victor-masters-final"
SIGNALS = ("carbon", "water")
MUSTANG = ("mustang-slack", "mustang-stress")
HOURS = {6: 21600, 12: 43200, 24: 86400}

# Still to choose (smoke tests until 20/12). Each entry adds one configuration on the Mustang workloads.
# EASY-CC: (forecast, withheld nodes, dirty fraction), such as ("known_future", 200, 0.25).
# Chosen from the capacity-smoke campaign: r = 400 only stretched the makespan, and no dirty fraction beat 0.25.
EASY_CC_SETTINGS: tuple[tuple[str, int, float], ...] = tuple(
    (forecast, nodes, 0.25) for forecast in ("known_future", "previous_day") for nodes in (50, 100, 200)
)
# M1, EASY-CR, known future, 6 h: (λ, price_queue_delay), delay_price = λ σ with σ as in prepare_capacity_smoke.py.
# To choose from the m1-sweep campaign (prepare_m1_sweep.py).
DELAY_PRICE_SETTINGS: tuple[tuple[float, bool], ...] = ((0.03, True), (0.1, True))  # chosen from m1-sweep, 14/12
# EASY-CP: no batsched variant yet.


def describe_configs() -> dict[str, dict]:
    """Every configuration: what it runs and on which workloads."""
    configs = {}
    for config, (policy, variant, forecast, limit, alpha, idle) in CCGRID27_CONFIGS.items():
        configs[config] = dict(policy=policy, variant=variant, forecast=forecast, limit=limit, alpha=alpha,
                               idle=idle, signal="carbon", workloads=tuple(WORKLOADS))

    def add(config: str, **settings) -> None:
        configs[config] = dict(alpha=None, idle=None, signal="carbon", workloads=MUSTANG) | settings

    for hours in (12, 24):
        add(f"easy-cr_pd_h{hours}", policy="EASY-CR", variant="green_window_scheduling", forecast="previous_day",
            limit=HOURS[hours], idle=IDLE_WATTS)
        for forecast, short in (("known_future", "kf"), ("previous_day", "pd")):
            add(f"cats_{short}_h{hours}", policy="CATS", variant="cats", forecast=forecast, limit=HOURS[hours])
    for forecast, short in (("known_future", "kf"), ("previous_day", "pd")):
        add(f"easy-cr_{short}_h06_water", policy="EASY-CR", variant="green_window_scheduling", forecast=forecast,
            limit=HOURS[6], idle=IDLE_WATTS, signal="water")
        add(f"cats_{short}_h06_water", policy="CATS", variant="cats", forecast=forecast, limit=HOURS[6], signal="water")
    for forecast, nodes, fraction in EASY_CC_SETTINGS:
        short = "kf" if forecast == "known_future" else "pd"
        add(f"easy-cc_{short}_r{nodes}_q{fraction}", policy="EASY-CC", variant="capacity_withholding",
            forecast=forecast, limit=None, nodes=nodes, fraction=fraction)
    for price, queue in DELAY_PRICE_SETTINGS:
        add(name_delay_price_config(price, queue), **describe_delay_price(price, queue))
    return configs


def name_delay_price_config(price: float, queue: bool, forecast: str = "known_future", sigma: str = "window") -> str:
    short = "kf" if forecast == "known_future" else "pd"
    return f"easy-cr_{short}_h06_l{price}" + ("_queue" if queue else "") + ("_past-sigma" if sigma == "past" else "")


def describe_delay_price(price: float, queue: bool, forecast: str = "known_future", sigma: str = "window") -> dict:
    """The settings of EASY-CR with the M1 delay price λ σ, 6 h, with or without the queue term.

    sigma says which σ: "window", of the window's own 28 days (compute_hourly_std), or "past", of the 28 days
    before it (read_past_hourly_means). The previous-day forecast may only use the past one.
    """
    if forecast == "previous_day" and sigma != "past":
        raise ValueError("a previous-day policy cannot know the σ of the window it schedules")
    return dict(policy="EASY-CR", variant="green_window_scheduling", forecast=forecast, limit=HOURS[6],
                idle=IDLE_WATTS, price=price, queue=queue, sigma=sigma)


def read_signals(path: Path) -> dict[str, dict[int, str]]:
    """Carbon and water intensity of zone AS0 in a trace, by timestamp."""
    signals = {signal: {} for signal in SIGNALS}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            signal = row["property"].removesuffix("_intensity")
            if row["zone"] == "AS0" and signal in signals:
                signals[signal][int(row["timestamp"])] = row["value"]
    return signals


@cache
def read_regional_signals(zone: str) -> dict[str, dict[int, str]]:
    """The zone's carbon and water intensity since 2018-01-01, by seconds from its local midnight."""
    return read_signals(INTENSITIES / "traces" / f"{zone}.csv")


def compute_window_offset(window: dict) -> int:
    """Seconds from the regional trace's first instant to the window's."""
    tz = ZoneInfo(ZONES[window["zone"]])
    origin = datetime(2018, 1, 1, tzinfo=tz).timestamp()
    return int(datetime.fromisoformat(window["start_date"]).replace(tzinfo=tz).timestamp() - origin)


def read_past_hourly_means(window: dict, signal: str) -> np.ndarray:
    """Hourly mean intensity over the 28 days before the window, what a policy can know when the window starts.

    Its σ is the past-only counterpart of compute_hourly_std, which reads the window's own 28 days. Over the
    36 windows, past σ / window σ of carbon has a median of 0.97 and goes from 0.54 to 1.51.
    """
    full, offset = read_regional_signals(window["zone"])[signal], compute_window_offset(window)
    steps = np.array([float(full[offset + t]) for t in range(-SCHEDULING_STEPS * 900, 0, 900)])
    return steps.reshape(-1, 4).mean(axis=1)


def write_history(window: dict, history_dir: Path) -> Path:
    """The window's carbon and water traces with the 24 h before them, checked against the regional trace."""
    zone, start = window["zone"], window["start_date"]
    full, offset = read_regional_signals(zone), compute_window_offset(window)
    actual = read_signals(INTENSITIES / window["file"])
    path = history_dir / f"{zone}_{start}.csv"
    with (EXPERIMENTS / path).open("x") as stream:
        stream.write("timestamp,zone,property,value\n")
        for signal in SIGNALS:
            for t, value in actual[signal].items():
                if not math.isclose(float(value), float(full[signal][offset + t]), abs_tol=1e-8):
                    raise ValueError(f"{zone}_{start}: regional {signal} trace mismatch at {t}")
            history = {t: full[signal][offset + t] for t in range(-DAY, 0, 900)}
            for t, value in (history | actual[signal]).items():
                stream.write(f"{t},AS0,{signal}_intensity,{value}\n")
    return path


def build_options(settings: dict, machine: str, trace: str, history: str, sigmas: dict[str, float]) -> dict | None:
    """The variant options of one configuration, as prepare_ccgrid27.py and prepare_capacity_smoke.py write them.

    sigmas holds the original carbon σ by kind, "window" and "past" (describe_delay_price).
    Joint-signal settings carry their own past signal_sigma, including both pure controls.
    """
    variant, forecast, signal = settings["variant"], settings["forecast"], settings["signal"]
    forecast_trace = trace if forecast == "known_future" else history
    if variant == "easy_bf":
        return None
    if variant == "greenfilling":
        return {"intensity_trace": trace, "intensity_zone": "AS0", "signal": signal,
                "smoothing_factor": settings["alpha"], "greenfilling_debug": False}
    if variant == "cats":
        return {"history_file": history, "max_delay_seconds": settings["limit"], "forecast": forecast, "signal": signal}
    if variant == "capacity_withholding":
        return {"intensity_trace": forecast_trace, "intensity_zone": "AS0", "signal": signal, "forecast": forecast,
                "withheld_nodes": settings["nodes"], "dirty_fraction": settings["fraction"]}
    idle = settings["idle"]
    options = {
        "intensity_trace": forecast_trace,
        "intensity_zone": "AS0",
        "signal": signal,
        "planning_horizon_seconds": settings["limit"],
        "computing_watts": BUSY_WATTS[machine],
        "idle_watts": idle(machine) if callable(idle) else idle,
        "green_window_scheduling_debug": True,
        "forecast": forecast,
        "heads_behind_displacement": "easy",
        "min_relative_gain": 0.0,
    }
    if "price" in settings:
        if "signal_sigma" in settings:
            sigma = settings["signal_sigma"]
            if settings["sigma"] != "past" or not math.isfinite(sigma) or sigma <= 0:
                raise ValueError("expected a positive past decision-signal σ")
        elif signal == "carbon" and settings.get("score_signal", "carbon") == "carbon":
            sigma = sigmas[settings["sigma"]]
        else:
            raise ValueError("M1 requires the σ of its own decision signal")
        options["delay_price"] = settings["price"] * sigma
        if settings["queue"]:
            options["price_queue_delay"] = True
    return options


def describe_run(name: str, config: str, settings: dict, options: dict | None, workload: str, window: dict) -> dict:
    """The run's row of runs.csv: the columns of ccgrid27 and capacity-smoke plus score_signal, and the M1 λ
    (delay_price_lambda, constant along a curve, unlike delay_price = λ σ), price_queue_delay and which σ
    (delay_price_sigma, window or past)."""
    machine, idle = WORKLOADS[workload], settings["idle"]
    return {
        "name": name,
        "config": config,
        "policy": settings["policy"],
        "forecast": settings["forecast"] or "",
        "delay_limit_s": settings["limit"] or "",
        "smoothing_factor": settings["alpha"] or "",
        "score_idle_watts": (idle(machine) if callable(idle) else idle) or "",
        "score_signal": settings.get("score_signal", settings["signal"]) if settings["policy"] != "EASY" else "",
        **{key: settings[key] for key in ("signal_alpha", "signal_sigma", "signal_weight") if key in settings},
        "delay_price": options["delay_price"] if options and "delay_price" in options else "",
        "delay_price_lambda": settings.get("price", ""),
        "price_queue_delay": "true" if settings.get("queue") else "",
        "delay_price_sigma": settings.get("sigma", ""),
        "withheld_nodes": settings.get("nodes", ""),
        "dirty_fraction": settings.get("fraction", ""),
        "workload": workload,
        "machine": machine,
        "zone": window["zone"],
        "window": window["start_date"],
    }


def write_campaign_files(name: str, configs: dict[str, dict], base: str | None = None) -> None:
    """<name>.toml, <name>-pilot.toml and options/<name>/ for configs, refusing to overwrite them.

    With base, <name> is an increment of the campaign base: its runs read base's history files, and it refuses
    the configurations base already has, so run names stay unique across base and its increments.
    """
    options_dir, history_dir = Path("options") / name, Path("options") / (base or name) / "history"
    for path in (EXPERIMENTS / f"{name}.toml", EXPERIMENTS / f"{name}-pilot.toml"):
        if path.exists():
            raise FileExistsError(path)
    if base is None:
        (EXPERIMENTS / history_dir).mkdir(parents=True, exist_ok=False)
    else:
        refuse_base_configs(base, configs)
        (EXPERIMENTS / options_dir).mkdir(parents=True, exist_ok=False)
    with (INTENSITIES / "windows.csv").open() as stream:
        windows = list(csv.DictReader(stream))
    if len(windows) != 36:
        raise ValueError(f"expected 36 windows, got {len(windows)}")

    rows, described, written = [], [], set()
    for window in windows:
        key = f"{window['zone']}_{window['start_date']}"
        history = str(write_history(window, history_dir) if base is None else locate_history(key, history_dir))
        trace = f"../intensities/{window['file']}"
        sigmas = {"window": compute_hourly_std(INTENSITIES / window["file"]),
                  "past": float(read_past_hourly_means(window, "carbon").std())}
        for workload, machine in WORKLOADS.items():
            for config, settings in configs.items():
                if workload not in settings["workloads"]:
                    continue
                run_name = f"{config}_{workload}_{key}"
                options = build_options(settings, machine, trace, history, sigmas)
                option_file = ""
                if options is not None:
                    # EASY-CR's options depend on the machine, the others' only on the window
                    scope = f"{machine}_" if settings["variant"] == "green_window_scheduling" else ""
                    option_file = str(options_dir / f"{config}_{scope}{key}.json")
                    if option_file not in written:
                        (EXPERIMENTS / option_file).write_text(json.dumps(options, indent=2) + "\n")
                        written.add(option_file)
                rows.append({
                    "name": run_name,
                    "workload": f"../workloads/ccgrid27/{workload}.json",
                    "platform": f"../workloads/platforms/{machine}.xml",
                    "environmental_trace": trace,
                    "variant_name": settings["variant"],
                    "variant_options": option_file,
                })
                described.append(describe_run(run_name, config, settings, options, workload, window))

    expected = 36 * sum(len(settings["workloads"]) for settings in configs.values())
    if len(rows) != expected:
        raise ValueError(f"expected {expected} runs, got {len(rows)}")
    with (EXPERIMENTS / options_dir / "runs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(described[0]))
        writer.writeheader()
        writer.writerows(described)
    write_campaign(name, rows)
    write_campaign(f"{name}-pilot", [row for row in rows if row["name"].endswith(PILOT_WINDOW)])


def refuse_base_configs(base: str, configs: dict[str, dict]) -> None:
    """Refuse configurations the campaign base already runs, which would repeat its run names."""
    with (EXPERIMENTS / "options" / base / "runs.csv").open() as stream:
        repeated = {row["config"] for row in csv.DictReader(stream)} & set(configs)
    if repeated:
        raise ValueError(f"{base} already runs {sorted(repeated)}")


def locate_history(key: str, history_dir: Path) -> Path:
    """The history file the base campaign wrote for a window."""
    path = history_dir / f"{key}.csv"
    if not (EXPERIMENTS / path).is_file():
        raise FileNotFoundError(EXPERIMENTS / path)
    return path


if __name__ == "__main__":
    write_campaign_files(NAME, describe_configs())
