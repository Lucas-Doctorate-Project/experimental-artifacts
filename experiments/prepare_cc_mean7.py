"""Isolated EASY-CC pilot with real grid accounting and two separate campaigns.

From the repository root: PYTHONPATH=intensities venv/bin/python experiments/prepare_cc_mean7.py
The Go runner resolves inputs from experiments/. Run cc-mean7-controls.toml
first, then cc-mean7-pilot.toml, and evaluate the second as an increment.
Use --causal36 for the separate 36-window campaign and its matching audit.
"""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_victor_masters_final import (
    EXPERIMENTS, INTENSITIES, MUSTANG, build_options, compute_window_offset, describe_configs, describe_run,
)

PILOT = ("DE_2019-02-04", "PL_2020-07-20")
ROOT = Path("../analysis/outputs/cc-mean7")
CONTROLS = "cc-mean7-controls"
PREDICTION = "cc-mean7-pilot"
STEP = 900
SLOTS = 96
DAYS = 48


def mean7_history(carbon: np.ndarray) -> np.ndarray:
    """Input days -7..47. Row d is stored at d-1 for previous_day.

    At issue d the reader repeats this one row for both d and d+1.
    The last issue uses days 40..46, even when tomorrow is beyond the trace.
    Sum in units of 0.0001 to keep equal sums tied at the sorting cutoff.
    """
    if carbon.shape != (7 + DAYS, SLOTS) or not np.isfinite(carbon).all():
        raise ValueError("expected seven complete history days and 48 trace days")
    units = np.rint(carbon * 10000).astype(np.int64)
    if not np.array_equal(units / 10000, carbon):
        raise ValueError("expected intensities rounded to four decimal places")
    return np.lib.stride_tricks.sliding_window_view(units[:-1], 7, axis=0).sum(axis=-1) / 70000


@lru_cache(maxsize=1)
def regional_carbon(zone: str) -> pd.Series:
    """Reconstruct the notebook signal using the study factors, independent of stale CSVs."""
    from validation.carbon_validation import _load_clean_generation, load_factor_profiles

    gen = _load_clean_generation(INTENSITIES / "raw" / f"{zone}.csv", zone)
    factors = load_factor_profiles().study
    if not gen.index.equals(pd.date_range("2018-01-01", periods=len(gen), freq="15min", tz=gen.index.tz)):
        raise ValueError(f"irregular regional series for {zone}")
    return (sum(gen[s] * factors[s] for s in gen.columns) / gen.sum(axis=1)).round(4)


@lru_cache(maxsize=1)
def observations(zone: str) -> pd.DataFrame:
    from validation.carbon_validation import COUNTRY_TIMEZONES, STORAGE_SOURCES

    tz = COUNTRY_TIMEZONES[zone]
    raw = pd.read_csv(INTENSITIES / "raw" / f"{zone}.csv", index_col=0)
    raw.index = pd.to_datetime(raw.index, utc=True).tz_convert(tz)
    raw = raw.drop(columns=list(STORAGE_SOURCES), errors="ignore").fillna(0).clip(lower=0)
    raw.index = (raw.index - pd.Timestamp("2018-01-01", tz=tz)) / pd.Timedelta(seconds=STEP)
    if not raw.index.is_monotonic_increasing or not raw.index.is_unique or (raw.index % 1 != 0).any():
        raise ValueError("invalid observation grid")
    raw.index = raw.index.astype(int)
    return raw


def read_samples(key: str) -> pd.DataFrame:
    """Freeze the artifact threshold using the 28 days before the window."""
    zone, date = key.split("_")
    start = compute_window_offset(dict(zone=zone, start_date=date)) // STEP
    raw = observations(zone).loc[start - 28 * SLOTS:start + DAYS * SLOTS - 1].copy()
    raw.index -= start
    total = raw.sum(axis=1)
    cutoff = total.loc[:-1].median() * .2
    if not cutoff > 0:
        raise ValueError("missing calibration period")
    return raw[total >= cutoff]


@lru_cache(maxsize=1)
def study_factors():
    from validation.carbon_validation import load_factor_profiles
    return load_factor_profiles().study


def interpolate(samples: pd.DataFrame, first: int, stop: int) -> np.ndarray:
    """Interpolate generation by source, then compute intensity in integer units."""
    left = samples.index.searchsorted(first, side="right") - 1
    if left < 0:
        raise ValueError("missing history")
    block = samples.iloc[left:].loc[:stop - 1]
    grid = block.reindex(range(block.index[0], stop)).interpolate(method="linear").loc[first:]
    factors = study_factors()
    values = sum(grid[col] * factors[col] for col in grid) / grid.sum(axis=1)
    if not np.isfinite(values).all():
        raise ValueError("invalid signal")
    return np.rint(values.round(4).to_numpy() * 10000).astype(np.int64)


def causal_profiles(key: str, carbon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Check each truncated reconstruction against the accounting trace with its tail held."""
    samples = read_samples(key)
    units = np.rint(carbon.ravel() * 10000).astype(np.int64)
    daily, weekly = [], []
    for day in range(DAYS):
        stop = day * SLOTS
        first = stop - 7 * SLOTS
        history = interpolate(samples, first, stop)
        last = samples.index[samples.index.searchsorted(stop) - 1]
        if last < first:
            raise ValueError(f"{key}: no observation in week before issue {day}")
        expected = units[stop:stop + 7 * SLOTS].copy()
        expected[last - first + 1:] = expected[last - first]
        np.testing.assert_array_equal(history, expected, err_msg=f"{key} issue {day}")
        daily.append(history[-SLOTS:])
        weekly.append(history.reshape(7, SLOTS).sum(axis=0))
    return np.array(daily) / 10000, np.array(weekly) / 70000


def write_carbon(path: Path, values: np.ndarray, first_day: int) -> None:
    with (EXPERIMENTS / path).open("x") as stream:
        stream.write("timestamp,zone,property,value\n")
        for i, value in enumerate(values.ravel(), first_day * SLOTS):
            stream.write(f"{i * STEP},AS0,carbon_intensity,{value}\n")


def prepare_traces(folder: Path, window: dict, key: str, causal: bool = False) -> tuple[Path, Path, Path]:
    """Keep the realized carbon and water file separate from the two decision histories."""
    start = compute_window_offset(window) // STEP
    regional = regional_carbon(window["zone"])
    if start < 7 * SLOTS or start + DAYS * SLOTS > len(regional):
        raise ValueError(f"{key}: incomplete history or tail")
    carbon = regional.iloc[start - 7 * SLOTS:start + DAYS * SLOTS].to_numpy().reshape(-1, SLOTS)
    real = folder / f"{key}.csv"
    daily = folder / f"{key}_pd.csv"
    weekly = folder / f"{key}_m7.csv"
    trace = pd.read_csv(INTENSITIES / window["file"])
    for prop in ("carbon_intensity", "water_intensity"):
        rows = trace.loc[trace.property == prop]
        if not rows.zone.eq("AS0").all() or not np.array_equal(rows.timestamp, np.arange(DAYS * SLOTS) * STEP):
            raise ValueError(f"{key}: invalid {prop} grid")
    trace.loc[trace.property == "carbon_intensity", "value"] = carbon[7:].ravel()
    trace.to_csv(EXPERIMENTS / real, index=False, mode="x")
    pd_values, m7_values = causal_profiles(key, carbon) if causal else (carbon[6:], mean7_history(carbon))
    write_carbon(daily, pd_values, -1)
    write_carbon(weekly, m7_values, -1)
    # Retain all seven prior days for independent checks of each logged plan.
    write_carbon(folder / f"{key}_past.csv", carbon[:7], -7)
    return real, daily, weekly


def prepare(causal36: bool = False) -> None:
    root = ROOT.with_name("cc-mean7-causal36") if causal36 else ROOT
    (EXPERIMENTS / root).mkdir(parents=True, exist_ok=False)
    with (INTENSITIES / "windows.csv").open() as stream:
        windows = {f"{w['zone']}_{w['start_date']}": w for w in csv.DictReader(stream)}
    if causal36 and len(windows) != 36:
        raise ValueError("expected 36 windows")
    keys = windows if causal36 else PILOT
    traces = {key: prepare_traces(root, windows[key], key, causal36) for key in keys}
    configs = describe_configs()
    controls = {k: v for k, v in configs.items() if v["policy"] in ("EASY", "EASY-CC")}
    weekly = {k.replace("_pd_", "_m7_"): v | {"forecast": "mean_7_days"}
              for k, v in controls.items() if v["forecast"] == "previous_day"}
    names = ("cc36-controls", "cc36-weekly") if causal36 else (CONTROLS, PREDICTION)
    for campaign, settings in zip(names, (controls, weekly)):
        directory = root / "options" / campaign
        (EXPERIMENTS / directory).mkdir(parents=True)
        lines = [f'output_dir = "{root / campaign}"']
        descriptions = []
        for key, (real, daily, mean7) in traces.items():
            for config, spec in settings.items():
                # Only the on-disk reader is previous_day. The experiment label stays mean_7_days.
                is_weekly = spec["forecast"] == "mean_7_days"
                reader = spec | {"forecast": "previous_day"} if is_weekly else spec
                options = build_options(reader, "mustang", str(real), str(mean7 if is_weekly else daily), {})
                filename = ""
                if options is not None:
                    filename = str(directory / f"{config}_{key}.json")
                    with (EXPERIMENTS / filename).open("x") as stream:
                        json.dump(options, stream, indent=2)
                for workload in MUSTANG:
                    name = f"{config}_{workload}_{key}"
                    row = dict(name=name, workload=f"../workloads/ccgrid27/{workload}.json",
                               platform="../workloads/platforms/mustang.xml", environmental_trace=str(real),
                               variant_name=spec["variant"], variant_options=filename)
                    lines.extend(["", "[[experiment]]", *(f"{k} = {json.dumps(v)}" for k, v in row.items())])
                    descriptions.append(describe_run(name, config, spec, options, workload, windows[key]))
        with (EXPERIMENTS / directory / "runs.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(descriptions[0]))
            writer.writeheader()
            writer.writerows(descriptions)
        with (EXPERIMENTS / root / f"{campaign}.toml").open("x") as stream:
            stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--causal36", action="store_true")
    prepare(parser.parse_args().causal36)
