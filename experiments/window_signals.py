"""Carbon and water intensities of the simulated windows and of the days before them.

A policy that does not know the future may only use what came before the window:
the previous day or the last seven days, for its forecast, and the 28 days before,
for the standard deviation that scales a delay price. Both come from the regional trace, which
starts in 2018, while a window's own trace starts at the window.
"""

import csv
import math
from datetime import datetime
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from prepare_cats import INTENSITIES, ZONES

SIGNALS = ("carbon", "water")
STEP = 900
DAY = 86400
PAST_DAYS = 28
WEEK = 7


def read_windows() -> list[dict[str, str]]:
    """The rows of intensities/windows.csv."""
    with (INTENSITIES / "windows.csv").open() as stream:
        return list(csv.DictReader(stream))


def name_window(window: dict[str, str]) -> str:
    return f"{window['zone']}_{window['start_date']}"


def read_signals(path: Path) -> dict[str, dict[int, str]]:
    """Carbon and water intensity of zone AS0 in a trace, by timestamp, as written in the file."""
    signals = {signal: {} for signal in SIGNALS}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            signal = row["property"].removesuffix("_intensity")
            if row["zone"] == "AS0" and signal in signals:
                signals[signal][int(row["timestamp"])] = row["value"]
    return signals


def read_window_signals(window: dict[str, str]) -> dict[str, dict[int, str]]:
    """The window's own trace, checked against the regional trace it was cut from."""
    signals = read_signals(INTENSITIES / window["file"])
    for signal, values in signals.items():
        check_regional_values(window, signal, values)
    return signals


def check_regional_values(window: dict[str, str], signal: str, values: dict[int, str]) -> None:
    regional, offset = read_regional_signals(window["zone"])[signal], compute_window_offset(window)
    for t, value in values.items():
        if not math.isclose(float(value), float(regional[offset + t]), abs_tol=1e-8):
            raise ValueError(f"{name_window(window)}: the {signal} trace differs from the regional one at {t}")


@cache
def read_regional_signals(zone: str) -> dict[str, dict[int, str]]:
    """The zone's intensities since 2018-01-01, by seconds from its local midnight."""
    return read_signals(INTENSITIES / "traces" / f"{zone}.csv")


def compute_window_offset(window: dict[str, str]) -> int:
    """Seconds from the start of the regional trace to the start of the window."""
    timezone = ZoneInfo(ZONES[window["zone"]])
    trace_start = datetime(2018, 1, 1, tzinfo=timezone)
    window_start = datetime.fromisoformat(window["start_date"]).replace(tzinfo=timezone)
    return int(window_start.timestamp() - trace_start.timestamp())


def read_days_before(window: dict[str, str], signal: str, days: int) -> dict[int, str]:
    """The last days before the window, by seconds from its start, so every timestamp is negative."""
    regional, offset = read_regional_signals(window["zone"])[signal], compute_window_offset(window)
    return {t: regional[offset + t] for t in range(-days * DAY, 0, STEP)}


def read_past_hourly_means(window: dict[str, str], signal: str) -> np.ndarray:
    """The hourly means of the 28 days before the window."""
    steps = np.array([float(value) for value in read_days_before(window, signal, PAST_DAYS).values()])
    return steps.reshape(-1, 3600 // STEP).mean(axis=1)


def build_previous_day_history(window: dict[str, str]) -> dict[str, dict[int, str]]:
    """The window's intensities with the day before it, what the previous_day forecast reads."""
    return {
        signal: read_days_before(window, signal, 1) | values for signal, values in read_window_signals(window).items()
    }


def build_seven_day_history(window: dict[str, str]) -> dict[str, dict[int, str]]:
    """The mean of each slot of the day over the last seven days, from the day before the window on.

    Batsched has no such forecast. It reads this file with previous_day, which repeats the last 24 hours of the
    file, and these hold the means instead of the intensities. The mean at t uses t and the same slot of the six
    days before it, so it is known at t.
    """
    return {
        signal: average_last_days(read_days_before(window, signal, WEEK) | values)
        for signal, values in read_window_signals(window).items()
    }


def average_last_days(values: dict[int, str]) -> dict[int, str]:
    """The mean of each instant and the same slot of the six days before it, where all seven exist.

    The intensities have four decimal places. Rounding the mean to six keeps equal means equal, whatever the
    order of the sum, so that the policies break ties as they do on the intensities.
    """
    numbers = {t: float(value) for t, value in values.items()}
    first = min(numbers) + (WEEK - 1) * DAY
    return {
        t: f"{sum(numbers[t - day * DAY] for day in range(WEEK)) / WEEK:.6f}" for t in numbers if t >= first
    }  # fmt: skip


def write_signals(signals: dict[str, dict[int, str]], path: Path) -> None:
    """Write intensities as a trace that Batsched reads. Refuses to replace a file."""
    with path.open("x") as stream:
        stream.write("timestamp,zone,property,value\n")
        for signal, values in signals.items():
            stream.writelines(f"{t},AS0,{signal}_intensity,{value}\n" for t, value in values.items())
