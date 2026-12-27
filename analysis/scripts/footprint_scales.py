"""Footprint saving of a policy against EASY, split by time scale: weeks, days and intraday.

The intensity signal I(t) splits, with centered moving averages, into three
parts that add up to it exactly:

    weeks    = M_long(t)              the 7-day average around t (by default)
    days     = M_day(t) - M_long(t)   how far that day sits from its week
    intraday = I(t) - M_day(t)        how far that hour sits from its day

A footprint change is linear in the signal (helpers.emission_change), so it
splits the same way and the three savings add up to the total saving.

Intraday is what a policy that delays jobs by at most 24 h aims at. Weeks is
the drift of the whole workload over weeks, which such a policy cannot steer.
Days is ambiguous: a deliberate move into a cleaner tomorrow, or queueing that
spilled over to another day.

Example, for one policy run and its EASY run on the same window:

    parts = split_signal_by_time_scale(signals["carbon"])
    compute_saving_by_scale(easy_jobs, policy_jobs, machine, parts, easy_total)
"""

import numpy as np
import pandas as pd

import helpers

SECONDS_PER_DAY = 24 * 60 * 60
SCALES = ("weeks", "days", "intraday")


def compute_centered_moving_average(values: np.ndarray, window_steps: int) -> np.ndarray:
    """Mean of the window_steps + 1 values centered on each step, fewer at the trace edges.

    The window has an odd length so that it is centered. Near the start and the
    end of the trace it is cut where the trace ends, and the mean is over the
    values that remain. Example: with window_steps=2, [1, 5, 2, 8, 3] gives
    [3, 8/3, 5, 13/3, 5.5].
    """
    half = window_steps // 2
    prefix = np.r_[0.0, np.cumsum(values)]
    step = np.arange(len(values))
    first = np.maximum(step - half, 0)
    after_last = np.minimum(step + half + 1, len(values))
    return (prefix[after_last] - prefix[first]) / (after_last - first)


def count_steps_per_day(signal: dict) -> int:
    """How many steps of a signal make one day. The steps must be equal and divide a day."""
    steps = np.diff(signal["times"])
    if not np.allclose(steps, steps[0]):
        raise ValueError("the signal's steps have different lengths")
    steps_per_day = SECONDS_PER_DAY / steps[0]
    if not steps_per_day.is_integer():
        raise ValueError(f"a step of {steps[0]:g} s does not divide a day")
    return int(steps_per_day)


def split_signal_by_time_scale(signal: dict, long_average_days: int = 7) -> dict[str, dict]:
    """Weeks, days and intraday parts of a stepwise signal, each a signal of its own.

    The signal comes from helpers.load_signals. The parts add up to it exactly at
    every step. long_average_days is the width of the long average; 7 makes the
    first part weeks, and 3 or 14 test how much the split depends on it.
    """
    steps_per_day = count_steps_per_day(signal)
    values = signal["values"]
    day_mean = compute_centered_moving_average(values, steps_per_day)
    long_mean = compute_centered_moving_average(values, long_average_days * steps_per_day)
    parts = {"weeks": long_mean, "days": day_mean - long_mean, "intraday": values - day_mean}
    return {scale: helpers.build_step_signal(signal["times"], part) for scale, part in parts.items()}


def compute_saving_by_scale(
    easy: pd.DataFrame, policy: pd.DataFrame, machine: dict, parts: dict[str, dict], easy_total: float
) -> dict[str, float]:
    """Footprint saving of the policy against EASY per time scale, in % of the EASY footprint.

    Positive is a reduction, as saving_pct elsewhere in the analysis. parts comes
    from split_signal_by_time_scale, and easy_total is the EASY footprint from
    helpers.physical_totals. With the policy's total over the same horizon, the
    three savings add up to 100 x (1 - policy total / easy total), because idle
    power is the same in both runs and only the jobs' moves change the footprint.
    """
    if not easy.job_id.equals(policy.job_id):
        raise ValueError("EASY and the policy list different jobs, or in a different order")
    return {
        scale: -100 * helpers.emission_change(easy, policy, machine, part).sum() / easy_total
        for scale, part in parts.items()
    }
