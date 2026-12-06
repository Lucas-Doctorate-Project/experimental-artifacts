"""Compare policies by what they save for the delay they cost, and against the capacity ceiling T3.

Delay is the independent axis. A run is a point (ΔWRT in hours, saving in % of
the EASY footprint), and two policies are compared at the same ΔWRT, never by a
ratio alone. This module turns the points of a policy into a curve and reads
three things from it:

- comparison at equal delay: a point's saving minus another policy's saving at
  the same ΔWRT, read on that policy's curve;
- exchange rates: saving per hour of ΔWRT, on average from EASY and at the
  margin from one point to the next;
- fraction of the ceiling: the policy's reduction over T3's at the policy's
  own ΔWRT, both on T3's base (analysis/ceiling/capacity_results.py).

Example, for the runs of one policy in one case:

    curve = build_policy_curve(points)  # columns delay_h and saving_pct
    compare_at_equal_delay(curve, other_policy_points)
    compute_marginal_exchange_rates(curve)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import helpers
from delay_metrics import TIME_TOLERANCE_SECONDS

# analysis/ceiling is not an importable package, so load T3's code from its location.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ceiling"))
from capacity_results import (  # noqa: E402
    INSTANTS_PER_SLOT,
    SLOT_SECONDS,
    average_by_slot,
    bound_reduction_at_delay,
)


# --- Curves and comparison at equal delay -------------------------------------


def build_policy_curve(points: pd.DataFrame) -> pd.DataFrame:
    """The curve of one policy in one case, from EASY at (0, 0) through its runs, sorted by delay.

    points has one row per run, for instance one per maximum delay, with columns
    delay_h and saving_pct. Other columns are kept, and are empty for EASY.
    The straight lines between points are a reading aid for comparing at equal
    ΔWRT. Unlike T3's LP, a real policy cannot mix two of its runs.
    """
    easy = pd.DataFrame({"delay_h": [0.0], "saving_pct": [0.0]})
    return pd.concat([easy, points], ignore_index=True).sort_values("delay_h", ignore_index=True)


def interpolate_saving_at_delay(curve: pd.DataFrame, delay_h: float) -> float:
    """Saving of a curve at delay_h, on the straight line between its points. NaN outside the curve."""
    if not curve.delay_h.min() <= delay_h <= curve.delay_h.max():
        return np.nan  # never extrapolated
    return float(np.interp(delay_h, curve.delay_h, curve.saving_pct))


def compare_at_equal_delay(reference: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Each point with the reference's saving at the same ΔWRT and the gap between them.

    reference is a curve from build_policy_curve, points the runs of another
    policy. Adds reference_saving_pct and gap_pp, positive when the point saves
    more than the reference does for the same delay. Both are NaN where the
    point's ΔWRT is outside the reference curve.
    """
    reference_saving = points.delay_h.map(lambda delay_h: interpolate_saving_at_delay(reference, delay_h))
    return points.assign(reference_saving_pct=reference_saving, gap_pp=points.saving_pct - reference_saving)


# --- Exchange rates -----------------------------------------------------------


def compute_average_exchange_rate(saving_pct: float, delay_h: float) -> float:
    """Saving per hour of ΔWRT from EASY, in pp per hour. NaN when the run cost no delay.

    Near zero ΔWRT the ratio grows without meaning, so read it next to delay_h.
    """
    if delay_h <= 0:
        return np.nan
    return saving_pct / delay_h


def compute_marginal_exchange_rates(curve: pd.DataFrame) -> pd.Series:
    """Saving gained per extra hour of ΔWRT from each point of a curve to the next, in pp per hour.

    One value per point, for the step from the previous point to it. NaN for
    the first point and for steps that add no delay. On a concave curve the
    rates fall: each extra hour of delay buys less saving.
    """
    step_saving = curve.saving_pct.diff()
    step_delay = curve.delay_h.diff()
    return (step_saving / step_delay).where(step_delay > 0)


# --- Fraction of the ceiling --------------------------------------------------


def average_signal_by_hour(signal: dict) -> dict:
    """A 15-minute signal from helpers.load_signals averaged over each hour, the slots of T3's LP."""
    expected_step = SLOT_SECONDS / INSTANTS_PER_SLOT
    if signal["times"][0] != 0 or not np.allclose(np.diff(signal["times"]), expected_step):
        raise ValueError(f"T3's slots need a signal from 0 in steps of {expected_step:g} s")
    hourly = average_by_slot(signal["values"])
    return helpers.build_step_signal(np.arange(len(hourly)) * SLOT_SECONDS, hourly)


def compute_busy_weighted_intensity(jobs: pd.DataFrame, signal: dict) -> float:
    """Mean intensity under which the replay jobs ran, Σ nodes x ∫I / Σ nodes x runtime.

    With the hourly signal of average_signal_by_hour this is T3's base, at_easy
    and best in t3_capacity.csv. Context jobs are left out, as in T3.
    """
    replay = jobs.loc[~jobs.is_context]
    nodes = replay.requested_number_of_resources.to_numpy()
    exposure = nodes @ helpers.integral(signal, replay.starting_time.to_numpy(), replay.finish_time.to_numpy())
    return float(exposure / (nodes @ replay.execution_time.to_numpy()))


def compute_context_moved_area_share(easy: pd.DataFrame, policy: pd.DataFrame) -> float:
    """Share of the context jobs' area that the policy started at another time than EASY did.

    T3's LP keeps the context jobs where EASY ran them. Marked "deferrable":
    false in the workload, no policy delays them on purpose, but nodes held for
    a displaced job or a different queue can still move them. Above 0, the
    policy ran a schedule outside the LP's set, so read its fraction of the
    ceiling as approximate. The reduction on T3's base leaves the context jobs
    out, and their part of the footprint saving is measured on its own.
    """
    easy_context = easy.loc[easy.is_context].set_index("job_id").sort_index()
    policy_context = policy.loc[policy.is_context].set_index("job_id").sort_index()
    if not easy_context.index.equals(policy_context.index):
        raise ValueError("EASY and the policy ran different context jobs")
    moved = ~np.isclose(
        easy_context.starting_time, policy_context.starting_time, rtol=0, atol=TIME_TOLERANCE_SECONDS
    )
    area = easy_context.requested_number_of_resources * easy_context.execution_time
    return float(area[moved].sum() / area.sum())


def compute_reduction_on_ceiling_base(easy: pd.DataFrame, policy: pd.DataFrame, hourly_signal: dict) -> float:
    """The policy's cut of the busy-weighted intensity against EASY, as a fraction, the measure of T3."""
    policy_intensity = compute_busy_weighted_intensity(policy, hourly_signal)
    return 1 - policy_intensity / compute_busy_weighted_intensity(easy, hourly_signal)


def compute_ceiling_fraction(reduction: float, delay_h: float, ceiling_curve: pd.DataFrame) -> tuple[float, float]:
    """Share of T3 the policy captured at its own ΔWRT: over the reachable T3, then over the guaranteed one.

    reduction comes from compute_reduction_on_ceiling_base. ceiling_curve holds
    the rows of t3_capacity.csv of the same window, facility, signal and
    workload. The true T3 at delay_h lies between the reachable and guaranteed
    values of bound_reduction_at_delay, so the true fraction lies between the
    two returned, and the first is the larger. NaN where T3 is not positive or
    not defined, as below the smallest delay of the curve.
    """
    reachable, guaranteed = bound_reduction_at_delay(ceiling_curve, delay_h)
    return helpers.divide(reduction, reachable), helpers.divide(reduction, guaranteed)
