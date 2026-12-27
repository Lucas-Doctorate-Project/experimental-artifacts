"""How much of the saving frontier a policy captured, at the delay it cost.

    fraction = saving of the policy / largest saving of the frontier at the same change in AWRT

Both sides use the hours of the frontier (capacity_lp.py), and not exact times.
A 15-minute job moved from 00:45 to 01:00 is delayed by 0.25 h, but the frontier
counts 1 h. Reading the frontier at 0.25 h would compare the policy with a
schedule that had less delay than it used, and the fraction could pass 100%.
"""

import numpy as np
import pandas as pd

import capacity_lp as cl
import saving_frontier as sf


def select_curve(frontier: pd.DataFrame, run: pd.Series, signal: str) -> pd.DataFrame:
    """The rows of saving_frontier.csv for the EASY run of a policy run, in its facility and in one signal.

    Empty for a workload that the frontier does not cover, such as Trinity.
    Refuses a covered workload without a curve, which is a frontier of other runs.
    """
    curve = frontier[
        (frontier.easy_name == run.easy_name) & (frontier.facility == run.facility) & (frontier.signal == signal)
    ]
    if curve.empty and run.workload in set(frontier.workload):
        raise ValueError(f"the frontier has no {run.facility} {signal} curve for {run.easy_name}")
    return curve


def measure_frontier_fraction(
    easy: pd.DataFrame, policy: pd.DataFrame, intensity_by_instant: np.ndarray, curve: pd.DataFrame
) -> dict:
    """The frontier at the delay of a policy run and the part of it that the run saved, both in %.

    curve comes from select_curve. The fraction is NaN where the frontier has
    nothing to save. The caller checks the assumptions of the frontier.
    """
    intensity = cl.average_by_slot(intensity_by_instant)
    easy_busy, busy = (cl.compute_busy_by_slot(jobs[~jobs.is_context], len(intensity)) for jobs in (easy, policy))
    at_easy = cl.compute_mean_intensity(easy_busy, intensity)
    if not np.isclose(at_easy, curve.at_easy.iloc[0], rtol=1e-6):
        raise ValueError("the frontier was computed from another EASY schedule or another trace")
    saving = 100 * (1 - cl.compute_mean_intensity(busy, intensity) / at_easy)
    available = sf.bound_saving(curve, cl.compute_awrt_change_h(easy_busy, busy))
    return {
        "frontier_saving_pct": available,
        "frontier_fraction_pct": 100 * saving / available if available > cl.SMALLEST_SAVING_PCT else np.nan,
    }
