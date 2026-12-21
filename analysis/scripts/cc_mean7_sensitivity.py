"""Two exploratory sensitivity checks for cc_mean7_pilot.py, without new simulations.

Run from the repository root with
    PYTHONPATH=experiments:intensities venv/bin/python analysis/scripts/cc_mean7_sensitivity.py

The first table compares daily signals on all 36 windows. The second uses PD
as the delay anchor in the four pilot cases instead of M7 as in paired.csv.
"""

import csv

import numpy as np
import pandas as pd

from cc_mean7_pilot import CASE, PILOT, STEP

LAGS = {
    "previous_day": (1,),
    "previous_week": (7,),
    "mean_7_days": range(1, 8),
    "mean_7_same_weekdays": range(7, 50, 7),
    "known_future": (0,),
}


def select(profile):
    return np.argsort(-profile, axis=1, kind="stable")[:, :24]


def premium(values, slots):
    mean = values.mean(axis=1)
    if (mean <= 0).any():
        raise ValueError("premium requires a positive daily mean")
    return 100 * (np.take_along_axis(values, slots, axis=1).mean(axis=1) / mean - 1)


def compare_forecasts(history):
    """49 previous days and 28 target days. Integer sums preserve exact ties."""
    if history.shape != (77, 96) or not np.isfinite(history).all():
        raise ValueError("incomplete 49-day history or target")
    units = np.rint(history * 10000).astype(np.int64)
    actual = units[49:]
    oracle = select(actual)
    for name, lags in LAGS.items():
        # The normalization by each day's mean cancels the number of lags.
        predicted = sum(units[49 - k:77 - k] for k in lags)
        chosen = select(predicted)
        realized = premium(actual, chosen)
        expected = premium(predicted, chosen)
        hit = np.mean([len(set(x) & set(y)) / 24 for x, y in zip(oracle, chosen)])
        yield dict(forecast=name, predicted_premium_pct=expected.mean(), realized_premium_pct=realized.mean(),
                   quartile_hit_pct=100 * hit, negative_days_pct=100 * (realized < 0).mean(),
                   spearman=pd.Series(expected).rank().corr(pd.Series(realized).rank()))


def windows():
    from prepare_cc_mean7 import INTENSITIES, compute_window_offset, regional_carbon

    with (INTENSITIES / "windows.csv").open() as stream:
        manifest = list(csv.DictReader(stream))
    for zone in sorted({w["zone"] for w in manifest}):
        values = regional_carbon(zone).to_numpy()
        for window in (w for w in manifest if w["zone"] == zone):
            start = compute_window_offset(window) // STEP
            if start < 49 * 96:
                raise ValueError("fewer than seven previous occurrences of the weekday")
            history = values[start - 49 * 96:start + 28 * 96].reshape(-1, 96)
            for row in compare_forecasts(history):
                yield dict(zone=zone, window=window["start_date"], **row)


def reverse_pairs(case):
    curve = case[case.forecast == "mean_7_days"].sort_values("delta_wrt_h")
    x = curve.delta_wrt_h.to_numpy()
    if len(x) != 3 or (np.diff(x) <= 0).any():
        raise ValueError("ambiguous M7 interpolation")
    for _, anchor in case[case.forecast == "previous_day"].iterrows():
        row = dict(anchor[CASE + ["name", "withheld_nodes", "delta_wrt_h"]])
        h = anchor.delta_wrt_h
        row["supported"] = bool(x[0] <= h <= x[-1])
        for col in ("saving_pct", "saving_weeks_pct", "saving_days_pct", "saving_intraday_pct"):
            row[f"m7_minus_pd_{col}"] = np.interp(h, x, curve[col]) - anchor[col] if row["supported"] else np.nan
        yield row


if __name__ == "__main__":
    folder = PILOT / "eval-grid"
    carbon = pd.read_csv(folder / "carbon.csv")
    pairs = pd.DataFrame([row for _, case in carbon.groupby(CASE) for row in reverse_pairs(case)])
    forecasts = pd.DataFrame(windows())
    forecasts.to_csv(folder / "forecast-windows.csv", index=False, mode="x")
    pairs.to_csv(folder / "pd-anchor.csv", index=False, mode="x")
