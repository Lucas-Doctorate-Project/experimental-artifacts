"""Compare policies at the same delay, from the runs.csv of evaluation_metrics.py.

The runs of one policy that differ only in how much delay they allow form a
curve of saving against change in AWRT. The curve starts at EASY, where both
are zero, and joins neighboring runs with straight lines. No run produced the
values between two points, so a value read there is an estimate. Nothing is read
outside the curve.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/policy_curves.py /tmp/evaluation/runs.csv /tmp/policy-curves

It writes two tables:

- gaps.csv: each run against each other curve of its case that it may be compared
  with (are_comparable), at the delay of the run. gap_pp is the saving of the
  run minus the saving of the curve. Curves with fewer than MIN_RUNS runs are
  left out, because their lines would rest on a single run.
- exchange_rates.csv: what each run saved per hour of delay, on average since
  EASY and in the last step of its curve, in percentage points per hour.
"""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

# What tells one curve from another, and how its name shows it. The other settings of runs.csv, such as the
# delay limit, the withheld nodes, the smoothing factor and the price of the delay, move a run along its curve.
CURVE_SETTINGS = {
    "policy": "{}",
    "forecast": "{}",
    "score_signal": "{}",
    "signal_alpha": "alpha {}",
    "score_idle_watts": "idle {} W",
    "include_queue_delay": "delay price, queue {}",
    "dirty_fraction": "dirty fraction {}",
    "plan_ahead": "ahead {}",
    "backfill_reference": "{}",
}
CASE_KEYS = ["workload", "zone", "window", "signal", "facility"]
DECISION_SIGNAL = {"score_signal", "signal_alpha"}
GAP_COLUMNS = [
    "name", "config", *CASE_KEYS, "curve", "awrt_change_h", "saving_pct", "reference_curve", "reference_saving_pct", "gap_pp",
]  # fmt: skip
# With EASY, two runs give a curve three points.
MIN_RUNS = 2


# --- Curves -------------------------------------------------------------------


def load_runs(path: Path) -> pd.DataFrame:
    """The runs of evaluation_metrics.py, with every one of CURVE_SETTINGS as text and a curve name."""
    runs = pd.read_csv(path, dtype={setting: str for setting in CURVE_SETTINGS})
    runs = runs.assign(**{setting: runs.get(setting, pd.Series("", runs.index)).fillna("") for setting in CURVE_SETTINGS})
    return runs.assign(curve=runs.apply(name_curve, axis=1))


def name_curve(run: pd.Series) -> str:
    """Example: "EASY-CR known_future carbon idle 10 W"."""
    return " ".join(text.format(run[setting]) for setting, text in CURVE_SETTINGS.items() if run[setting])


def build_curve(runs: pd.DataFrame) -> pd.DataFrame:
    """The points of one curve, from EASY to the run with the largest delay. EASY has no name."""
    easy = pd.DataFrame({"awrt_change_h": [0.0], "saving_pct": [0.0]})
    points = pd.concat([easy, runs[["name", "awrt_change_h", "saving_pct"]]])
    return points.sort_values("awrt_change_h", ignore_index=True)


def read_curve(curve: pd.DataFrame, awrt_change_h: pd.Series) -> np.ndarray:
    """Saving of a curve at each delay, on the lines between its points. NaN outside it."""
    return np.interp(awrt_change_h, curve.awrt_change_h, curve.saving_pct, left=np.nan, right=np.nan)


# --- Gaps at the same delay ---------------------------------------------------


def compare_curves(runs: pd.DataFrame) -> pd.DataFrame:
    """The rows of gaps.csv, for all cases."""
    gaps = [compare_pair(*pair) for _, case in runs.groupby(CASE_KEYS) for pair in select_pairs(case)]
    return pd.concat(gaps, ignore_index=True) if gaps else pd.DataFrame(columns=GAP_COLUMNS)


def select_pairs(case: pd.DataFrame) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """The runs of one case, by curve, in every pair (compared, reference) that makes sense."""
    curves = [runs for _, runs in case.groupby("curve")]
    return [
        (compared, reference)
        for compared, reference in permutations(curves, 2)
        if are_comparable(compared.iloc[0], reference.iloc[0]) and len(reference) >= MIN_RUNS
    ]


def are_comparable(a: pd.Series, b: pd.Series) -> bool:
    """Whether the difference between two curves has a single cause.

    - The same policy may differ in one thing, such as the forecast or the signal it decides on.
    - Two policies must know the same about the future and decide on the same signal.
    """
    changed = {setting for setting in CURVE_SETTINGS if a[setting] != b[setting]}
    if a.policy == b.policy:
        return len(changed) == 1 or changed == DECISION_SIGNAL
    return know_the_same(a, b) and not changed & DECISION_SIGNAL


def know_the_same(a: pd.Series, b: pd.Series) -> bool:
    """Whether two policies use the same forecast. EASY-CB uses none, only the past, as every causal forecast does."""
    if "" in (a.forecast, b.forecast):
        return "known_future" not in (a.forecast, b.forecast)
    return a.forecast == b.forecast


def compare_pair(compared: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Each run of one curve against another curve, at the delay of the run."""
    reference_saving = read_curve(build_curve(reference), compared.awrt_change_h)
    return compared.assign(
        reference_curve=reference.curve.iloc[0],
        reference_saving_pct=reference_saving,
        gap_pp=compared.saving_pct - reference_saving,
    )[GAP_COLUMNS]


# --- Exchange rates -----------------------------------------------------------


def measure_exchange_rates(runs: pd.DataFrame) -> pd.DataFrame:
    """The rows of exchange_rates.csv, for all cases."""
    keys = [*CASE_KEYS, "curve"]
    rates = [measure_curve_rates(curve).assign(**dict(zip(keys, key, strict=True))) for key, curve in runs.groupby(keys)]
    return pd.concat(rates, ignore_index=True)[["name", *keys, "average_rate_pp_per_h", "marginal_rate_pp_per_h"]]


def measure_curve_rates(runs: pd.DataFrame) -> pd.DataFrame:
    """Saving per hour of delay of each run of a curve. NaN where no delay was added."""
    curve = build_curve(runs)
    added_delay = curve.awrt_change_h.diff()
    rates = curve.assign(
        average_rate_pp_per_h=(curve.saving_pct / curve.awrt_change_h).where(curve.awrt_change_h > 0),
        marginal_rate_pp_per_h=(curve.saving_pct.diff() / added_delay).where(added_delay > 0),
    )
    return rates[rates.name.notna()]


# --- Command line -------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", type=Path, help="the runs.csv of evaluation_metrics.py")
    parser.add_argument("output_dir", type=Path, help="a new directory for gaps.csv and exchange_rates.csv")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists")
    return args


def main() -> None:
    args = parse_arguments()
    runs = load_runs(args.runs)
    gaps, rates = compare_curves(runs), measure_exchange_rates(runs)
    args.output_dir.mkdir(parents=True)
    gaps.to_csv(args.output_dir / "gaps.csv", index=False)
    rates.to_csv(args.output_dir / "exchange_rates.csv", index=False)


if __name__ == "__main__":
    main()
