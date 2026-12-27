"""Summarize the windows of each country: median, quartiles, confidence interval and how many are above zero.

It takes any table with one row per window and case, such as runs.csv of
evaluation_metrics.py, gaps.csv of policy_curves.py or contention_loss.csv.
Every value was computed inside its window, against the EASY run of that window,
and only then is it summarized. A ratio is therefore the median of the ratios of
the windows, and not a ratio of medians.

Usage, from the repository root, with a new output file:

    python analysis/scripts/window_summary.py /tmp/evaluation/runs.csv /tmp/summary.csv \\
      --by config workload signal --values saving_pct awrt_change_h

Each row of the output has one value of one group in one country:

- windows, defined: windows with a row, and those in which the value exists;
- median, q1, q3: over the defined windows;
- ci_low, ci_high: the two observed values that bound the median with at least
  95% confidence, empty with fewer than 6 windows;
- above_zero: defined windows in which the value is positive.

Countries are kept apart, because a saving in % depends on how much the signal of
each one varies. --pool-countries joins them, and only makes sense for a value
that is already relative to its window, such as lost_share_pct. When a value exists in fewer than 3/4 of the windows, only
the counts are given. The windows left would be those that the policy reaches,
and their median would not stand for the country.
"""

import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

STATISTICS = ["windows", "defined", "above_zero", "median", "q1", "q3", "ci_low", "ci_high"]
CONFIDENCE = 0.95
MIN_DEFINED_SHARE = 0.75


def summarize_table(
    table: pd.DataFrame, by: list[str], values: list[str], pool_countries: bool = False
) -> pd.DataFrame:
    """One row per group of by, country and value. Example: summarize_table(runs, ["config", "workload"], ["saving_pct"])."""
    check_one_row_per_window(table, [*by, "zone", "window"])
    keys = by if pool_countries else [*by, "zone"]
    long = table.melt(id_vars=keys, value_vars=values, var_name="value", value_name="measured")
    rows = [
        dict(zip([*keys, "value"], key, strict=True)) | summarize_windows(group.measured)
        for key, group in long.groupby([*keys, "value"], dropna=False)
    ]
    return pd.DataFrame(rows, columns=[*keys, "value", *STATISTICS])


def check_one_row_per_window(table: pd.DataFrame, keys: list[str]) -> None:
    """Refuse groups that mix rows of the same window, which would count a window twice."""
    repeated = table[table.duplicated(keys)]
    if not repeated.empty:
        example = repeated.iloc[0][keys].to_dict()
        raise ValueError(f"more than one row for {example}. Add to --by what tells them apart")


def summarize_windows(measured: pd.Series) -> dict:
    """The summary of one value over its windows, NaN in those where it does not exist."""
    defined = np.sort(measured.dropna().to_numpy(dtype=float))
    counts = {"windows": len(measured), "defined": len(defined), "above_zero": int((defined > 0).sum())}
    if len(defined) < MIN_DEFINED_SHARE * len(measured):
        return counts
    q1, median, q3 = np.quantile(defined, [0.25, 0.5, 0.75])
    return counts | {"median": median, "q1": q1, "q3": q3} | bound_median(defined)


def bound_median(ordered: np.ndarray) -> dict:
    """The observed values that bound the median with at least CONFIDENCE, or nothing if there are too few."""
    rank = find_bound_rank(len(ordered))
    return {} if rank == 0 else {"ci_low": ordered[rank - 1], "ci_high": ordered[-rank]}


def find_bound_rank(windows: int) -> int:
    """Rank r such that the r-th smallest and the r-th largest values bound the median, 0 if none does.

    Each window falls below the true median with probability 1/2, so the count
    below it is binomial. The interval misses the median when fewer than r values
    fall on one side. Example: find_bound_rank(12) gives 3, the 3rd and 10th
    values, with 96% confidence.
    """
    at_most = np.cumsum([comb(windows, k) for k in range(windows + 1)]) / 2**windows
    return int((2 * at_most <= 1 - CONFIDENCE).sum())


# --- Command line -------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("table", type=Path, help="a CSV with the columns zone and window")
    parser.add_argument("output", type=Path, help="the new CSV to write")
    parser.add_argument("--by", nargs="+", required=True, help="columns that tell the groups apart, besides zone")
    parser.add_argument("--values", nargs="+", required=True, help="columns to summarize")
    parser.add_argument("--pool-countries", action="store_true", help="join the windows of all countries")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    return args


def main() -> None:
    args = parse_arguments()
    summary = summarize_table(pd.read_csv(args.table), args.by, args.values, args.pool_countries)
    summary.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
