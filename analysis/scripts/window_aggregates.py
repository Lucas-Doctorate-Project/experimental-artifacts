"""Evaluation metrics summarized over the windows of each workload and zone (country).

Reads the runs.csv and comparisons.csv that evaluation_metrics.py writes, and
writes three tables to a new directory. Each row summarizes one value over the
windows of one workload, zone, signal and facility:

- windows: the windows with a row, and n: those where the value is defined;
- median, q1 and q3 (quartiles) over the n windows;
- ci_low and ci_high: the sorted values that bound the median with at least
  95% confidence, by the binomial count of values below it, NaN under 6 windows;
- positive: the windows where the value is above 0.

Values are paired: each one is computed within a window, against that window's
EASY run or another curve in it, and only then summarized. Zones are never
pooled, because savings in pp depend on how much each country's signal varies.

- points.csv: every metric of runs.csv per run setting of each curve, such as
  EASY-CR at a 6 h delay limit, and bounded_slowdown_ratio, the run's bounded
  slowdown over its EASY run's. The exchange rates and the ratio are the median
  of each window's value, not a ratio of medians.
- gaps.csv: the gap to each other curve at the run's own ΔWRT. positive counts
  the windows where the run saves more, out of n. In a window where the run's
  ΔWRT is outside the other curve, the gap is undefined, and under
  MIN_WINDOW_SHARE of the windows the row keeps windows, n and positive but no
  statistics.
- curves.csv: each curve read at the ΔWRT of DELAY_GRID_H in every window, by
  saving_pct and by ceiling_reduction (T3's base), and, with --ceiling, T3's
  reachable and guaranteed reductions on that base. Curves are never
  extrapolated, so a far grid point is defined only in the windows whose curve
  reaches it. Under MIN_WINDOW_SHARE of the windows, the row keeps windows and
  n but no statistics.

points.csv and curves.csv mark with moves_context the run settings and curves
that moved context jobs in some window. T3's LP keeps those jobs on their EASY
nodes, so such a run is not inside it and its fraction of T3 is approximate.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/window_aggregates.py /tmp/evaluation /tmp/aggregates \\
      --ceiling analysis/ceiling/t3_capacity.csv
"""

import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation_metrics as em
import frontier_metrics as fm

DELAY_GRID_H = (1, 2, 4, 8, 16)
# Below it, only the windows whose curves reach far would remain, which biases the median (curves.csv, gaps.csv).
MIN_WINDOW_SHARE = 0.75
CONFIDENCE = 0.95
GROUP_KEYS = ["workload", "zone", "signal", "facility"]
# What moves a run along its curve, which evaluation_metrics.name_policy_curve leaves out of the curve's name.
POINT_KEYS = ["delay_limit_h", "smoothing_factor", "delay_price_lambda", "withheld_nodes"]
STATISTICS = ["median", "q1", "q3", "ci_low", "ci_high"]
CURVE_MEASURES = ["saving_pct", "ceiling_reduction"]


# --- Summary of one value over windows ----------------------------------------


def compute_median_interval_ranks(n: int, confidence: float = CONFIDENCE) -> tuple[int, int] | None:
    """Ranks, from 1, of the sorted values that bound the median of n windows with at least confidence.

    The number of values below the true median is binomial(n, 1/2), so the r-th
    smallest and the r-th largest values bound it with probability
    1 - 2 P(X < r). Takes the largest such r. None when even the smallest and
    the largest values are not enough, under 6 windows at 95%.
    Example: 12 windows give (3, 10), with 96.1%.
    """
    at_most = np.cumsum([comb(n, k) for k in range(n + 1)]) / 2**n  # P(X <= k)
    rank = int(np.sum(2 * at_most <= 1 - confidence))
    return (rank, n + 1 - rank) if rank else None


def summarize_windows(values: pd.Series) -> dict:
    """Summary of one value over windows, leaving out those where it is NaN. The module docstring lists the keys."""
    defined = values.dropna()
    ordered = np.sort(defined.to_numpy())
    ranks = compute_median_interval_ranks(len(ordered))
    return {
        "windows": len(values),
        "n": len(ordered),
        "median": defined.median(),
        "q1": defined.quantile(0.25),
        "q3": defined.quantile(0.75),
        "ci_low": ordered[ranks[0] - 1] if ranks else np.nan,
        "ci_high": ordered[ranks[1] - 1] if ranks else np.nan,
        "positive": int((defined > 0).sum()),
    }


def summarize_groups(
    table: pd.DataFrame, keys: list[str], column: str, min_window_share: float = 0.0
) -> pd.DataFrame:
    """One row per group of table by keys, with the summary of column over the group's windows.

    Refuses a group with two rows in one window, which would mix runs that
    differ in something keys leave out. A group defined in fewer than
    min_window_share of its windows keeps windows and n but no statistics.
    """
    rows = []
    for key, group in table.groupby(keys, dropna=False):
        described = dict(zip(keys, key))
        if group.window.duplicated().any():
            raise ValueError(f"{described} has two rows in one window; add what tells them apart to POINT_KEYS")
        summary = summarize_windows(group[column])
        if summary["n"] < min_window_share * summary["windows"]:
            summary |= dict.fromkeys(STATISTICS, np.nan)
        rows.append(described | summary)
    return pd.DataFrame(rows)


# --- The three tables ---------------------------------------------------------


def fill_point_keys(runs: pd.DataFrame) -> pd.DataFrame:
    """runs with every POINT_KEYS column, empty where an older runs.csv lacks it."""
    return runs.assign(**{key: runs.get(key, np.nan) for key in POINT_KEYS})


def mark_context_moves(table: pd.DataFrame, runs: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """table with moves_context, True for the rows whose runs moved context jobs in some window.

    Rows without runs, such as T3's in curves.csv, get False.
    """
    moved = fill_point_keys(runs).groupby(keys, dropna=False).context_moved_area_share.max() > 0
    marked = table.merge(moved.rename("moves_context").reset_index(), on=keys, how="left", validate="many_to_one")
    return marked.assign(moves_context=marked.moves_context.eq(True))


def summarize_points(runs: pd.DataFrame) -> pd.DataFrame:
    """Every metric of runs.csv over the windows, per curve and run setting, one row per metric."""
    runs = fill_point_keys(runs).assign(bounded_slowdown_ratio=runs.bounded_slowdown / runs.easy_bounded_slowdown)
    keys = [*GROUP_KEYS, "curve", *POINT_KEYS]
    settings = set(em.DESCRIPTION_COLUMNS + em.JOINT_COLUMNS)
    metrics = [column for column in runs.select_dtypes("number") if column not in settings]
    long = runs.melt(id_vars=[*keys, "window"], value_vars=metrics, var_name="metric")
    return mark_context_moves(summarize_groups(long, [*keys, "metric"], "value"), runs, keys)


def summarize_gaps(comparisons: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """The gap of each run setting to each other curve over the windows. positive counts the windows it wins."""
    gaps = comparisons.merge(fill_point_keys(runs)[["name", "signal", *POINT_KEYS]], on=["name", "signal"],
                             validate="many_to_one")
    return summarize_groups(gaps, [*GROUP_KEYS, "curve", "reference_curve", *POINT_KEYS], "gap_pp", MIN_WINDOW_SHARE)


def read_curves_on_delay_grid(runs: pd.DataFrame, ceiling: pd.DataFrame | None) -> pd.DataFrame:
    """Every curve of every window read at DELAY_GRID_H, one row per window, curve, measure and grid delay."""
    rows = []
    for (workload, zone, window, signal, facility), case in runs.groupby([*em.CASE_KEYS, "signal", "facility"]):
        where = {"workload": workload, "zone": zone, "window": window, "signal": signal, "facility": facility}
        measures = [measure for measure in CURVE_MEASURES if case[measure].notna().any()]
        for curve_name, curve_runs in case.groupby("curve"):
            for measure in measures:
                # frontier_metrics reads a curve's measure from its saving_pct column.
                points = pd.DataFrame({"delay_h": curve_runs.delta_wrt_h, "saving_pct": curve_runs[measure]})
                curve = fm.build_policy_curve(points)
                rows += [
                    where
                    | {"curve": curve_name, "measure": measure, "delay_h": delay_h}
                    | {"value": fm.interpolate_saving_at_delay(curve, delay_h)}
                    for delay_h in DELAY_GRID_H
                ]
        if ceiling is not None:
            rows += read_ceiling_on_delay_grid(case, ceiling, where)
    return pd.DataFrame(rows)


def summarize_curves(readings: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """The readings of read_curves_on_delay_grid over the windows, per curve, measure and grid delay."""
    curves = summarize_groups(readings, [*GROUP_KEYS, "curve", "measure", "delay_h"], "value", MIN_WINDOW_SHARE)
    return mark_context_moves(curves, runs, [*GROUP_KEYS, "curve"])


def read_ceiling_on_delay_grid(case: pd.DataFrame, ceiling: pd.DataFrame, where: dict) -> list[dict]:
    """T3's reachable and guaranteed reductions in one window at DELAY_GRID_H. None for a workload T3 lacks."""
    t3 = em.select_ceiling_curve(ceiling, case.iloc[0], where["signal"])
    if t3.empty:
        return []
    check_ceiling_matches_runs(case, t3)
    rows = []
    for delay_h in DELAY_GRID_H:
        reachable, guaranteed = fm.bound_reduction_at_delay(t3, delay_h)
        for curve_name, value in (("T3 reachable", reachable), ("T3 guaranteed", guaranteed)):
            rows.append(where | {"curve": curve_name, "measure": "ceiling_reduction", "delay_h": delay_h, "value": value})
    return rows


def check_ceiling_matches_runs(case: pd.DataFrame, t3: pd.DataFrame) -> None:
    """Refuse a T3 table other than the one runs.csv was computed with, by recomputing the runs' fractions of T3."""
    measured = case.dropna(subset=["ceiling_fraction_reachable"])
    recomputed = [
        fm.compute_ceiling_fraction(reduction, delay_h, t3)[0]
        for reduction, delay_h in zip(measured.ceiling_reduction, measured.delta_wrt_h)
    ]
    if not np.allclose(recomputed, measured.ceiling_fraction_reachable):
        raise ValueError("--ceiling is not the T3 table runs.csv was computed with")


# --- Command line -------------------------------------------------------------


def write_tables(tables: dict[str, pd.DataFrame], output_dir: Path) -> None:
    """One CSV per table in a new directory, so an earlier result is never overwritten."""
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("evaluation", type=Path, help="the output directory of evaluation_metrics.py")
    parser.add_argument("output_dir", type=Path, help="a new directory for points.csv, gaps.csv and curves.csv")
    parser.add_argument("--ceiling", type=Path, help="the t3_capacity.csv given to evaluation_metrics.py")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    runs = pd.read_csv(args.evaluation / "runs.csv")
    comparisons = pd.read_csv(args.evaluation / "comparisons.csv")
    ceiling = pd.read_csv(args.ceiling) if args.ceiling else None
    readings = read_curves_on_delay_grid(runs, ceiling)
    tables = {
        "points": summarize_points(runs),
        "gaps": summarize_gaps(comparisons, runs),
        "curves": summarize_curves(readings, runs),
    }
    write_tables(tables, args.output_dir)


if __name__ == "__main__":
    main()
