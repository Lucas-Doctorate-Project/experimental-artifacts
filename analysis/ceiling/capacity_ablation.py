"""Measure how much of the hourly fluid optimum is lost to shared machine capacity.

Both optimizations keep the same EASY reference, per-job work, width, admissible
hours and delay budget. Only the second imposes the machine rows. The budget
limits the shift of the replay work's hourly center of mass relative to EASY.

Run from the repository root. See analysis/README.md for inputs and outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import OptimizeResult, linprog

import capacity_results as capacity
import ladder_results as ladder
from ladder_results import helpers
import cats
import footprint_scales as scales

HORIZON_S = 37 * 86400
AREA_TOL = 1e-4  # node-seconds
DELAY_TOL_H = 1e-7
REDUCTION_TOL_PP = 1e-6
RELEASES = ("submit", "easy")


@dataclass(frozen=True)
class Optimum:
    busy: np.ndarray
    reduction_pct: float
    delay_h: float
    gap_pp: float


@dataclass(frozen=True)
class PairedProblem:
    """Inputs common to both solves, including the optional global delay row."""

    lp: capacity.CapacityLP
    intensity: np.ndarray
    easy_exposure: float
    costs: np.ndarray
    bounds: np.ndarray
    budget_h: float | None
    delay_row: sp.csr_matrix
    delay_limit: np.ndarray


def project_easy(lp: capacity.CapacityLP, schedule: pd.DataFrame) -> np.ndarray:
    """EASY node-seconds in each job-hour variable, including partial hours."""
    replay = schedule[~schedule.job_id.str.startswith("ctx_")]
    job = np.repeat(np.arange(len(replay)), np.diff(lp.work_matrix.indptr))
    left = lp.slot_of_variable * lp.slot_seconds
    first = np.maximum(left, replay.starting_time.to_numpy()[job])
    last = np.minimum(left + lp.slot_seconds, replay.finish_time.to_numpy()[job])
    return np.maximum(0, last - first) * replay.requested_number_of_resources.to_numpy()[job]


def respects_job_limits(lp: capacity.CapacityLP, x: np.ndarray) -> bool:
    return (np.isfinite(x).all() and np.all(x >= -AREA_TOL)
            and np.all(x <= lp.width_limit + AREA_TOL)
            and np.all(np.abs(lp.work_matrix @ x - lp.work) <= AREA_TOL))


def check_easy_projection(lp: capacity.CapacityLP, schedule: pd.DataFrame) -> None:
    """EASY must remain feasible even in the more restricted of the two LPs."""
    x = project_easy(lp, schedule)
    if (not respects_job_limits(lp, x)
            or np.any(np.abs(lp.machine_matrix @ x - lp.easy_busy) > AREA_TOL)
            or np.any(lp.easy_busy > lp.free_capacity + AREA_TOL)):
        raise ValueError("EASY violates the job bounds, work or machine capacity")


def build_delay_constraint(lp: capacity.CapacityLP, budget_h: float | None) -> tuple[sp.csr_matrix, np.ndarray]:
    """Bound the work's first moment by EASY's first moment plus B times total work."""
    if budget_h is None:
        return sp.csr_matrix((0, len(lp.slot_of_variable))), np.empty(0)
    if not np.isfinite(budget_h) or budget_h < 0:
        raise ValueError("The delay budget must be finite and nonnegative")
    centers = lp.slot_centers_h
    row = sp.csr_matrix(centers[lp.slot_of_variable][None, :])
    limit = centers @ lp.easy_busy + budget_h * lp.work.sum()
    return row, np.array([limit])


def prepare_pair(lp: capacity.CapacityLP, intensity: np.ndarray, budget_h: float | None) -> PairedProblem:
    if len(intensity) < lp.slots:
        raise ValueError(f"Need {lp.slots} hours of intensity, got {len(intensity)}")
    intensity = intensity[:lp.slots]
    easy = intensity @ lp.easy_busy
    if not np.isfinite(easy) or easy <= 0 or np.any(intensity < 0):
        raise ValueError("Need nonnegative intensities and positive EASY exposure")
    row, limit = build_delay_constraint(lp, budget_h)
    return PairedProblem(
        lp=lp, intensity=intensity, easy_exposure=easy, costs=intensity[lp.slot_of_variable],
        bounds=np.column_stack([np.zeros_like(lp.width_limit), lp.width_limit]),
        budget_h=budget_h, delay_row=row, delay_limit=limit,
    )


def run_solver(problem: PairedProblem, *, shared: bool) -> tuple[OptimizeResult, np.ndarray]:
    """Only the shared solve adds the machine rows to the common delay constraint."""
    lp = problem.lp
    constraints, limits = problem.delay_row, problem.delay_limit
    if shared:
        constraints = sp.vstack([constraints, lp.machine_matrix])
        limits = np.r_[limits, lp.free_capacity]
    result = linprog(problem.costs, A_ub=constraints, b_ub=limits, A_eq=lp.work_matrix, b_eq=lp.work,
                     bounds=problem.bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Capacity ablation (shared={shared}) failed: {result.message}")
    return result, limits


def check_feasibility(problem: PairedProblem, x: np.ndarray, busy: np.ndarray, delay: float, *, shared: bool) -> None:
    if (not respects_job_limits(problem.lp, x)
            or (shared and np.any(busy > problem.lp.free_capacity + AREA_TOL))
            or (problem.budget_h is not None and delay > problem.budget_h + DELAY_TOL_H)):
        raise RuntimeError(f"Infeasible optimum (shared={shared})")


def check_dual_gap(
    problem: PairedProblem, result: OptimizeResult, limits: np.ndarray, exposure: float, *, shared: bool
) -> float:
    """Absolute primal-dual discrepancy in percentage points of EASY exposure."""
    # Lower bounds are zero. Include the upper-bound marginals in the dual.
    dual = (result.eqlin.marginals @ problem.lp.work + result.ineqlin.marginals @ limits
            + result.upper.marginals @ problem.lp.width_limit)
    gap = 100 * abs(exposure - dual) / problem.easy_exposure
    if not np.isfinite(gap) or gap > REDUCTION_TOL_PP:
        raise RuntimeError(f"Primal-dual discrepancy of {gap} pp (shared={shared})")
    return gap


def solve_optimum(problem: PairedProblem, *, shared: bool) -> Optimum:
    result, limits = run_solver(problem, shared=shared)
    busy = problem.lp.machine_matrix @ result.x
    delay = capacity.compute_delay_h(problem.lp, busy)
    check_feasibility(problem, result.x, busy, delay, shared=shared)

    exposure = problem.intensity @ busy
    gap = check_dual_gap(problem, result, limits, exposure, shared=shared)
    return Optimum(busy, 100 * (1 - exposure / problem.easy_exposure), delay, gap)


def solve_pair(lp: capacity.CapacityLP, intensity: np.ndarray, budget_h: float | None) -> tuple[Optimum, Optimum]:
    """Return the optima without and with the shared hourly capacity constraint."""
    problem = prepare_pair(lp, intensity, budget_h)
    free = solve_optimum(problem, shared=False)
    shared = solve_optimum(problem, shared=True)
    if shared.reduction_pct < -REDUCTION_TOL_PP or shared.reduction_pct > free.reduction_pct + REDUCTION_TOL_PP:
        raise RuntimeError("Expected 0 <= shared reduction <= unrestricted reduction")
    return free, shared


def split_loss_by_scale(values: np.ndarray, busy_difference: np.ndarray, easy: float, loss: float) -> dict:
    """Split the original signal before hourly averaging. Keep both optimal profiles fixed."""
    signal = dict(values=values, times=np.arange(len(values)) * ladder.DELTA_SECONDS)
    parts = scales.split_signal_by_time_scale(signal)
    hourly = np.stack([capacity.average_by_slot(parts[key]["values"])[:len(busy_difference)] for key in scales.SCALES])
    components = 100 * (hourly @ busy_difference) / easy
    if abs(components.sum() - loss) > REDUCTION_TOL_PP:
        raise RuntimeError("Time scales do not add up to the paired loss")
    return {f"{key}_pp": value for key, value in zip(scales.SCALES, components)}


def relative_loss_pct(free: Optimum, shared: Optimum) -> float:
    if free.reduction_pct <= REDUCTION_TOL_PP:
        return np.nan
    return 100 * (1 - shared.reduction_pct / free.reduction_pct)


def measure_loss(lp: capacity.CapacityLP, values: np.ndarray, budget_h: float | None) -> dict:
    """Optimize the full grid signal, then account for the loss by time scale."""
    intensity = capacity.average_by_slot(values)[:lp.slots]
    free, shared = solve_pair(lp, intensity, budget_h)
    easy = intensity @ lp.easy_busy
    loss = free.reduction_pct - shared.reduction_pct
    components = split_loss_by_scale(values, shared.busy - free.busy, easy, loss)
    return dict(
        at_easy=easy / lp.work.sum(), inf_pct=free.reduction_pct, cap_pct=shared.reduction_pct,
        loss_pp=loss, loss_pct=relative_loss_pct(free, shared),
        d_inf_h=free.delay_h, d_cap_h=shared.delay_h, **components,
        gap_inf_pp=free.gap_pp, gap_cap_pp=shared.gap_pp,
    )


def schedule_signature(jobs: pd.DataFrame) -> str:
    """Digest of the EASY schedule at the simulation export precision, independent of the signal."""
    fields = ["job_id", "submission_time", "requested_number_of_resources", "requested_time",
              "starting_time", "execution_time", "finish_time"]
    rows = jobs.sort_values("job_id")[fields].itertuples(index=False, name=None)
    signature = "".join(
        f"{job} {int(n)} {sub:.6f} {req:.6f} {start:.6f} {runtime:.6f} {end:.6f}\n"
        for job, sub, n, req, start, runtime, end in rows
    )
    return hashlib.sha256(signature.encode()).hexdigest()


def check_workload(jobs: pd.DataFrame, workload_path: str, machine: dict) -> None:
    """Require the declared work and context, including jobs at the walltime boundary."""
    raw = json.loads((helpers.ROOT / "experiments" / workload_path).read_text())
    expected = pd.DataFrame(raw["jobs"]).sort_values("id")
    if raw["nb_res"] != machine["nodes"] or not np.array_equal(expected.id, jobs.job_id):
        raise ValueError(f"EASY job IDs or machine size differ from {workload_path}")
    check_job_requests(jobs, expected, workload_path)
    runtime = expected_runtimes(expected, raw["profiles"], machine["speed_flops"], workload_path)
    if not np.allclose(jobs.execution_time, runtime, rtol=0, atol=2e-6):
        raise ValueError(f"EASY runtimes differ from {workload_path}")


def check_job_requests(jobs: pd.DataFrame, expected: pd.DataFrame, workload_path: str) -> None:
    for column, reference in [
        ("profile", expected.profile), ("submission_time", expected.subtime),
        ("requested_number_of_resources", expected.res), ("requested_time", expected.walltime),
    ]:
        if not np.array_equal(jobs[column], reference):
            raise ValueError(f"EASY {column} differs from {workload_path}")


def expected_runtimes(jobs: pd.DataFrame, profiles: dict, speed: float, workload_path: str) -> np.ndarray:
    requested = [profiles[name] for name in jobs.profile]
    if any(p["type"] != "parallel_homogeneous" or p.get("com", 0) != 0 for p in requested):
        raise ValueError(f"Unsupported profile in {workload_path}")
    return np.array([p["cpu"] for p in requested]) / speed


@dataclass(frozen=True)
class Reference:
    workload: str
    folder: Path
    nodes: int
    signature: str


def select_easy_runs(runs: pd.DataFrame, workload: str, files: list[str]) -> pd.DataFrame:
    group = runs[runs.workload == workload]
    if group[["platform", "workload_path"]].drop_duplicates().shape[0] != 1:
        raise ValueError(f"Expected one platform and workload for {workload}")
    selected = group[group.file.isin(files)].sort_values("file")
    if set(selected.file) != set(files):
        raise ValueError(f"Missing EASY runs for {workload}: {sorted(set(files) - set(selected.file))}")
    return selected


def check_easy_times(jobs: pd.DataFrame, folder: Path) -> None:
    duration = jobs.finish_time - jobs.starting_time
    if (np.any(jobs.submission_time < 0) or np.any(jobs.starting_time < jobs.submission_time)
            or jobs.finish_time.max() > HORIZON_S
            or not np.allclose(duration, jobs.execution_time, rtol=0, atol=2e-6)):
        raise ValueError(f"Invalid EASY times in {folder}")


def validate_reference(runs: pd.DataFrame) -> Reference:
    """Check the first EASY against the input and all selected schedules against that EASY."""
    first = runs.iloc[0]
    machine = helpers.platform(first.platform)
    reference = capacity.load_easy_schedule(first.folder)
    check_workload(reference, first.workload_path, machine)
    digest = schedule_signature(reference)
    for run in runs.itertuples():
        jobs = reference if run.folder == first.folder else capacity.load_easy_schedule(run.folder)
        cats.check_schedule(jobs, reference, machine["nodes"])
        check_easy_times(jobs, run.folder)
        if schedule_signature(jobs) != digest:
            raise ValueError(f"EASY schedule differs between {first.folder} and {run.folder}")
    return Reference(first.workload, first.folder, machine["nodes"], digest)


def references(campaign: Path, outputs: Path, files: list[str], reuse_easy: str | None) -> list[Reference]:
    """Validate all selected EASY runs, or a single explicitly named reference per workload."""
    runs = capacity.locate_easy_runs(campaign, outputs)
    wanted = files if reuse_easy is None else [f"traces/{reuse_easy}.csv"]
    return [validate_reference(select_easy_runs(runs, workload, wanted)) for workload in ladder.WORKLOAD_NAMES]


@lru_cache(maxsize=8)
def build_model(ref: Reference, release: str, edge: str, lateness_h: float) -> capacity.CapacityLP:
    """Cache only the signal-independent constraints in each worker."""
    jobs = capacity.load_easy_schedule(ref.folder)
    if schedule_signature(jobs) != ref.signature:
        raise ValueError(f"EASY changed after validation in {ref.folder}")
    if jobs.loc[~jobs.is_context, "finish_time"].max() + 3600 * lateness_h > HORIZON_S:
        raise ValueError(f"Deadline exceeds the 37-day accounting horizon in {ref.folder}")
    lp = capacity.build_capacity_lp(jobs, ref.nodes, lateness_h, release=release, cut_edges=edge == "cut")
    check_easy_projection(lp, jobs)
    return lp


@dataclass(frozen=True)
class Case:
    window: pd.Series
    reference: Reference
    release: str
    edges: tuple[str, ...]
    lateness_h: float
    budget_h: float | None


def measure_signal(case: Case, trace: ladder.IntensityTrace, signal: str, edge: str, lp: capacity.CapacityLP) -> dict:
    values = getattr(trace, signal)
    if len(values) * ladder.DELTA_SECONDS < HORIZON_S:
        raise ValueError(f"Short signal in {trace.name}")
    measures = measure_loss(lp, values, case.budget_h)
    return dict(trace=trace.name, zone=trace.zone, season=trace.season, workload=case.reference.workload,
                signal=signal, release=case.release, edge=edge, max_lateness_h=case.lateness_h,
                budget_h=case.budget_h, **measures)


def compute_case(case: Case) -> list[dict]:
    trace = ladder.load_trace(case.window)
    rows = []
    for edge in case.edges:
        lp = build_model(case.reference, case.release, edge, case.lateness_h)
        for signal in ladder.SIGNALS:
            rows.append(measure_signal(case, trace, signal, edge, lp))
    return rows


def select_windows(pilot: bool, traces: list[str] | None) -> pd.DataFrame:
    windows = ladder.load_windows()
    if pilot:
        groups = windows.sort_values("start_date").groupby(["zone", "season"])
        if groups.ngroups != 12 or not groups.size().eq(3).all():
            raise ValueError("Pilot requires three dates per zone and season in each of 12 groups")
        windows = groups.nth(1)
    if traces:
        names = windows.file.map(lambda path: Path(path).stem)
        if set(traces) - set(names):
            raise ValueError(f"Unknown traces: {sorted(set(traces) - set(names))}")
        windows = windows[names.isin(traces)]
    if windows.empty or not windows.file.is_unique:
        raise ValueError("Need distinct signal windows")
    return windows.sort_values("file")


def summarize(paired: pd.DataFrame) -> pd.DataFrame:
    """Medians of within-window quantities. Count the support for relative losses."""
    keys = ["zone", "workload", "signal", "release", "edge", "max_lateness_h", "budget_h"]
    if paired.duplicated(["trace", *keys[1:]]).any():
        raise ValueError("Duplicate ablation case")
    metrics = ["inf_pct", "cap_pct", "loss_pp", "loss_pct", "d_inf_h", "d_cap_h",
               "weeks_pp", "days_pp", "intraday_pp"]
    groups = pd.concat([paired, paired.assign(zone="all")]).groupby(keys, dropna=False)
    summary = groups[metrics].median()
    summary["windows"] = groups.size()
    summary["n_relative"] = groups.loss_pct.count()
    summary["below_half"] = groups.loss_pct.agg(lambda r: (r < 50).sum())
    for column in ("loss_pp", "loss_pct"):
        for quartile in (25, 75):
            summary[f"{column}_q{quartile}"] = groups[column].quantile(quartile / 100)
    return summary.reset_index()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign", type=Path, help="campaign TOML with EASY runs")
    parser.add_argument("outputs", type=Path, help="campaign outputs with out_jobs.csv per EASY run")
    parser.add_argument("destination", type=Path, help="new directory for results")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-lateness-h", type=float, default=6.0, help="H after each EASY finish (default 6)")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--budget-h", type=float, default=1.0, help="hourly center-of-mass delay B (default 1)")
    budget.add_argument("--no-budget", action="store_const", dest="budget_h", const=None,
                        help="omit the global delay constraint, keeping the individual deadlines")
    parser.add_argument("--edge", choices=("cut", "whole", "both"), default="cut")
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--pilot", action="store_true", help="middle date of each zone and season")
    panel.add_argument("--trace", action="append", help="select one window by name, repeatable")
    parser.add_argument("--reuse-easy", metavar="TRACE",
                        help="read only the EASY runs of this trace for all selected signals")
    return parser


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.destination.exists():
        parser.error(f"Destination already exists: {args.destination}")
    if args.workers < 1:
        parser.error("Need at least one worker")
    for value in (args.max_lateness_h, args.budget_h):
        if value is not None and (not np.isfinite(value) or value < 0):
            parser.error("H and B must be nonnegative finite hours")
    args.edges = ("whole", "cut") if args.edge == "both" else (args.edge,)
    return args


def build_cases(windows: pd.DataFrame, refs: list[Reference], args: argparse.Namespace) -> list[Case]:
    return [Case(window, ref, release, args.edges, args.max_lateness_h, args.budget_h)
            for _, window in windows.iterrows() for ref in refs for release in RELEASES]


def run_cases(cases: list[Case], workers: int) -> pd.DataFrame:
    rows = []
    cases_per_window = len(ladder.WORKLOAD_NAMES) * len(RELEASES)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, group in enumerate(pool.map(compute_case, cases), 1):
            rows.extend(group)
            if i % cases_per_window == 0:
                print(f"{i}/{len(cases)} {group[0]['trace']}", flush=True)
    return pd.DataFrame(rows)


def build_manifest(args: argparse.Namespace, windows: pd.DataFrame, refs: list[Reference]) -> dict:
    sources = [__file__, capacity.__file__, ladder.__file__, helpers.__file__, cats.__file__, scales.__file__]
    return dict(
        campaign=str(args.campaign), outputs=str(args.outputs), reuse_easy=args.reuse_easy,
        max_lateness_h=args.max_lateness_h, budget_h=args.budget_h, edges=args.edges, facility="grid",
        slot_seconds=capacity.SLOT_SECONDS, solver="scipy.optimize.linprog/highs",
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        references={r.workload: dict(run=r.folder.name, nodes=r.nodes, sha256=r.signature) for r in refs},
        signal_sha256={file: hashlib.sha256((helpers.ROOT / "intensities" / file).read_bytes()).hexdigest()
                       for file in windows.file},
        code_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in map(Path, sources)},
    )


def write_results(destination: Path, paired: pd.DataFrame, summary: pd.DataFrame, manifest: dict) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    paired.to_csv(destination / "paired.csv", index=False)
    summary.to_csv(destination / "summary.csv", index=False)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(paired)} pairs to {destination}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    windows = select_windows(args.pilot, args.trace)
    refs = references(args.campaign, args.outputs, list(windows.file), args.reuse_easy)
    cases = build_cases(windows, refs, args)
    paired = run_cases(cases, args.workers)
    summary = summarize(paired)
    manifest = build_manifest(args, windows, refs)
    write_results(args.destination, paired, summary, manifest)


if __name__ == "__main__":
    main()
