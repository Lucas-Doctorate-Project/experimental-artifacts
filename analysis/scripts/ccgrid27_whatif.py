"""What-if bounds on the CCGrid 2027 EASY schedules, computed offline like the paper's offline baselines.

python analysis/scripts/ccgrid27_whatif.py <testbed root> <new output dir>

Scenarios, all from the 108 finished EASY runs, delay measured from each job's EASY start:
- capacity: offline shifting on a machine with more nodes; emissions counted on the
  original machine, with the switched-off draw of the extra nodes reported apart;
- forecast: delay-only bound and offline shifting that choose starts with the
  previous-day forecast issued at the EASY start and are scored on the actual trace;
- suspend: each job may run in pieces anywhere in [S_j, S_j + p_j + H], no capacity
  limit and no checkpoint cost, so its run time fills the cleanest steps of that interval.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "analysis/scripts"))

import cats  # noqa: E402
import helpers  # noqa: E402
from ccgrid27_data import HORIZON, awrt, carbon_g, easy_runs, load, platform, signal  # noqa: E402
from offline_shifting import MAX_PASSES, MIN_RELATIVE_GAIN, grid_span, peak_nodes, shift_jobs, start_candidates  # noqa: E402

CAPACITY_FACTORS = (1.0, 1.1, 1.25, 1.5, 2.0, 100.0)
BUDGETS = (6, 24)
WORKERS = 8
GRID = 900


def history(run: dict) -> np.ndarray:
    """Intensity from -86400 s on the 15-minute grid, as the policies' previous-day forecast reads it."""
    trace = Path(run["environmental_trace"]).stem
    table = pd.read_csv(ROOT / "experiments/options/ccgrid27/history" / f"{trace}.csv")
    if not np.array_equal(table.timestamp, np.arange(len(table)) * GRID - 86400):
        raise ValueError(f"irregular history grid for {trace}")
    return table.value.to_numpy()


def greedy(occupied0, starts0, durations, nodes, shiftable, candidates, scores, capacity):
    """offline_shifting.shift_jobs with the choice made on `scores` instead of the actual intensity."""
    starts = starts0.copy()
    occupied = occupied0.copy()
    chosen = {i: int(np.flatnonzero(candidates[i] == starts0[i])[0]) for i in shiftable}
    best = np.array([scores[i].min() for i in shiftable])
    for passes in range(1, MAX_PASSES + 1):
        current = np.array([scores[i][chosen[i]] for i in shiftable])
        moves = 0
        for position in np.argsort(best - current):
            i = shiftable[position]
            limit = current[position] * (1 - MIN_RELATIVE_GAIN)
            if best[position] >= limit:
                break
            first, last = grid_span(starts[i], durations[i])
            occupied[first:last] -= nodes[i]
            for choice in np.argsort(scores[i], kind="stable"):
                if scores[i][choice] >= limit:
                    occupied[first:last] += nodes[i]
                    break
                first_new, last_new = grid_span(candidates[i][choice], durations[i])
                if occupied[first_new:last_new].max() + nodes[i] <= capacity:
                    occupied[first_new:last_new] += nodes[i]
                    starts[i] = candidates[i][choice]
                    chosen[i] = choice
                    moves += 1
                    break
            else:
                occupied[first:last] += nodes[i]
        if moves == 0:
            break
    return starts


def occupancy(starts, durations, nodes):
    slots = int(np.ceil(HORIZON / 60)) + 1
    changes = np.zeros(slots + 1)
    np.add.at(changes, (starts // 60).astype(int), nodes)
    np.add.at(changes, np.ceil((starts + durations) / 60).astype(int), -nodes)
    return np.cumsum(changes)[:slots]


def suspend_cost(carbon: dict, start: float, duration: float, budget: float) -> float:
    """Least intensity integral of `duration` seconds of work placed anywhere in [start, start + duration + budget]."""
    end = min(start + duration + budget, HORIZON)
    times = carbon["times"]
    inner = times[(times > start) & (times < end)]
    edges = np.r_[start, inner, end]
    lengths = np.diff(edges)
    values = carbon["values"][np.searchsorted(times, edges[:-1], side="right") - 1]
    order = np.argsort(values, kind="stable")
    taken = np.minimum(lengths[order], np.maximum(duration - np.r_[0, np.cumsum(lengths[order])[:-1]], 0))
    if abs(taken.sum() - duration) > 1e-6:
        raise ValueError(f"suspend window [{start}, {end}] holds less than {duration} s")
    return float(np.dot(taken, values[order]))


def scenario_rows(run: dict) -> list[dict]:
    machine, carbon = platform(run["platform"]), signal(run["environmental_trace"])
    jobs = load(run["name"])
    past = history(run)
    if not np.allclose(past[96 : 96 + 100], carbon["values"][:100]):
        raise ValueError(f"{run['name']}: history and trace disagree")
    easy_total = carbon_g(jobs, machine, carbon)
    easy_awrt = awrt(jobs)
    S = jobs.starting_time.to_numpy()
    p = jobs.execution_time.to_numpy()
    q = jobs.requested_number_of_resources.to_numpy()
    increment = (machine["busy_w"] - machine["idle_w"]) / helpers.J_PER_KWH
    shiftable = np.flatnonzero(~jobs.is_context.to_numpy() & (p > 0))
    base = {k: run[k] for k in ("workload", "zone", "window", "trace")}
    rows = []

    def shifted_metrics(starts):
        shifted = jobs.assign(starting_time=starts, finish_time=starts + p, waiting_time=starts - jobs.submission_time)
        return (
            100 * (1 - carbon_g(shifted, machine, carbon) / easy_total),
            100 * (awrt(shifted) / easy_awrt - 1),
        )

    def placement_saving(starts):
        chosen = helpers.integral(carbon, starts[shiftable], starts[shiftable] + p[shiftable])
        easy = helpers.integral(carbon, S[shiftable], S[shiftable] + p[shiftable])
        return 100 * increment * float(np.dot(q[shiftable], easy - chosen)) / easy_total

    for budget in BUDGETS:
        H = budget * 3600
        # capacity
        for factor in CAPACITY_FACTORS:
            bigger = machine | {"nodes": int(round(machine["nodes"] * factor))}
            starts, _ = shift_jobs(jobs, carbon, bigger, HORIZON, budget)
            saving, response = shifted_metrics(starts)
            extra_off = (
                (bigger["nodes"] - machine["nodes"]) * machine["idle_w"] * helpers.integral(carbon, 0, HORIZON)
                / helpers.J_PER_KWH
            )
            rows.append(
                base
                | {
                    "scenario": "capacity",
                    "hours": budget,
                    "factor": factor,
                    "saving_pct": saving,
                    "response_pct": response,
                    "peak_nodes": peak_nodes(starts, p, q),
                    "extra_off_pct": 100 * float(extra_off) / easy_total,
                }
            )
        # forecast: perfect and previous-day choice, actual scoring
        candidates = {i: start_candidates(carbon, S[i], p[i], H, HORIZON) for i in shiftable}
        actual = {i: q[i] * helpers.integral(carbon, candidates[i], candidates[i] + p[i]) for i in shiftable}
        forecast = {
            i: q[i] * cats.previous_day_costs(np.array([S[i]]), np.array([p[i]]), past, candidates[i] - S[i])[0]
            for i in shiftable
        }
        occupied = occupancy(S, p, q)
        for name, scores in (("known_future", actual), ("previous_day", forecast)):
            bound = S.copy()
            for i in shiftable:
                bound[i] = candidates[i][int(np.argmin(scores[i]))]
            rows.append(
                base
                | {
                    "scenario": f"bound_{name}",
                    "hours": budget,
                    "saving_pct": placement_saving(bound),
                    "response_pct": np.nan,
                }
            )
            starts = greedy(occupied, S, p, q, shiftable, candidates, scores, machine["nodes"])
            if peak_nodes(starts, p, q) > machine["nodes"]:
                raise ValueError(f"{run['name']}: {name} shifting exceeds capacity")
            saving, response = shifted_metrics(starts)
            rows.append(base | {"scenario": f"shift_{name}", "hours": budget, "saving_pct": saving, "response_pct": response})
        # suspend and resume
        best = np.array([suspend_cost(carbon, S[i], p[i], H) for i in shiftable])
        easy = helpers.integral(carbon, S[shiftable], S[shiftable] + p[shiftable])
        rows.append(
            base
            | {
                "scenario": "suspend_bound",
                "hours": budget,
                "saving_pct": 100 * increment * float(np.dot(q[shiftable], easy - best)) / easy_total,
                "response_pct": np.nan,
            }
        )
    return rows


def main() -> None:
    out = Path(sys.argv[2])
    out.mkdir(parents=True)
    runs = easy_runs()
    if len(runs) != 108:
        raise ValueError(f"expected 108 EASY runs, got {len(runs)}")
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [row for result in pool.map(scenario_rows, runs.to_dict("records")) for row in result]
    table = pd.DataFrame(rows)
    table.to_csv(out / "whatif.csv", index=False)
    print(f"{len(table)} rows saved to {out}")


if __name__ == "__main__":
    main()
