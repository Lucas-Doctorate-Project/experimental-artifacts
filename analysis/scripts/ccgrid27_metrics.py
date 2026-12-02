"""Paired savings, offline shifting and the delay-only bound for the CCGrid 2027 campaign.

python analysis/scripts/ccgrid27_metrics.py

Writes to analysis/outputs/ccgrid27-analysis/ (a new directory):
- pairs.csv: each policy run against the EASY run of its workload and window, with
  the carbon saving at the platform's idle power and at a third of busy power;
- offline.csv: offline shifting and the delay-only bound of each EASY run at 3, 6, 12
  and 24 h, at both idle powers;
- easy.csv: each EASY run's emissions, AWRT and mean wait.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import cats
import helpers
from ccgrid27_data import (
    HORIZON,
    RESULTS,
    awrt,
    carbon_g,
    easy_name,
    easy_runs,
    idle_third,
    load,
    platform,
    runs,
    signal,
)
from offline_shifting import shift_jobs

BUDGET_HOURS = (3, 6, 12, 24)
WORKERS = 8


def moved_intensity_change(easy: pd.DataFrame, policy: pd.DataFrame, carbon: dict) -> float:
    """Change in the unweighted mean intensity of replay jobs that start at another time than under EASY, in %."""
    replay = ~easy.is_context.to_numpy()
    duration = easy.execution_time.to_numpy()
    start_easy, start_policy = easy.starting_time.to_numpy(), policy.starting_time.to_numpy()
    moved = replay & (np.abs(start_policy - start_easy) > 1) & (duration > 0)
    if not moved.any():
        return np.nan
    start_easy, start_policy, duration = start_easy[moved], start_policy[moved], duration[moved]
    before = helpers.integral(carbon, start_easy, start_easy + duration) / duration
    after = helpers.integral(carbon, start_policy, start_policy + duration) / duration
    return float(100 * (after.mean() / before.mean() - 1))


def pair(run: dict) -> dict:
    machine, carbon = platform(run["platform"]), signal(run["environmental_trace"])
    easy, jobs = load(easy_name(run)), load(run["name"])
    cats.check_schedule(jobs, easy, machine["nodes"])
    third = idle_third(machine)
    return {
        "name": run["name"],
        "saving_pct": 100 * (1 - carbon_g(jobs, machine, carbon) / carbon_g(easy, machine, carbon)),
        "saving_idle3_pct": 100
        * (1 - carbon_g(jobs, machine, carbon, third) / carbon_g(easy, machine, carbon, third)),
        "response_pct": 100 * (awrt(jobs) / awrt(easy) - 1),
        "moved_intensity_pct": moved_intensity_change(easy, jobs, carbon),
        "context_late": int((jobs.is_context & jobs.job_id.str.startswith("ctx_1run") & (jobs.starting_time > 0)).sum()),
    }


def shift(run: dict) -> list[dict]:
    """Offline shifting and the delay-only bound of one EASY run, carbon only."""
    machine, carbon = platform(run["platform"]), signal(run["environmental_trace"])
    jobs = load(run["name"])
    third = idle_third(machine)
    easy_awrt = awrt(jobs)
    bounds = {
        idle: helpers.relaxed_opportunity(
            jobs, carbon, machine | {"idle_w": idle}, HORIZON, "carbon", BUDGET_HOURS, allow_advance=False
        ).set_index("delay_hours")
        for idle in (machine["idle_w"], third)
    }
    rows = []
    for budget in BUDGET_HOURS:
        starts, passes = shift_jobs(jobs, carbon, machine, HORIZON, budget)
        shifted = jobs.assign(
            starting_time=starts, finish_time=starts + jobs.execution_time, waiting_time=starts - jobs.submission_time
        )
        rows.append(
            {
                "workload": run["workload"],
                "zone": run["zone"],
                "window": run["window"],
                "trace": run["trace"],
                "hours": budget,
                "saving_pct": 100 * (1 - carbon_g(shifted, machine, carbon) / carbon_g(jobs, machine, carbon)),
                "saving_idle3_pct": 100
                * (1 - carbon_g(shifted, machine, carbon, third) / carbon_g(jobs, machine, carbon, third)),
                "response_pct": 100 * (awrt(shifted) / easy_awrt - 1),
                "bound_saving_pct": bounds[machine["idle_w"]].savings_pct[float(budget)],
                "bound_saving_idle3_pct": bounds[third].savings_pct[float(budget)],
                "passes": passes,
            }
        )
    return rows


def easy_summary(run: dict) -> dict:
    machine, carbon = platform(run["platform"]), signal(run["environmental_trace"])
    jobs = load(run["name"])
    replay = jobs.loc[~jobs.is_context]
    running = jobs.loc[jobs.job_id.str.startswith("ctx_1run")]
    return {
        "workload": run["workload"],
        "zone": run["zone"],
        "window": run["window"],
        "trace": run["trace"],
        "easy_carbon_kg": carbon_g(jobs, machine, carbon) / 1000,
        "easy_carbon_idle3_kg": carbon_g(jobs, machine, carbon, idle_third(machine)) / 1000,
        "easy_awrt_s": awrt(jobs),
        "easy_mean_wait_s": float((replay.starting_time - replay.submission_time).mean()),
        "running_context_jobs": len(running),
        "running_context_late": int((running.starting_time > 0).sum()),
        "last_finish_days": float(jobs.finish_time.max() / 86400),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=False)
    table = runs()
    others = table.loc[table.config != "easy"]
    easy = easy_runs()
    if len(easy) != 108:
        raise ValueError(f"expected 108 EASY runs, got {len(easy)}")
    with ProcessPoolExecutor(WORKERS) as pool:
        summaries = pd.DataFrame(pool.map(easy_summary, easy.to_dict("records")))
        paired = pd.DataFrame(pool.map(pair, others.to_dict("records"), chunksize=4))
        offline = pd.DataFrame([row for rows in pool.map(shift, easy.to_dict("records")) for row in rows])
    described = others.drop(columns=["options", "variant_options", "variant_name", "workload_path", "platform"])
    pairs = described.merge(paired, on="name", validate="one_to_one")
    if not np.isfinite(pairs[["saving_pct", "saving_idle3_pct", "response_pct"]].to_numpy()).all():
        raise ValueError("nonfinite saving or response-time change")
    summaries.to_csv(RESULTS / "easy.csv", index=False)
    pairs.to_csv(RESULTS / "pairs.csv", index=False)
    offline.to_csv(RESULTS / "offline.csv", index=False)
    print(summaries.groupby("workload")[["easy_awrt_s", "easy_mean_wait_s", "running_context_late", "last_finish_days"]].agg(["min", "max"]).to_string())
    print(pairs.groupby(["config", "workload"])[["saving_pct", "response_pct"]].median().round(3).to_string())
    print(offline.groupby(["hours", "workload"])[["saving_pct", "response_pct", "bound_saving_pct"]].median().round(3).to_string())
    print(f"Saved to {RESULTS}")


if __name__ == "__main__":
    main()
