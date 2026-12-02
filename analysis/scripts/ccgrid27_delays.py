"""Jobs that EASY-CR and CATS delayed on purpose, at the 6 h limit, in the CCGrid 2027 campaign.

python analysis/scripts/ccgrid27_delays.py

Writes to analysis/outputs/ccgrid27-analysis/:
- held.csv: each run's saving split into jobs delayed on purpose and all other jobs,
  on the run's own intensity data and on an unrelated window of the same country;
- delay_cost.csv: each run's AWRT change split into the chosen delays, the rest of the
  delayed jobs' change, and the other replay jobs' change;
- runtime.csv: expected, real and best possible saving of each delayed replay job.

Known future and previous day are both covered. Every part adds up to its total.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import helpers
from ccgrid27_data import (
    HORIZON,
    LIMIT_SECONDS,
    RESULTS,
    carbon_g,
    delayed_on_purpose,
    easy_name,
    emission_change,
    load,
    platform,
    runs,
    signal,
    unrelated_traces,
)

CONFIGS = ("easy-cr_kf_h06", "easy-cr_pd_h06", "cats_kf_h06", "cats_pd_h06")
GRID_SECONDS = 900
WORKERS = 8


def tasks() -> list[dict]:
    table = runs()
    selected = table.loc[table.config.isin(CONFIGS)].to_dict("records")
    unrelated = unrelated_traces()
    for run in selected:
        run["unrelated_trace"] = unrelated[run["trace"]]
    if len(selected) != 4 * 108:
        raise ValueError(f"expected 432 runs, got {len(selected)}")
    return selected


def labels(run: dict) -> dict:
    return {key: run[key] for key in ("name", "config", "policy", "forecast", "workload", "zone", "window", "trace")}


def held(run: dict) -> list[dict]:
    """Saving of delayed and other jobs, scored on real and unrelated intensity data."""
    machine = platform(run["platform"])
    easy, policy = load(easy_name(run)), load(run["name"])
    delayed = easy.job_id.isin(delayed_on_purpose(run).index).to_numpy()
    node_hours = (easy.requested_number_of_resources * easy.execution_time).to_numpy()
    rows = []
    for scoring, path in (("real", run["environmental_trace"]), ("unrelated", run["unrelated_trace"])):
        carbon = signal(path)
        change = emission_change(easy, policy, machine, carbon)
        total = carbon_g(easy, machine, carbon)
        rows.append(
            labels(run)
            | {
                "scoring": scoring,
                "delayed_jobs": int(delayed.sum()),
                "delayed_job_pct": 100 * delayed.mean(),
                "delayed_node_hour_pct": 100 * node_hours[delayed].sum() / node_hours.sum(),
                "delayed_pct": 100 * -change[delayed].sum() / total,
                "others_pct": 100 * -change[~delayed].sum() / total,
                "net_pct": 100 * -change.sum() / total,
            }
        )
    if abs(rows[0]["delayed_pct"] + rows[0]["others_pct"] - rows[0]["net_pct"]) > 1e-9:
        raise ValueError(f"{run['name']}: delayed and other jobs do not add up to the saving")
    return rows


def delay_cost(run: dict) -> dict:
    """AWRT change in % of the EASY AWRT, split into area-weighted parts that add up to it."""
    easy, policy = load(easy_name(run)), load(run["name"])
    replay = ~easy.is_context.to_numpy()
    area = (easy.execution_time * easy.requested_number_of_resources).to_numpy()[replay]
    ids = pd.Index(easy.job_id.to_numpy()[replay])
    change = (policy.finish_time - easy.finish_time).to_numpy()[replay]
    delayed = delayed_on_purpose(run)
    is_delayed = ids.isin(delayed.index)
    own = np.zeros(len(ids))
    own[is_delayed] = (delayed.begin - delayed.decided).reindex(ids[is_delayed]).to_numpy()
    easy_awrt = np.average((easy.finish_time - easy.submission_time).to_numpy()[replay], weights=area)
    scale = 100 / (area.sum() * easy_awrt)
    parts = {
        "chosen_delay_pct": (area * own).sum() * scale,
        "delayed_rest_pct": (area * (change - own))[is_delayed].sum() * scale,
        "others_pct": (area * change)[~is_delayed].sum() * scale,
    }
    total = (area * change).sum() * scale
    if abs(sum(parts.values()) - total) > 1e-9:
        raise ValueError(f"{run['name']}: parts do not add up to the AWRT change")
    return labels(run) | {"awrt_change_pct": total, **parts}


def avoided(carbon: dict, decided: np.ndarray, begin: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Intensity integral avoided over `length` by starting at `begin` instead of `decided`."""
    return helpers.integral(carbon, decided, decided + length) - helpers.integral(carbon, begin, begin + length)


def best_avoided(policy: str, carbon: dict, decided: np.ndarray, begin: np.ndarray, runtime: np.ndarray) -> np.ndarray:
    """Most intensity integral avoidable for the actual run time within the 6 h limit, ignoring capacity.

    The candidates are each policy's own: EASY-CR's are the decision date and every
    15-minute boundary of the trace up to the limit, CATS's the submission time plus
    whole multiples of 15 minutes up to the limit. The chosen start is also a candidate,
    so the best is never below the real value.
    """
    steps = np.arange(1, LIMIT_SECONDS // GRID_SECONDS + 1)
    if policy == "CATS":
        grid = decided[:, None] + GRID_SECONDS * steps
    else:
        first = np.floor(decided / GRID_SECONDS) * GRID_SECONDS
        grid = first[:, None] + GRID_SECONDS * np.r_[steps, steps[-1] + 1]
        grid = np.where(grid <= decided[:, None] + LIMIT_SECONDS, grid, decided[:, None])
    candidates = np.column_stack([decided, begin, grid])
    return avoided(carbon, decided[:, None], candidates, runtime[:, None]).max(axis=1)


def runtime_diagnostic(run: dict) -> pd.DataFrame:
    """Expected, real and best possible saving of each delayed replay job, in % of the pair's EASY emissions.

    Each job is compared with itself started at its decision date. Real uses the
    actual run time at the chosen start. Expected applies the reduction in mean
    intensity the policy saw over the requested time to the job's emissions over its
    actual run time. Idle power during the wait is left out.
    """
    machine, carbon = platform(run["platform"]), signal(run["environmental_trace"])
    easy, policy = load(easy_name(run)), load(run["name"])
    scale = 100 * (machine["busy_w"] - machine["idle_w"]) / helpers.J_PER_KWH / carbon_g(easy, machine, carbon)
    chosen = delayed_on_purpose(run)
    jobs = policy.set_index("job_id").loc[chosen.index]
    decided, begin = chosen.decided.to_numpy(), chosen.begin.to_numpy()
    requested, runtime = jobs.requested_time.to_numpy(), jobs.execution_time.to_numpy()
    nodes = jobs.requested_number_of_resources.to_numpy()
    expected_reduction = avoided(carbon, decided, begin, requested) / helpers.integral(
        carbon, decided, decided + requested
    )
    unshifted = helpers.integral(carbon, decided, decided + runtime)
    return pd.DataFrame(
        labels(run)
        | {
            "job_id": chosen.index,
            "node_hours": nodes * runtime / 3600,
            "used_share": runtime / requested,
            "expected": scale * nodes * expected_reduction * unshifted,
            "real": scale * nodes * avoided(carbon, decided, begin, runtime),
            "best": scale * nodes * best_avoided(run["policy"], carbon, decided, begin, runtime),
        }
    )


def main() -> None:
    if not RESULTS.exists():
        raise FileNotFoundError(f"run ccgrid27_metrics.py first, which creates {RESULTS}")
    selected = tasks()
    with ProcessPoolExecutor(WORKERS) as pool:
        splits = pd.DataFrame([row for rows in pool.map(held, selected) for row in rows])
        costs = pd.DataFrame(pool.map(delay_cost, selected))
        diagnostic = pd.concat(pool.map(runtime_diagnostic, selected), ignore_index=True)
    for name, table in (("held", splits), ("delay_cost", costs), ("runtime", diagnostic)):
        path = RESULTS / f"{name}.csv"
        if path.exists():
            raise FileExistsError(path)
        table.to_csv(path, index=False)
    columns = ["delayed_pct", "others_pct", "net_pct", "delayed_jobs", "delayed_node_hour_pct"]
    print(splits.groupby(["config", "scoring", "workload"])[columns].median().round(3).to_string())
    print(costs.groupby(["config", "workload"])[["awrt_change_pct", "chosen_delay_pct", "delayed_rest_pct", "others_pct"]].median().round(2).to_string())
    print(diagnostic.groupby(["config", "workload", "trace"])[["expected", "real", "best"]].sum().groupby(["config", "workload"]).mean().round(3).to_string())
    print(f"Saved to {RESULTS}")


if __name__ == "__main__":
    main()
