"""Jobs that job shifting and CATS delayed on purpose, at the 6 h limit with known future intensity."""

import pandas as pd

import helpers
from delay_metrics import read_cats_admissions, read_window_decisions, select_held_jobs
from opportunity import BASELINE_GROUP, HORIZON

POLICIES = ("Job shifting", "CATS")
# job shifting at 6 h, rerun with decision logs; its job exports equal the original 6 h runs
JOB_SHIFTING_GROUP = "green-window-scheduling-debug-6h"
CATS_GROUP = "forecast-cross-20261104/full"
LIMIT_SECONDS = 21600


def unrelated_traces(config: pd.DataFrame) -> dict[str, str]:
    """For each window, the next window of the same zone, cyclically. Its moves were not chosen for it."""
    traces = config[["zone", "trace", "environmental_trace"]].drop_duplicates().sort_values("trace")
    unrelated = {}
    for _, zone in traces.groupby("zone"):
        paths = zone.environmental_trace.tolist()
        for i, trace in enumerate(zone.trace):
            unrelated[trace] = paths[(i + 1) % len(paths)]
    return unrelated


def policy_tasks() -> list[dict]:
    """One task per policy and carbon case of the original campaign, with its EASY run and control window."""
    baseline = helpers.experiments(BASELINE_GROUP)
    easy = baseline.loc[baseline.variant == "easy_bf"]
    unrelated = unrelated_traces(easy)
    tasks = []
    for run in easy.to_dict("records"):
        case = f"{run['workload']}_{run['trace']}"
        common = {
            "workload": run["workload"],
            "trace": run["trace"],
            "platform": run["platform"],
            "environmental_trace": run["environmental_trace"],
            "unrelated_trace": unrelated[run["trace"]],
            "easy_name": run["name"],
        }
        tasks.append(
            common
            | {
                "policy": "Job shifting",
                "group": JOB_SHIFTING_GROUP,
                "name": f"green_window_scheduling_carbon_h{LIMIT_SECONDS}_{case}",
            }
        )
        tasks.append(common | {"policy": "CATS", "group": CATS_GROUP, "name": f"cats_known_future_{case}"})
    if len(tasks) != 2 * 144:
        raise ValueError(f"expected 144 original cases per policy, got {len(tasks) // 2}")
    return tasks


def decisions(task: dict) -> pd.DataFrame:
    """Each decided job's decision date and chosen start, indexed by job ID. Example: decisions(task).

    Job shifting: the last window choice in decisions.txt. CATS: admissions.tsv.
    delay_metrics documents both readers.
    """
    folder = helpers.ROOT / "analysis/outputs" / task["group"] / task["name"]
    if task["policy"] == "CATS":
        return read_cats_admissions(folder)
    return read_window_decisions(folder)


def delayed_on_purpose(task: dict) -> pd.DataFrame:
    """Decided jobs whose chosen start is later than the decision date. Example: delayed_on_purpose(task)."""
    return select_held_jobs(decisions(task))


def load_pair(task: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Platform, EASY jobs, and policy jobs of one task, both sorted by job ID."""
    machine = helpers.platform(task["platform"])
    easy = helpers.load_jobs(BASELINE_GROUP, task["easy_name"], machine["nodes"])
    policy = helpers.load_jobs(task["group"], task["name"], machine["nodes"])
    if not easy.job_id.equals(policy.job_id):
        raise ValueError(f"run {task['name']!r} and its EASY baseline contain different jobs")
    return machine, easy, policy


def easy_emissions(easy: pd.DataFrame, machine: dict, signal: dict) -> float:
    """Total emissions of the EASY run over the accounting horizon, idle nodes included."""
    return helpers.physical_totals(easy, machine, {"scored": signal}, HORIZON)["scored_l"]
