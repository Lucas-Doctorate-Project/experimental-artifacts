"""Runs of the CCGrid 2027 campaign (experiments/ccgrid27.toml) and how to load them."""

import json
import tomllib
from functools import cache

import numpy as np
import pandas as pd

import cats
import helpers

GROUP = "ccgrid27"
OUTPUTS = helpers.ROOT / "analysis/outputs" / GROUP
# where the analysis scripts write their tables
RESULTS = helpers.ROOT / "analysis/outputs" / f"{GROUP}-analysis"
HORIZON = 37 * 86400
LIMIT_SECONDS = 21600
WORKLOADS = {"mustang-slack": "mustang-slack", "mustang-stress": "mustang-stress", "trinity": "trinity"}
KEYS = ["workload", "zone", "window"]


@cache
def runs() -> pd.DataFrame:
    """One row per run: runs.csv joined with the TOML's input paths and the option files."""
    described = pd.read_csv(
        helpers.ROOT / "experiments/options" / GROUP / "runs.csv", dtype={"window": str}, keep_default_na=False
    )
    campaign = tomllib.loads((helpers.ROOT / "experiments" / f"{GROUP}.toml").read_text())["experiment"]
    paths = pd.DataFrame(campaign).rename(columns={"workload": "workload_path"})
    table = described.merge(paths, on="name", validate="one_to_one")
    if len(table) != len(described) or len(table) != 36 * 3 * 12:
        raise ValueError(f"expected 1,296 described runs, got {len(table)}")
    table["trace"] = table.zone + "_" + table.window
    table["options"] = [
        json.loads((helpers.ROOT / "experiments" / path).read_text()) if path else {}
        for path in table.variant_options
    ]
    return table


def easy_runs() -> pd.DataFrame:
    table = runs()
    return table.loc[table.config == "easy"].reset_index(drop=True)


@cache
def platform(path: str) -> dict:
    return helpers.platform(path)


@cache
def signal(path: str) -> dict:
    return helpers.load_signals(path)["carbon"]


@cache
def load(name: str) -> pd.DataFrame:
    """Jobs of one run sorted by ID, with is_context. Checks every job finished."""
    jobs = cats.load(OUTPUTS / name / "out_jobs.csv")
    terminal = {"COMPLETED_SUCCESSFULLY", "COMPLETED_WALLTIME_REACHED"}
    if not set(jobs.final_state) <= terminal:
        raise ValueError(f"{name}: jobs rejected or unfinished")
    if jobs.finish_time.max() > HORIZON:
        raise ValueError(f"{name}: a job finishes after the {HORIZON / 86400:g}-day horizon")
    return jobs


def easy_name(run: pd.Series | dict) -> str:
    return f"easy_{run['workload']}_{run['trace']}"


def carbon_g(jobs: pd.DataFrame, machine: dict, carbon: dict, idle_w: float | None = None) -> float:
    """Operational carbon over the horizon, idle nodes and context jobs included, optionally at another idle power."""
    if idle_w is not None:
        machine = machine | {"idle_w": idle_w}
    return helpers.physical_totals(jobs, machine, {"carbon": carbon}, HORIZON)["carbon_g"]


def awrt(jobs: pd.DataFrame) -> float:
    return helpers.performance(jobs)["weighted_response_seconds"]


def idle_third(machine: dict) -> float:
    """Idle power at a third of busy power, rounded as in the campaign: 107 W on Mustang, 90 W on Trinity."""
    return float(round(machine["busy_w"] / 3))


def unrelated_traces() -> dict[str, str]:
    """For each window, the next window of the same zone, cyclically. Its moves were not chosen for it."""
    windows = easy_runs()[["zone", "trace", "environmental_trace"]].drop_duplicates().sort_values("trace")
    unrelated = {}
    for _, zone in windows.groupby("zone"):
        paths = zone.environmental_trace.tolist()
        for i, trace in enumerate(zone.trace):
            unrelated[trace] = paths[(i + 1) % len(paths)]
    return unrelated


def decisions(run: pd.Series | dict) -> pd.DataFrame:
    """Decision date and chosen start of each decided job, indexed by job ID.

    EASY-CR: the last window choice in decisions.txt, whose date is the last
    `now` line before it, the date the job could have started without the delay.
    CATS: admissions.tsv, decided at submission and released at eligible_time.
    """
    folder = OUTPUTS / run["name"]
    if run["policy"] == "CATS":
        admitted = pd.read_csv(folder / "admissions.tsv", sep="\t", dtype={"job_id": str})
        return admitted.set_index("job_id").rename(columns={"submission_time": "decided", "eligible_time": "begin"})[
            ["decided", "begin"]
        ]
    date, last = 0.0, {}
    with (folder / "decisions.txt").open() as lines:
        for line in lines:
            if line.startswith("now "):
                date = float(line[4:])
                continue
            choice = json.loads(line)
            last[choice["job"].split("!", 1)[1]] = (date, choice["begin"])
    return pd.DataFrame.from_dict(last, orient="index", columns=["decided", "begin"])


def delayed_on_purpose(run: pd.Series | dict) -> pd.DataFrame:
    """Decided replay jobs whose chosen start is later than the decision date."""
    decided = decisions(run)
    if decided.index.str.startswith("ctx_").any() and run["policy"] == "EASY-CR":
        raise ValueError(f"{run['name']}: EASY-CR scored a context job")
    delayed = decided.loc[decided.begin > decided.decided + 1e-6]
    if delayed.index.str.startswith("ctx_").any():
        raise ValueError(f"{run['name']}: a context job was delayed on purpose")
    return delayed


def emission_change(easy: pd.DataFrame, policy: pd.DataFrame, machine: dict, carbon: dict) -> np.ndarray:
    """Each job's emission change from EASY to the policy, in g. The changes sum to the pair's change."""
    increment = (machine["busy_w"] - machine["idle_w"]) / helpers.J_PER_KWH
    return (
        increment
        * easy.requested_number_of_resources.to_numpy()
        * (
            helpers.integral(carbon, policy.starting_time.to_numpy(), policy.finish_time.to_numpy())
            - helpers.integral(carbon, easy.starting_time.to_numpy(), easy.finish_time.to_numpy())
        )
    )
