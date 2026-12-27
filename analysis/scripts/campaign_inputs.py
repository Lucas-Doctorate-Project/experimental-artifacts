"""The inputs the available saving needs: the intensity windows, the workloads and the EASY runs of a campaign.

Windows and workloads come from tracked files. Only the EASY runs need simulation output.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import helpers

INSTANT_SECONDS = 900  # the step of the intensity traces
INSTANTS_PER_HOUR = 3600 // INSTANT_SECONDS
# Jobs arrive in the first 28 days. The rest of a trace only holds jobs that finish late.
ARRIVAL_INSTANTS = 28 * 24 * INSTANTS_PER_HOUR
# The workloads whose available saving is measured, as runs.csv names them.
WORKLOAD_NAMES = ("mustang-slack", "mustang-stress")
FACILITIES = ("grid", *helpers.FACILITY_SCENARIOS)


# --- Intensity windows --------------------------------------------------------


def load_windows() -> pd.DataFrame:
    """The rows of intensities/windows.csv, by zone and start date, with the trace path as a campaign TOML gives it."""
    windows = pd.read_csv(helpers.ROOT / "intensities/windows.csv").sort_values(["zone", "start_date"])
    return windows.assign(environmental_trace="../intensities/" + windows.file).reset_index(drop=True)


def label_window(window: pd.Series) -> dict:
    """What identifies a row of load_windows, with the names that the campaigns' runs.csv use."""
    return {"zone": window.zone, "window": window.start_date, "season": window.season}


def load_intensities(trace_path: str, facility: str) -> dict[str, np.ndarray]:
    """Carbon (g/kWh) and water (L/kWh) intensity at each instant of a trace, in one of FACILITIES."""
    signals = helpers.load_signals(trace_path, None if facility == "grid" else facility)
    times = signals["carbon"]["times"]
    if not np.array_equal(times, np.arange(len(times)) * INSTANT_SECONDS):
        raise ValueError(f"{trace_path} does not have one value every {INSTANT_SECONDS} s from 0")
    return {name: signal["values"] for name, signal in signals.items()}


# --- Workloads ----------------------------------------------------------------


def load_campaign_workloads(campaign_path: Path) -> dict[str, pd.DataFrame]:
    """The replay jobs of each of WORKLOAD_NAMES, from the JSON and the platform its campaign uses."""
    runs = helpers.read_campaign_runs(campaign_path)
    inputs = runs.loc[runs.workload.isin(WORKLOAD_NAMES), ["workload", "workload_path", "platform"]].drop_duplicates()
    if sorted(inputs.workload) != sorted(WORKLOAD_NAMES):
        raise ValueError(f"{campaign_path} must run each of {WORKLOAD_NAMES} from one JSON on one platform")
    return {run.workload: load_replay_jobs(run.workload_path, run.platform) for run in inputs.itertuples()}


def load_replay_jobs(workload_path: str, platform_path: str) -> pd.DataFrame:
    """The jobs of a workload JSON without its context jobs, one row per job.

    Columns: job_id, nodes, submission_s and runtime_s. Paths are relative to
    experiments/, as in a campaign TOML.
    """
    workload = json.loads((helpers.ROOT / "experiments" / workload_path).read_text())
    speed_flops = helpers.platform(platform_path)["speed_flops"]
    rows = [
        (job["id"], job["res"], float(job["subtime"]), read_flops(workload["profiles"][job["profile"]]) / speed_flops)
        for job in workload["jobs"]
        if not job["id"].startswith("ctx_")
    ]
    return pd.DataFrame(rows, columns=["job_id", "nodes", "submission_s", "runtime_s"])


def read_flops(profile: dict) -> float:
    """The work each node does in a job, in flops. Refuses a job that also communicates."""
    if profile["type"] != "parallel_homogeneous" or float(profile.get("com", 0)) != 0:
        raise ValueError(f"cannot get the runtime of a job with the profile {profile}")
    return float(profile["cpu"])


# --- EASY runs ----------------------------------------------------------------


def locate_easy_runs(campaign_path: Path, outputs: Path, workloads: Sequence[str] = WORKLOAD_NAMES) -> pd.DataFrame:
    """The EASY runs of some workloads in a campaign: their rows of helpers.read_campaign_runs, and their folders.

    Refuses a campaign without exactly one EASY run of each workload in each window.
    """
    runs = helpers.read_campaign_runs(campaign_path)
    easy = runs.loc[(runs.policy == "EASY") & runs.workload.isin(workloads)]
    runs_per_window = easy.groupby(["zone", "window"]).workload.agg(["size", "nunique"])
    if easy.empty or not (runs_per_window == len(workloads)).all(axis=None):
        raise ValueError(f"{campaign_path} needs one EASY run of each of {tuple(workloads)} per window")
    return easy.assign(folder=[outputs / name for name in easy.name])
