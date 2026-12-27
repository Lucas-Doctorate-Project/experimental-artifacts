"""Delay of a policy against EASY: how much later the work finished, and how much of the work.

Every metric compares two schedules of the same rigid jobs, EASY's and a
policy's. Each job weighs its node-hours, the weight it also has in the
footprint. Only replay jobs count. Context jobs are the initial backlog,
outside the measured workload, as in helpers.performance.

Example, for one policy run and its EASY run:

    paired = pair_jobs_with_easy(easy_jobs, policy_jobs)
    compute_awrt_change_h(paired)
    compute_share_delayed_above(paired, 6)
"""

import numpy as np
import pandas as pd

SECONDS_PER_HOUR = 3600.0
# Batsim exports times with microsecond rounding.
TIME_TOLERANCE_SECONDS = 2e-6


# --- Pairing the two schedules ------------------------------------------------


def pair_jobs_with_easy(easy: pd.DataFrame, policy: pd.DataFrame) -> pd.DataFrame:
    """One row per replay job, indexed by job ID, with its node-hours and both schedules.

    Columns: node_hours, easy_start and policy_start (seconds), and easy_response
    and policy_response (seconds from submission to finish). The tables come from
    cats.load. Refuses schedules that do not hold the same rigid jobs.
    """
    easy_replay, policy_replay = select_replay_jobs(easy), select_replay_jobs(policy)
    check_same_rigid_jobs(easy_replay, policy_replay)
    return pd.DataFrame(
        {
            "node_hours": compute_node_hours(easy_replay),
            "easy_start": easy_replay.starting_time,
            "policy_start": policy_replay.starting_time,
            "easy_response": compute_response_seconds(easy_replay),
            "policy_response": compute_response_seconds(policy_replay),
        }
    )


def select_replay_jobs(jobs: pd.DataFrame) -> pd.DataFrame:
    """The jobs of the measured workload, without the context backlog, indexed by job ID."""
    return jobs.loc[~jobs.is_context].set_index("job_id").sort_index()


def check_same_rigid_jobs(easy: pd.DataFrame, policy: pd.DataFrame) -> None:
    """Refuse two job tables that do not hold the same jobs with the same nodes and run times."""
    if not easy.index.equals(policy.index):
        raise ValueError("EASY and the policy ran different replay jobs")
    if not easy.requested_number_of_resources.equals(policy.requested_number_of_resources):
        raise ValueError("a replay job has different node counts under EASY and the policy")
    if not np.allclose(easy.execution_time, policy.execution_time, rtol=0, atol=TIME_TOLERANCE_SECONDS):
        raise ValueError("a replay job has different run times under EASY and the policy")


def compute_node_hours(jobs: pd.DataFrame) -> pd.Series:
    """Nodes x run time of each job."""
    return jobs.requested_number_of_resources * jobs.execution_time / SECONDS_PER_HOUR


def compute_response_seconds(jobs: pd.DataFrame) -> pd.Series:
    """Time from submission to finish of each job."""
    return jobs.finish_time - jobs.submission_time


# --- How much later the work finished -----------------------------------------


def compute_added_response_h(paired: pd.DataFrame) -> pd.Series:
    """Response time under the policy minus under EASY, per job, in hours."""
    return (paired.policy_response - paired.easy_response) / SECONDS_PER_HOUR


def compute_awrt_change_h(paired: pd.DataFrame) -> float:
    """Change in the area-weighted response time (AWRT) against EASY, in hours."""
    return average_over_node_hours(paired, compute_added_response_h(paired))


def average_over_node_hours(paired: pd.DataFrame, per_job_h: pd.Series) -> float:
    """Mean of a per-job delay in hours, each job weighing its node-hours."""
    return float(np.average(per_job_h, weights=paired.node_hours))


def compute_share_delayed_above(paired: pd.DataFrame, threshold_h: float) -> float:
    """Share of the node-hours, from 0 to 1, in jobs that finished more than threshold_h hours later than under EASY."""
    delayed = compute_added_response_h(paired) > threshold_h
    return float(paired.node_hours[delayed].sum() / paired.node_hours.sum())
