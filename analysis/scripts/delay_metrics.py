"""Delay metrics of a policy against EASY: how much later the work ran, and who waited.

Every metric compares two schedules of the same rigid jobs, EASY and a policy.
Each job weighs its area, nodes x execution time, the weight it also has in the
footprint. Only replay jobs count. Context jobs are the initial backlog, outside
the measured workload, as in helpers.performance.

The area-weighted response time change (ΔWRT) splits in two parts:

- hold: the delay the policy imposed on purpose, counted only beyond the start
  EASY would have given the job. Waiting that EASY would also have imposed is
  the baseline's, not the policy's. CATS and EASY-CR log each hold (admissions,
  window decisions). EASY-CC logs where it withheld nodes, not whom it held, so
  its holds are attributed from the capacity blocks and the job's EASY start, a
  counterfactual (select_capacity_holds). A policy without a log, such as
  EASY-CB, gets neither part.
- queue: the rest, an accounting residue of the queue's reorganization. It sums
  what the holds passed on to the other jobs, backfills that changed, capacity
  left in fragments and jobs that started earlier than under EASY, and nothing
  here tells them apart: reading it as the cost of the holds is a hypothesis.
  It is negative when the jobs, outside their holds, started earlier on balance.

Example, for one policy run and its EASY run:

    paired = pair_jobs_with_easy(easy_jobs, policy_jobs)
    held = select_held_jobs(read_cats_admissions(run_folder))
    split_delay_into_hold_and_queue(paired, compute_hold_h(paired, held))
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SECONDS_PER_HOUR = 3600.0
# Batsim exports times with microsecond rounding.
TIME_TOLERANCE_SECONDS = 2e-6


# --- Pairing the two schedules ------------------------------------------------


def pair_jobs_with_easy(easy: pd.DataFrame, policy: pd.DataFrame) -> pd.DataFrame:
    """One row per replay job, indexed by job ID, with its area and both schedules.

    Columns: area (node-seconds), easy_start and policy_start (seconds), and
    easy_response and policy_response (seconds from submission to finish).
    The tables come from helpers.load_jobs. Their replay jobs must be the same
    rigid jobs; cats.check_schedule checks the rest of a pair (capacity, states).
    """
    easy_replay = select_replay_jobs(easy)
    policy_replay = select_replay_jobs(policy)
    check_same_rigid_jobs(easy_replay, policy_replay)
    return pd.DataFrame(
        {
            "area": easy_replay.requested_number_of_resources * easy_replay.execution_time,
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
    """Refuse two job tables that do not hold the same jobs with the same nodes and durations."""
    if not easy.index.equals(policy.index):
        raise ValueError("EASY and the policy ran different replay jobs")
    if not easy.requested_number_of_resources.equals(policy.requested_number_of_resources):
        raise ValueError("a replay job has different node counts under EASY and the policy")
    if not np.allclose(
        easy.execution_time, policy.execution_time, rtol=0, atol=TIME_TOLERANCE_SECONDS
    ):
        raise ValueError("a replay job ran for different durations under EASY and the policy")


def compute_response_seconds(jobs: pd.DataFrame) -> pd.Series:
    """Time from submission to finish of each job, in seconds."""
    return jobs.finish_time - jobs.submission_time


# --- How much later the work ran ----------------------------------------------


def compute_extra_response_h(paired: pd.DataFrame) -> pd.Series:
    """Response time under the policy minus under EASY, per job, in hours."""
    return (paired.policy_response - paired.easy_response) / SECONDS_PER_HOUR


def compute_weighted_delay_h(paired: pd.DataFrame, per_job_h: pd.Series) -> float:
    """Area-weighted mean of a per-job delay in hours. Applied to the extra response it is ΔWRT."""
    return float(np.average(per_job_h, weights=paired.area))


def compute_area_share_above(paired: pd.DataFrame, threshold_h: float) -> float:
    """Share of the replay area whose extra response is strictly above threshold_h hours."""
    above = compute_extra_response_h(paired) > threshold_h
    return float(paired.area[above].sum() / paired.area.sum())


# --- Who was held on purpose --------------------------------------------------


def read_cats_admissions(folder: Path) -> pd.DataFrame:
    """When each job could have started and when CATS released it, from admissions.tsv.

    Returns columns decided and begin (seconds), indexed by job ID. CATS decides
    at submission, so the job could have started at its submission, and it
    enters the queue at its eligible time.
    """
    admitted = pd.read_csv(folder / "admissions.tsv", sep="\t", dtype={"job_id": str})
    return admitted.set_index("job_id").rename(
        columns={"submission_time": "decided", "eligible_time": "begin"}
    )[["decided", "begin"]]


def read_window_decisions(folder: Path) -> pd.DataFrame:
    """When each job could have started and the start the pricing chose, from decisions.txt.

    Returns columns decided and begin (seconds), indexed by job ID. The log of
    green window scheduling has "now <date>" lines and one JSON line per choice.
    A choice is taken at the date of the "now" line before it, the date the job
    could have started without the delay. A job chosen more than once keeps its
    last choice.
    """
    date, last_choice = 0.0, {}
    with (folder / "decisions.txt").open() as lines:
        for line in lines:
            if line.startswith("now "):
                date = float(line[4:])
                continue
            choice = json.loads(line)
            job_id = choice["job"].split("!", 1)[1]  # "w0!job_123" -> "job_123"
            last_choice[job_id] = (date, choice["begin"])
    return pd.DataFrame.from_dict(last_choice, orient="index", columns=["decided", "begin"])


ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")


def read_log_messages(folder: Path, marker: str) -> list[str]:
    """Every message of the run's batsched.log that holds marker, from the marker to the end of its line.

    batsched logs through loguru, which writes date, uptime, thread and source
    before each message, so a message is found by the text it starts with.
    Refuses a log without any, which a run with the decision log turned off or
    a quieter verbosity would give.
    """
    path = folder / "batsched.log"
    with path.open() as log:
        # loguru colors the log when TERM is set, and the reset code after a message breaks its JSON.
        lines = (ANSI_COLOR.sub("", line) for line in log)
        messages = [line[line.index(marker) :].rstrip("\n") for line in lines if marker in line]
    if not messages:
        raise ValueError(f"{path} has no {marker!r} messages")
    return messages


def read_cats_admissions_from_log(folder: Path) -> pd.DataFrame:
    """The table of read_cats_admissions, from the batsched.log of the ccgrid27 binary (batsched 3d61d14).

    That binary writes no admissions.tsv. CATS logs one message per arriving
    job instead, "cats_admission <job> <submission> <eligible>".
    """
    admitted = {}
    for message in read_log_messages(folder, "cats_admission "):
        _, job, submission, eligible = message.split()
        admitted[job.split("!", 1)[1]] = (float(submission), float(eligible))
    return pd.DataFrame.from_dict(admitted, orient="index", columns=["decided", "begin"])


def read_window_decisions_from_log(folder: Path) -> pd.DataFrame:
    """The table of read_window_decisions, from the batsched.log of the ccgrid27 binary (batsched 3d61d14).

    That binary writes no decisions.txt. With green_window_scheduling_debug, the
    pricing logs one JSON record per window search instead, with the search
    date, when the job fits and could start, and the chosen begin. A job
    searched more than once keeps its last choice, as in read_window_decisions.
    """
    last_choice = {}
    for message in read_log_messages(folder, '{"event":"green_window_selected"'):
        choice = json.loads(message)
        last_choice[choice["job"].split("!", 1)[1]] = (choice["date"], choice["begin"])
    return pd.DataFrame.from_dict(last_choice, orient="index", columns=["decided", "begin"])


def read_capacity_blocks_from_log(folder: Path) -> pd.DataFrame:
    """The dirty blocks of every plan EASY-CC issued, from batsched.log: columns issued, begin and end (seconds).

    capacity_withholding logs one JSON record per plan, issued at a midnight for
    that day and the next, with the blocks where it withheld nodes. A plan stays
    in force until the next one.
    """
    rows = []
    for message in read_log_messages(folder, '{"event":"capacity_blocks"'):
        plan = json.loads(message)
        rows += [(plan["issued"], begin, end) for begin, end in plan["blocks"]]
    return pd.DataFrame(rows, columns=["issued", "begin", "end"], dtype=float)


def select_capacity_holds(paired: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    """What the cap of EASY-CC held, in the form of read_window_decisions, from the blocks of its log.

    A job whose EASY start falls in a dirty block of the plan in force at that
    start was held by the cap from its EASY start (decided) until it started
    under EASY-CC or the block ended, whichever came first (begin). The rest of
    its delay is queue. Feed the result to select_held_jobs.
    """
    start = paired.easy_start.to_numpy()
    plans = np.sort(blocks.issued.unique())
    plan_index = np.searchsorted(plans, start, side="right") - 1
    in_force = np.where(plan_index >= 0, plans[np.maximum(plan_index, 0)], np.nan)
    block_end = np.full(len(start), np.nan)
    for issued, begin, end in blocks.itertuples(index=False):
        block_end[(in_force == issued) & (start >= begin) & (start < end)] = end
    held = ~np.isnan(block_end)
    return pd.DataFrame(
        {
            "decided": start[held],
            "begin": np.minimum(paired.policy_start.to_numpy()[held], block_end[held]),
        },
        index=paired.index[held],
    )


def select_held_jobs(decisions: pd.DataFrame) -> pd.DataFrame:
    """The decided jobs whose chosen start is later than the date they could have started."""
    return decisions.loc[decisions.begin > decisions.decided + TIME_TOLERANCE_SECONDS]


def compute_hold_h(paired: pd.DataFrame, held: pd.DataFrame) -> pd.Series:
    """Delay each replay job received on purpose beyond its EASY start, in hours.

    A held job waited on purpose from the date it could have started (decided)
    to the date the policy let it go (begin). Only the part of that wait after
    the job's EASY start counts, because EASY is the baseline and would have
    kept the job waiting until then anyway. Jobs not held get 0.

    For CATS, decided is the submission, so this is max(0, begin - EASY start).
    For the pricing, decided can come after the EASY start when the queue had
    already delayed the job, and that earlier part is queue, not hold.
    """
    held = held.reindex(paired.index)  # NaN for the jobs not held
    counted_from = np.maximum(held.decided, paired.easy_start)
    hold_seconds = (held.begin - counted_from).clip(lower=0).fillna(0.0)
    return hold_seconds / SECONDS_PER_HOUR


def split_delay_into_hold_and_queue(paired: pd.DataFrame, hold_h: pd.Series) -> dict[str, float]:
    """ΔWRT, its held part and the rest (queue), all area-weighted, in hours.

    hold_h comes from compute_hold_h. The parts add up: hold_h + queue_h = delay_h.
    """
    delay_h = compute_weighted_delay_h(paired, compute_extra_response_h(paired))
    weighted_hold_h = compute_weighted_delay_h(paired, hold_h)
    return {"delay_h": delay_h, "hold_h": weighted_hold_h, "queue_h": delay_h - weighted_hold_h}

