"""When each policy decided to delay a job, and until when, from what its run logged.

Every reader returns one row per decided job, indexed by job ID:

- decided: when the job could have started without the chosen delay, in seconds;
- begin: when the policy let it go.

What each policy leaves behind differs:

- CATS decides at submission and logs the admission of every job.
- EASY-CR logs every window it chooses. A job chosen more than once keeps the last.
- EASY-CC logs the hours in which it withheld nodes, not the jobs that waited for
  them. Its decisions are inferred from those hours and from the EASY schedule.
- EASY-CB logs nothing, so its chosen delays are unknown.

The archive of the ccgrid27 campaign keeps the decisions in files of their own,
admissions.tsv and decisions.txt, and no batsched.log. The readers use those
files when a run has them, and its batsched.log otherwise.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["decided", "begin"]
ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")


def read_decisions(policy: str, folder: Path, paired: pd.DataFrame) -> pd.DataFrame | None:
    """The decisions of a run of policy, None if it logs nothing. paired comes from pair_jobs_with_easy."""
    if policy == "CATS":
        return read_admissions(folder)
    if policy == "EASY-CR":
        return read_window_choices(folder)
    if policy == "EASY-CC":
        return infer_capacity_decisions(paired, read_withheld_blocks(folder))
    if policy == "EASY-CB":
        return None
    raise ValueError(f"no reader for the decisions of {policy}")


# --- CATS ---------------------------------------------------------------------


def read_admissions(folder: Path) -> pd.DataFrame:
    """When CATS admitted each job. It could have started at its submission."""
    if (folder / "admissions.tsv").exists():
        return read_admissions_file(folder / "admissions.tsv")
    return read_admissions_log(folder / "batsched.log")


def read_admissions_file(path: Path) -> pd.DataFrame:
    admitted = pd.read_csv(path, sep="\t", dtype={"job_id": str}).set_index("job_id")
    return admitted.rename(columns={"submission_time": "decided", "eligible_time": "begin"})[COLUMNS]


def read_admissions_log(path: Path) -> pd.DataFrame:
    """From the messages "cats_admission <job> <submission> <eligible>"."""
    admitted = {}
    for message in read_messages(path, "cats_admission "):
        _, job, submission, eligible = message.split()
        admitted[strip_workload(job)] = (float(submission), float(eligible))
    return build_decisions(admitted)


# --- EASY-CR ------------------------------------------------------------------


def read_window_choices(folder: Path) -> pd.DataFrame:
    """The last window EASY-CR chose for each job. The job could have started at the date of the choice."""
    if (folder / "decisions.txt").exists():
        return read_window_choices_file(folder / "decisions.txt")
    return read_window_choices_log(folder / "batsched.log")


def read_window_choices_file(path: Path) -> pd.DataFrame:
    """From lines "now <date>", each followed by one JSON line per window chosen at that date."""
    date, last_choice = 0.0, {}
    with path.open() as lines:
        for line in lines:
            if line.startswith("now "):
                date = float(line.removeprefix("now "))
                continue
            choice = json.loads(line)
            last_choice[strip_workload(choice["job"])] = (date, choice["begin"])
    return build_decisions(last_choice)


def read_window_choices_log(path: Path) -> pd.DataFrame:
    """From the green_window_selected records, which green_window_scheduling_debug turns on."""
    last_choice = {}
    for message in read_messages(path, '{"event":"green_window_selected"'):
        choice = json.loads(message)
        last_choice[strip_workload(choice["job"])] = (choice["date"], choice["begin"])
    return build_decisions(last_choice)


# --- EASY-CC ------------------------------------------------------------------


def read_withheld_blocks(folder: Path) -> pd.DataFrame:
    """The hours in which EASY-CC withheld nodes, one row per block of each plan.

    Columns: issued (when the plan was made), begin and end, in seconds. A plan is
    in force until the next one, so a plan that withholds nothing also gets a row,
    with NaN for begin and end.
    """
    rows = []
    for message in read_messages(folder / "batsched.log", '{"event":"capacity_'):
        plan = json.loads(message)
        blocks = select_withholding_blocks(plan) or [(np.nan, np.nan)]
        rows += [(plan["issued"], begin, end) for begin, end in blocks]
    return pd.DataFrame(rows, columns=["issued", "begin", "end"], dtype=float)


def select_withholding_blocks(plan: dict) -> list[list[float]]:
    """The blocks of a plan that withhold some node. Only the adaptive version logs the nodes of each block, as targets."""
    targets = plan.get("targets", [plan["withheld_nodes"]] * len(plan["blocks"]))
    return [block for block, nodes in zip(plan["blocks"], targets, strict=True) if nodes > 0]


def infer_capacity_decisions(paired: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    """Which jobs waited for the nodes EASY-CC withheld, one row per job that EASY starts inside a block.

    Without the policy the job would have started at its EASY start. It was let
    go when it started or when the block ended, whichever came first.
    """
    block_end = find_block_end(paired.easy_start.to_numpy(), blocks)
    inside = ~np.isnan(block_end)
    begin = np.minimum(paired.policy_start.to_numpy(), block_end)
    return pd.DataFrame({"decided": paired.easy_start[inside], "begin": begin[inside]})


def find_block_end(starts: np.ndarray, blocks: pd.DataFrame) -> np.ndarray:
    """End of the block in force at each start, NaN outside every block."""
    issued = find_plan_in_force(starts, blocks.issued)
    block_end = np.full(len(starts), np.nan)
    for block in blocks.itertuples():
        block_end[(issued == block.issued) & (starts >= block.begin) & (starts < block.end)] = block.end
    return block_end


def find_plan_in_force(starts: np.ndarray, issued: pd.Series) -> np.ndarray:
    """When the last plan before each start was issued, NaN before the first plan."""
    plans = np.r_[np.nan, np.unique(issued)]
    return plans[np.searchsorted(plans[1:], starts, side="right")]


# --- The log of batsched ------------------------------------------------------


def read_messages(path: Path, marker: str) -> list[str]:
    """The messages of a batsched.log that contain marker, each from the marker to the end of its line.

    loguru writes the date, the thread and the source before each message, and
    colors the line when TERM is set. Refuses a log without any such message,
    which is what a run with its decision log turned off gives.
    """
    with path.open() as log:
        messages = [line[line.index(marker) :] for line in strip_colors(log) if marker in line]
    if not messages:
        raise ValueError(f"{path} has no {marker!r} messages")
    return messages


def strip_colors(lines: Iterator[str]) -> Iterator[str]:
    return (ANSI_COLOR.sub("", line).rstrip("\n") for line in lines)


def strip_workload(job: str) -> str:
    """The ID of a job without its workload. Example: strip_workload("w0!job_123") gives "job_123"."""
    return job.split("!", 1)[1]


def build_decisions(by_job: dict[str, tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame.from_dict(by_job, orient="index", columns=COLUMNS)
