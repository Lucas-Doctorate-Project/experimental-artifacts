"""Small job tables for the tests, in the form cats.load gives them."""

import pandas as pd

HOUR = 3600.0


def make_jobs(rows: list[tuple]) -> pd.DataFrame:
    """A job table from (job_id, nodes, runtime_h, submission_h, start_h). IDs starting with ctx_ are context jobs."""
    jobs = pd.DataFrame(rows, columns=["job_id", "nodes", "runtime_h", "submission_h", "start_h"])
    return pd.DataFrame(
        {
            "job_id": jobs.job_id,
            "profile": jobs.job_id,
            "requested_number_of_resources": jobs.nodes,
            "requested_time": 2 * jobs.runtime_h * HOUR,
            "execution_time": jobs.runtime_h * HOUR,
            "submission_time": jobs.submission_h * HOUR,
            "starting_time": jobs.start_h * HOUR,
            "waiting_time": (jobs.start_h - jobs.submission_h) * HOUR,
            "finish_time": (jobs.start_h + jobs.runtime_h) * HOUR,
            "final_state": "COMPLETED_SUCCESSFULLY",
            "is_context": jobs.job_id.str.startswith("ctx_"),
        }
    )


def move_jobs(jobs: pd.DataFrame, starts_h: dict[str, float]) -> pd.DataFrame:
    """The same jobs with some of them started at other hours. Example: move_jobs(easy, {"A": 2.0})."""
    starts = jobs.job_id.map(starts_h).mul(HOUR).fillna(jobs.starting_time)
    return jobs.assign(
        starting_time=starts, waiting_time=starts - jobs.submission_time, finish_time=starts + jobs.execution_time
    )
