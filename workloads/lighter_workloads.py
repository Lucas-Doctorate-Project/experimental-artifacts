"""Build the 13 Mustang workloads that keep the machine less busy than the two of ccgrid27/.

There are two families, both on the 1,600 nodes of the machine:

- thinned: a ccgrid27 workload with some of its users removed. The seed shuffles the
  users, and the workload keeps the first ones with all their jobs, times and requests.
  With the same seed, a smaller workload is part of a larger one;
- other periods: three other periods of four weeks of the trace, with every user.

The number of users was chosen for the occupancy that EASY reaches, close to 25, 60 or
80%, before any footprint was measured. The context jobs, which rebuild the machine's
state at the start, always stay. workloads/README.md has the occupancies.

It needs the raw trace in sources/mustang.csv, which is not in the repository. The
workloads and lighter.csv, which describes them, hold no user identifier.

Run from any directory:

    python workloads/lighter_workloads.py --check    # rebuild and compare with the files
    python workloads/lighter_workloads.py            # write them, only into a new lighter/
"""

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass

import pandas as pd

from ccgrid27_extracts import (
    EXTRACTS, LANL_TZ, MUSTANG, WINDOW, WORKLOADS, build_workload, load_trace, ordered_ids,
)  # fmt: skip

OUTPUT = WORKLOADS / "lighter"
START_DATES = {extract.name: extract.monday for extract in EXTRACTS}


@dataclass(frozen=True)
class LighterWorkload:
    name: str
    start_date: str  # a Monday, at 0 h in Los Alamos
    seed: int | None = None  # None keeps every user
    users: int | None = None


def thin(source: str, seed: int, users: int, suffix: str) -> LighterWorkload:
    return LighterWorkload(f"{source}-{seed}-{suffix}", START_DATES[source], seed, users)


# The names of the thinned workloads are those of the pilot that chose them. "first" is the first number of users that
# reached the target, "previous" is one user less, and "rho" gives the target.
LIGHTER_WORKLOADS = (
    thin("mustang-slack", 0, 32, "rho25"),
    thin("mustang-slack", 0, 92, "first"),
    thin("mustang-slack", 1, 82, "first"),
    thin("mustang-slack", 2, 107, "previous"),
    thin("mustang-slack", 0, 126, "rho80"),
    thin("mustang-stress", 0, 5, "rho25"),
    thin("mustang-stress", 0, 35, "previous"),
    thin("mustang-stress", 1, 51, "previous"),
    thin("mustang-stress", 2, 42, "previous"),
    thin("mustang-stress", 0, 55, "rho80"),
    LighterWorkload("mustang-2011-12-12", "2011-12-12"),
    LighterWorkload("mustang-2016-10-10", "2016-10-10"),
    LighterWorkload("mustang-2015-03-16", "2015-03-16"),
)


# --- Building -----------------------------------------------------------------


def build_lighter_workload(trace: pd.DataFrame, choice: LighterWorkload) -> dict:
    start = pd.Timestamp(choice.start_date, tz=LANL_TZ).tz_convert("UTC")
    workload = build_workload(trace, MUSTANG, start, start + WINDOW, ordered_ids, "stable")
    if choice.users is None:
        return workload
    users_by_job = list_replay_users(trace, start)
    kept_users = choose_users(set(users_by_job.values()), choice.seed, choice.users)
    return keep_jobs(workload, {job_id for job_id, user in users_by_job.items() if user in kept_users})


def list_replay_users(trace: pd.DataFrame, start: pd.Timestamp) -> dict[str, int]:
    """The user of each job submitted in the window, by the ID that build_workload gives the job."""
    submitted = trace[(trace.submit_time >= start) & (trace.submit_time < start + WINDOW)]
    users = submitted.sort_values("submit_time", kind="stable").user_ID.astype(int)
    return {ordered_ids("replay", i, len(users)): user for i, user in enumerate(users, start=1)}


def choose_users(users: set[int], seed: int, count: int) -> set[int]:
    """The first users of an order that only depends on the seed and on their identifiers."""
    if count > len(users):
        raise ValueError(f"cannot keep {count} of {len(users)} users")
    order = sorted(users, key=lambda user: hashlib.sha256(f"{seed}/{user}".encode()).digest()[:8])
    return set(order[:count])


def keep_jobs(workload: dict, job_ids: set[str]) -> dict:
    """The workload with its context jobs and only these replay jobs."""
    jobs = [job for job in workload["jobs"] if is_context(job) or job["id"] in job_ids]
    return workload | {"jobs": jobs, "profiles": {job["profile"]: workload["profiles"][job["profile"]] for job in jobs}}


def is_context(job: dict) -> bool:
    return job["id"].startswith("ctx_")


# --- Files --------------------------------------------------------------------


def describe(choice: LighterWorkload, workload: dict) -> dict:
    """The row of lighter.csv. Counts and node-hours leave the context jobs out."""
    replay = [job for job in workload["jobs"] if not is_context(job)]
    flops = sum(job["res"] * workload["profiles"][job["profile"]]["cpu"] for job in replay)
    return {
        "workload": choice.name,
        "start_date": choice.start_date,
        "seed": choice.seed,
        "users": choice.users,
        "replay_jobs": len(replay),
        "context_jobs": len(workload["jobs"]) - len(replay),
        "node_hours": round(flops / MUSTANG.node_speed / 3600, 1),
    }


def write_workloads(workloads: dict[LighterWorkload, dict]) -> None:
    OUTPUT.mkdir()
    for choice, workload in workloads.items():
        (OUTPUT / f"{choice.name}.json").write_text(json.dumps(workload, indent=2))
    rows = [describe(choice, workload) for choice, workload in workloads.items()]
    with (OUTPUT / "lighter.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_workloads(workloads: dict[LighterWorkload, dict]) -> None:
    for choice, workload in workloads.items():
        if workload != json.loads((OUTPUT / f"{choice.name}.json").read_text()):
            raise ValueError(f"{choice.name} differs from the file")
        print(f"{choice.name}: {len(workload['jobs'])} jobs, identical")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only rebuild the workloads and compare with the files")
    args = parser.parse_args()
    if not args.check and OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} exists; remove it to rebuild")
    trace = load_trace(MUSTANG)
    workloads = {choice: build_lighter_workload(trace, choice) for choice in LIGHTER_WORKLOADS}
    (check_workloads if args.check else write_workloads)(workloads)


if __name__ == "__main__":
    main()
