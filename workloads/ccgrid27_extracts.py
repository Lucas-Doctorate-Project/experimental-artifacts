"""Rebuild the CCGrid 2027 workload extracts at Monday 00:00 LANL local time.

Applies the conversion of notebooks/mustang.ipynb and notebooks/trinity.ipynb (trace
hygiene, requested times raised to the actual run time, context jobs at time zero) with
three changes:

- Each extract starts at Monday 00:00 America/Denver, as the intensity windows start at
  Monday 00:00 local time. The notebooks started extracts at Monday 00:00 UTC, which put
  the LANL day six or seven hours later on the grid clock.
- Job IDs sort as text in the intended queue order, because Batsched breaks ties between
  equal submission times by comparing IDs as text. With the notebooks' IDs, every
  ctx_queued job came before every ctx_run job and ctx_queued10 before ctx_queued2.
- Context jobs are marked "deferrable": false, so Batsched's environmental policies never
  delay them on purpose. They rebuild the machine state at the extract start and are not
  part of the measured work.

The extracts keep the weeks the notebooks selected, and trinity_stress is not rebuilt.
sources/trinity.csv is the raw Moab log; renaming four columns gives the formatted schema
the notebook read. `--check` rebuilds the existing UTC files in original/ with the
notebooks' IDs and requires every job and profile to match before anything is written.

Run from the repository root inside `nix develop ./nix`:

    python3 workloads/ccgrid27_extracts.py --check
    python3 workloads/ccgrid27_extracts.py
    python3 workloads/ccgrid27_extracts.py --limits
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

WORKLOADS = Path(__file__).resolve().parent
OUTPUT = WORKLOADS / "ccgrid27"
LANL_TZ = "America/Denver"
WINDOW = pd.Timedelta(weeks=4)
TRINITY_RAW_COLUMNS = {
    "submission_time": "submit_time",
    "start_date": "start_time",
    "end_date": "end_time",
    "nodes_requested": "node_count",
}


@dataclass(frozen=True)
class Machine:
    name: str
    nodes: int
    cores_per_node: int
    core_freq: float
    flop_per_cycle: int

    @property
    def node_speed(self):
        # same expression order as the notebooks, so profiles match bit for bit
        return self.cores_per_node * self.core_freq * self.flop_per_cycle


MUSTANG = Machine("mustang", 1600, 24, 2.3e9, 2)
TRINITY = Machine("trinity", 9408, 32, 2.3e9, 16)


@dataclass(frozen=True)
class Extract:
    name: str
    machine: Machine
    monday: str
    original: str | None


EXTRACTS = [
    Extract("mustang-slack", MUSTANG, "2015-04-13", "mustang_slack.json"),
    Extract("mustang-stress", MUSTANG, "2013-01-07", "mustang_stress.json"),
    Extract("trinity", TRINITY, "2016-02-29", "trinity_slack.json"),
]


def load_trace(machine):
    df = pd.read_csv(WORKLOADS / "sources" / f"{machine.name}.csv", low_memory=False)
    if machine is TRINITY:
        missing = set(TRINITY_RAW_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"trinity.csv lacks raw Moab columns {sorted(missing)}")
        df = df.rename(columns=TRINITY_RAW_COLUMNS)
    for col in ["submit_time", "start_time", "end_time"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    valid_nodes = (df["node_count"] > 0) & (df["node_count"] <= machine.nodes)
    ran = df[
        valid_nodes & df["start_time"].notna() & (df["start_time"] <= df["end_time"])
    ].copy()
    ran["runtime_sec"] = (
        (ran["end_time"] - ran["start_time"]).dt.total_seconds().clip(lower=1.0)
    )
    wallclock_sec = pd.to_timedelta(
        ran["wallclock_limit"], errors="coerce"
    ).dt.total_seconds()
    ran["walltime_sec"] = np.ceil(
        wallclock_sec.where(wallclock_sec > 0, ran["runtime_sec"]).clip(
            lower=ran["runtime_sec"]
        )
    )
    ran["limit_sec"] = wallclock_sec.where(wallclock_sec > 0)
    return ran


def notebook_ids(kind, i, count):
    return {"run": f"ctx_run{i}", "queued": f"ctx_queued{i}", "replay": f"job{i}"}[kind]


def ordered_ids(kind, i, count):
    if count >= 10 ** (5 if kind == "replay" else 4):
        raise ValueError(f"{count} {kind} jobs exceed the zero padding")
    return {
        "run": f"ctx_1run_{i:04d}",
        "queued": f"ctx_2queued_{i:04d}",
        "replay": f"job_{i:05d}",
    }[kind]


def build_workload(ran, machine, t0, t1, make_id, sort_kind, limits=None):
    """Batsim workload for [t0, t1): non-deferrable context jobs at time zero, then replay jobs.

    If `limits` is a list, each job's requested-time limit in the trace and its full
    run time are appended to it, to find the jobs whose requested time was raised.
    """
    running = ran[(ran["start_time"] < t0) & (ran["end_time"] >= t0)]
    waiting = ran[(ran["submit_time"] < t0) & (ran["start_time"] >= t0)]
    replay = ran[(ran["submit_time"] >= t0) & (ran["submit_time"] < t1)]
    jobs, profiles = [], {}

    def add(job_id, subtime, res, runtime_sec, walltime_sec, row, deferrable=True):
        if limits is not None:
            limits.append({"job_id": job_id, "limit_s": row.limit_sec,
                           "runtime_s": row.runtime_sec, "nodes": int(res)})
        if job_id in profiles:
            raise ValueError(f"duplicate job ID {job_id}")
        profiles[job_id] = {
            "type": "parallel_homogeneous",
            "cpu": float(runtime_sec) * machine.node_speed,
            "com": 0.0,
        }
        jobs.append(
            {
                "id": job_id,
                "subtime": float(subtime),
                "res": int(res),
                "walltime": int(max(walltime_sec, np.ceil(runtime_sec))),
                "profile": job_id,
            }
        )
        if not deferrable:
            jobs[-1]["deferrable"] = False

    rows = running.sort_values("start_time", kind=sort_kind)
    for i, row in enumerate(rows.itertuples(), start=1):
        elapsed = (t0 - row.start_time).total_seconds()
        remaining = max((row.end_time - t0).total_seconds(), 1.0)
        add(make_id("run", i, len(rows)), 0.0, row.node_count, remaining,
            row.walltime_sec - elapsed, row, deferrable=False)
    rows = waiting.sort_values("submit_time", kind=sort_kind)
    for i, row in enumerate(rows.itertuples(), start=1):
        add(make_id("queued", i, len(rows)), 0.0, row.node_count, row.runtime_sec,
            row.walltime_sec, row, deferrable=False)
    rows = replay.sort_values("submit_time", kind=sort_kind)
    for i, row in enumerate(rows.itertuples(), start=1):
        add(make_id("replay", i, len(rows)), (row.submit_time - t0).total_seconds(),
            row.node_count, row.runtime_sec, row.walltime_sec, row)
    if not all(0 < job["res"] <= machine.nodes for job in jobs):
        raise ValueError("invalid job resource request")
    return {"nb_res": machine.nodes, "jobs": jobs, "profiles": profiles}


def hourly_allocation(ran):
    """Nodes in use, sampled at the end of each hour as in the notebooks."""
    events = pd.concat(
        [
            pd.Series(ran["node_count"].to_numpy(), index=ran["start_time"].to_numpy()),
            pd.Series(-ran["node_count"].to_numpy(), index=ran["end_time"].to_numpy()),
        ]
    ).sort_index()
    return events.cumsum().resample("1h").last().ffill()


def describe(extract, ran, allocated, t0, t1, workload):
    util = allocated[t0:t1] / extract.machine.nodes
    replay = [job for job in workload["jobs"] if job["id"].startswith("job")]
    nodes = np.array([job["res"] for job in replay])
    run_time = np.array(
        [workload["profiles"][job["profile"]]["cpu"] for job in replay]
    ) / extract.machine.node_speed
    return {
        "workload": extract.name,
        "machine": extract.machine.name,
        "nodes": extract.machine.nodes,
        "start_local": t0.tz_convert(LANL_TZ).isoformat(),
        "start_utc": t0.isoformat(),
        "replay_jobs": len(replay),
        "context_running": sum(job["id"].startswith("ctx_1run") for job in workload["jobs"]),
        "context_waiting": sum(job["id"].startswith("ctx_2queued") for job in workload["jobs"]),
        "mean_nodes_per_job": round(float(nodes.mean()), 1),
        "node_hours": round(float((nodes * run_time).sum() / 3600), 1),
        "mean_use": round(float(util.mean()), 3),
        "hours_at_least_95pct_busy": round(float((util >= 0.95).mean()), 3),
        "hours_below_20pct_busy": round(float((util < 0.2).mean()), 3),
    }


def tie_groups(workload):
    """Jobs as (kind, subtime, res, walltime, cpu), with each tie group sorted."""
    return sorted(
        (job["id"].rstrip("0123456789"), job["subtime"], job["res"], job["walltime"],
         workload["profiles"][job["profile"]]["cpu"])
        for job in workload["jobs"]
    )


def check_originals(traces):
    """Rebuild the notebooks' UTC files and require them to match.

    Mustang must match exactly. The raw Trinity log lists jobs in another row order than
    the formatted file the notebook read, so jobs submitted in the same second can be
    numbered differently; for Trinity every job must match within its tie group.
    """
    for extract in EXTRACTS:
        t0 = pd.Timestamp(extract.monday, tz="UTC")
        rebuilt = build_workload(
            traces[extract.machine.name], extract.machine, t0, t0 + WINDOW,
            notebook_ids, "quicksort",
        )
        for job in rebuilt["jobs"]:
            job.pop("deferrable", None)  # the notebooks predate the field
        path = WORKLOADS / "original" / extract.original
        original = json.loads(path.read_text())
        if extract.machine is TRINITY and tie_groups(rebuilt) == tie_groups(original):
            print(f"{path.name}: rebuilt {len(rebuilt['jobs'])} jobs, identical up to "
                  f"numbering within equal submission times")
            continue
        if rebuilt != original:
            mismatched = [
                (a["id"], b["id"])
                for a, b in zip(rebuilt["jobs"], original["jobs"])
                if a != b or rebuilt["profiles"][a["id"]] != original["profiles"][b["id"]]
            ]
            raise ValueError(
                f"{path.name}: rebuilt {len(rebuilt['jobs'])} jobs, original has "
                f"{len(original['jobs'])}; first mismatches {mismatched[:5]}"
            )
        print(f"{path.name}: rebuilt {len(rebuilt['jobs'])} jobs, identical")


def write_extracts(traces):
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} exists; remove it to rebuild")
    OUTPUT.mkdir()
    rows = []
    for extract in EXTRACTS:
        ran = traces[extract.machine.name]
        t0 = pd.Timestamp(extract.monday, tz=LANL_TZ).tz_convert("UTC")
        if t0.tz_convert(LANL_TZ).weekday() != 0:
            raise ValueError(f"{extract.name}: {extract.monday} is not a Monday")
        t1 = t0 + WINDOW
        workload = build_workload(ran, extract.machine, t0, t1, ordered_ids, "stable")
        ids = [job["id"] for job in workload["jobs"]]
        order = sorted(range(len(ids)), key=lambda k: (workload["jobs"][k]["subtime"], ids[k]))
        if order != list(range(len(ids))):
            raise ValueError(f"{extract.name}: ID order differs from the intended queue order")
        with open(OUTPUT / f"{extract.name}.json", "w", encoding="utf-8") as f:
            json.dump(workload, f, indent=2)
        row = describe(extract, ran, hourly_allocation(ran), t0, t1, workload)
        rows.append(row)
        print(row)
    pd.DataFrame(rows).to_csv(OUTPUT / "extracts.csv", index=False)


def write_limits(traces):
    """requested_times.csv: each job's trace limit and full run time, to find raised requested times.

    A job's requested time was raised when its run time exceeds its limit in the trace.
    The workloads must already exist and are rebuilt to check that they match.
    """
    path = OUTPUT / "requested_times.csv"
    if path.exists():
        raise FileExistsError(path)
    tables = []
    for extract in EXTRACTS:
        t0 = pd.Timestamp(extract.monday, tz=LANL_TZ).tz_convert("UTC")
        limits = []
        workload = build_workload(traces[extract.machine.name], extract.machine, t0,
                                  t0 + WINDOW, ordered_ids, "stable", limits)
        written = json.loads((OUTPUT / f"{extract.name}.json").read_text())
        if workload != written:
            raise ValueError(f"{extract.name}: rebuilt workload differs from the written one")
        tables.append(pd.DataFrame(limits).assign(workload=extract.name))
    table = pd.concat(tables, ignore_index=True)
    table["raised"] = table.limit_s < table.runtime_s
    table[["workload", "job_id", "nodes", "limit_s", "runtime_s", "raised"]].to_csv(path, index=False)
    print(table.groupby("workload").raised.mean().round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="only rebuild the notebooks' UTC files and compare")
    parser.add_argument("--limits", action="store_true",
                        help="write requested_times.csv for the existing extracts")
    args = parser.parse_args()
    traces = {m.name: load_trace(m) for m in (MUSTANG, TRINITY)}
    check_originals(traces)
    if args.limits:
        write_limits(traces)
    elif not args.check:
        write_extracts(traces)


if __name__ == "__main__":
    main()
