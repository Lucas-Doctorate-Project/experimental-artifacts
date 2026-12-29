"""Tests of lighter_workloads.py on small tables, and of the committed workloads. None needs the raw trace."""

import csv
import json
import unittest

import pandas as pd

from lighter_workloads import (
    LIGHTER_WORKLOADS, OUTPUT, LighterWorkload, build_lighter_workload, choose_users, describe, is_context, keep_jobs,
)  # fmt: skip


def build_trace(rows: list[tuple]) -> pd.DataFrame:
    """A trace in hours from the start of 2015-04-13 in Los Alamos: user, submission, start, end."""
    start = pd.Timestamp("2015-04-13", tz="America/Denver").tz_convert("UTC")
    trace = pd.DataFrame(rows, columns=["user_ID", "submit_time", "start_time", "end_time"])
    for column in ("submit_time", "start_time", "end_time"):
        trace[column] = start + pd.to_timedelta(trace[column], unit="h")
    runtime = (trace.end_time - trace.start_time).dt.total_seconds()
    return trace.assign(node_count=2, runtime_sec=runtime, walltime_sec=runtime, limit_sec=runtime)


class ChooseUsersTest(unittest.TestCase):
    def test_fewer_users_are_part_of_more_users(self):
        users = set(range(50))
        self.assertLess(choose_users(users, 0, 10), choose_users(users, 0, 30))

    def test_seeds_give_different_orders(self):
        users = set(range(50))
        self.assertNotEqual(choose_users(users, 0, 10), choose_users(users, 1, 10))

    def test_refuses_more_users_than_there_are(self):
        with self.assertRaises(ValueError):
            choose_users({1, 2}, 0, 3)


class BuildWorkloadTest(unittest.TestCase):
    def test_keeps_every_job_of_a_user_and_none_of_the_others(self):
        trace = build_trace([(7, 1, 2, 3), (8, 2, 3, 4), (7, 5, 6, 7), (8, 6, 7, 8)])
        first = choose_users({7, 8}, 0, 1)
        workload = build_lighter_workload(trace, LighterWorkload("thinned", "2015-04-13", seed=0, users=1))
        expected = {f"job_{i:05d}" for i, user in enumerate((7, 8, 7, 8), start=1) if user in first}
        self.assertEqual({job["id"] for job in workload["jobs"]}, expected)

    def test_without_a_seed_keeps_every_user(self):
        trace = build_trace([(7, 1, 2, 3), (8, 2, 3, 4)])
        workload = build_lighter_workload(trace, LighterWorkload("whole", "2015-04-13"))
        self.assertEqual(len(workload["jobs"]), 2)

    def test_context_jobs_stay(self):
        jobs = [{"id": name, "profile": name} for name in ("ctx_1run_0001", "job_00001", "job_00002")]
        workload = {"nb_res": 4, "jobs": jobs, "profiles": {job["id"]: {} for job in jobs}}
        kept = keep_jobs(workload, {"job_00002"})
        self.assertEqual([job["id"] for job in kept["jobs"]], ["ctx_1run_0001", "job_00002"])
        self.assertEqual(set(kept["profiles"]), {"ctx_1run_0001", "job_00002"})


class CommittedWorkloadsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workloads = {
            choice: json.loads((OUTPUT / f"{choice.name}.json").read_text()) for choice in LIGHTER_WORKLOADS
        }

    def test_table_describes_the_files(self):
        with (OUTPUT / "lighter.csv").open() as stream:
            table = list(csv.DictReader(stream))
        described = [describe(choice, workload) for choice, workload in self.workloads.items()]
        expected = [{key: "" if value is None else str(value) for key, value in row.items()} for row in described]
        self.assertEqual(table, expected)

    def test_only_context_jobs_cannot_be_delayed(self):
        for choice, workload in self.workloads.items():
            with self.subTest(choice.name):
                fixed = {job["id"] for job in workload["jobs"] if not job.get("deferrable", True)}
                self.assertEqual(fixed, {job["id"] for job in workload["jobs"] if is_context(job)})


if __name__ == "__main__":
    unittest.main()
