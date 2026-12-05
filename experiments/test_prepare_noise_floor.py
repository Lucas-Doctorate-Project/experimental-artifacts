"""Tests for the perturbation of prepare_noise_floor. Run from experiments/ with::

    python -m unittest test_prepare_noise_floor -v
"""

import unittest

from prepare_noise_floor import jitter_submissions

WORKLOAD = {
    "nb_res": 4,
    "jobs": [
        {"id": "ctx_1", "subtime": 0.0, "res": 2, "walltime": 60, "profile": "ctx_1"},
        {"id": "job_1", "subtime": 3.0, "res": 1, "walltime": 60, "profile": "job_1"},
        {"id": "job_2", "subtime": 100.0, "res": 1, "walltime": 60, "profile": "job_2"},
        {"id": "job_3", "subtime": 100.0, "res": 4, "walltime": 60, "profile": "job_3"},
    ],
    "profiles": {},
}


def submissions(workload: dict) -> dict[str, float]:
    return {job["id"]: job["subtime"] for job in workload["jobs"]}


class JitterTest(unittest.TestCase):
    def test_moves_replay_jobs_within_the_limit_and_keeps_context_jobs(self):
        original = submissions(WORKLOAD)
        for seed in range(50):
            moved = submissions(jitter_submissions(WORKLOAD, seed, 10))
            with self.subTest(seed=seed):
                self.assertEqual(moved.keys(), original.keys())
                self.assertEqual(moved["ctx_1"], 0.0)
                for job_id in ("job_1", "job_2", "job_3"):
                    self.assertLessEqual(abs(moved[job_id] - original[job_id]), 10)
                    self.assertGreaterEqual(moved[job_id], 0.0)

    def test_keeps_jobs_sorted_and_the_source_unchanged(self):
        perturbed = jitter_submissions(WORKLOAD, 7, 10)
        times = [job["subtime"] for job in perturbed["jobs"]]

        self.assertEqual(times, sorted(times))
        self.assertEqual(submissions(WORKLOAD)["job_2"], 100.0)

    def test_same_seed_gives_the_same_copy(self):
        self.assertEqual(jitter_submissions(WORKLOAD, 3, 10), jitter_submissions(WORKLOAD, 3, 10))
        self.assertNotEqual(jitter_submissions(WORKLOAD, 3, 10), jitter_submissions(WORKLOAD, 4, 10))


if __name__ == "__main__":
    unittest.main()
