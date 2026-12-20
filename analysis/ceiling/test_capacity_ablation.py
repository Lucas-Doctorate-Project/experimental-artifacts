"""Tests for paired capacity ablations. Run python -m unittest discover -s analysis/ceiling."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import capacity_ablation as ablation
import capacity_results as capacity
from ladder_results import helpers


def schedule(*jobs):
    """One row per (id, submission, EASY start, runtime, nodes), times in hours."""
    return pd.DataFrame([
        dict(job_id=name, submission_time=sub * 3600, starting_time=start * 3600,
             execution_time=duration * 3600, finish_time=(start + duration) * 3600,
             requested_number_of_resources=nodes)
        for name, sub, start, duration, nodes in jobs
    ])


class BoundsTest(unittest.TestCase):
    def test_both_release_rules_cut_the_first_and_last_hours(self):
        jobs = schedule(("A", 0.25, 0.75, 0.75, 2))
        submit = capacity.build_capacity_lp(jobs, 2, 1.25, cut_edges=True)
        easy = capacity.build_capacity_lp(jobs, 2, 1.25, release="easy", cut_edges=True)
        original = capacity.build_capacity_lp(jobs, 2, 1.25)
        np.testing.assert_array_equal(submit.width_limit, [5400, 7200, 5400])
        np.testing.assert_array_equal(easy.width_limit, [1800, 7200, 5400])
        np.testing.assert_array_equal(original.width_limit, [7200, 7200, 7200])
        for lp in (submit, easy, original):
            ablation.check_easy_projection(lp, jobs)
            np.testing.assert_array_equal(lp.easy_busy, [1800, 3600, 0])
            np.testing.assert_array_equal(lp.work, [5400])

    def test_single_partial_hour_and_exact_deadline(self):
        jobs = schedule(("A", 0.25, 0.25, 0.25, 1), ("B", 1, 1, 1, 1))
        lp = capacity.build_capacity_lp(jobs, 1, 0, cut_edges=True)
        np.testing.assert_array_equal(lp.slot_of_variable, [0, 1])
        np.testing.assert_array_equal(lp.width_limit, [900, 3600])
        ablation.check_easy_projection(lp, jobs)

    def test_infeasible_reference_is_rejected(self):
        jobs = schedule(("A", 0, 0, 1, 1), ("ctx_B", 0, 0, 1, 1))
        with self.assertRaisesRegex(ValueError, "EASY violates"):
            ablation.check_easy_projection(capacity.build_capacity_lp(jobs, 1, 1), jobs)
        with self.assertRaisesRegex(ValueError, "release"):
            capacity.build_capacity_lp(jobs, 1, 1, release="unexpected")


class PairedOptimaTest(unittest.TestCase):
    def setUp(self):
        self.jobs = schedule(("A", 0, 0, 1, 1), ("B", 1, 1, 1, 1))
        self.lp = capacity.build_capacity_lp(self.jobs, 1, 2, cut_edges=True)
        self.intensity = np.array([10., 10., 0., 10.])

    def test_binding_budget_and_machine(self):
        # One node-hour can move to the clean hour on the machine. Without
        # contention B admits all of B's work and half of A's in that hour.
        free, shared = ablation.solve_pair(self.lp, self.intensity, 1)
        self.assertAlmostEqual(free.reduction_pct, 75)
        self.assertAlmostEqual(free.delay_h, 1)
        self.assertAlmostEqual(free.busy[2], 5400)
        self.assertAlmostEqual(shared.reduction_pct, 50)
        self.assertAlmostEqual(shared.busy[2], 3600)
        self.assertLessEqual(shared.delay_h, 1)
        row = ablation.measure_loss(self.lp, self.intensity.repeat(4), 1)
        self.assertAlmostEqual(row["loss_pp"], 25)
        self.assertAlmostEqual(row["loss_pct"], 100 / 3)
        self.assertAlmostEqual(row["weeks_pp"] + row["days_pp"] + row["intraday_pp"], 25)
        self.assertLess(max(row["gap_cap_pp"], row["gap_inf_pp"]), 1e-9)

    def test_no_global_budget_agrees_with_zero_price(self):
        free, shared = ablation.solve_pair(self.lp, self.intensity, None)
        self.assertAlmostEqual(free.reduction_pct, 100)
        self.assertGreater(free.delay_h, 1)
        priced = capacity.solve_busy_profile(self.lp, self.intensity, 0)
        self.assertAlmostEqual(self.intensity @ shared.busy, self.intensity @ priced)

    def test_priced_independent_jobs_bound_and_attain_the_budget_optimum(self):
        # Without machine rows each job fills its cheapest hours at I + p*t.
        # At the delay of such a solution, the explicit LP must match its cost.
        jobs = schedule(("A", 0.25, 0.5, 1.75, 2), ("B", 0.75, 1.75, 1.5, 1))
        lp = capacity.build_capacity_lp(jobs, 3, 2, release="easy", cut_edges=True)
        intensity = np.array([12., 9., 10., 3., 5., 1.])
        target, _ = ablation.solve_pair(lp, intensity, 0.6)
        for price in (0, 1.5, 4):
            cost = intensity + price * lp.slot_centers_h
            busy = np.zeros(lp.slots)
            for job in jobs.itertuples():
                left = np.maximum(np.arange(lp.slots) * 3600, job.starting_time)
                right = np.minimum((np.arange(lp.slots) + 1) * 3600, job.finish_time + 7200)
                remaining = job.execution_time
                for t in np.argsort(cost):
                    used = min(remaining, max(0, right[t] - left[t]))
                    busy[t] += used * job.requested_number_of_resources
                    remaining -= used
                self.assertEqual(remaining, 0)
            delay = capacity.compute_delay_h(lp, busy)
            free, _ = ablation.solve_pair(lp, intensity, delay)
            self.assertAlmostEqual(intensity @ free.busy, intensity @ busy)
            floor = intensity @ busy / lp.work.sum() + price * (delay - 0.6)
            self.assertLessEqual(floor, intensity @ target.busy / lp.work.sum() + 1e-10)

    def test_enough_capacity_closes_gap_but_keeps_width(self):
        lp = capacity.build_capacity_lp(self.jobs, 2, 2, cut_edges=True)
        free, shared = ablation.solve_pair(lp, self.intensity, 1)
        self.assertAlmostEqual(free.reduction_pct, shared.reduction_pct)
        # A single two-hour job cannot run both hours in the one clean slot.
        lp = capacity.build_capacity_lp(schedule(("A", 0, 0, 2, 1)), 2, 2, cut_edges=True)
        for optimum in ablation.solve_pair(lp, self.intensity, None):
            self.assertAlmostEqual(optimum.reduction_pct, 50)

    def test_context_takes_capacity_but_stays_out_of_reference(self):
        jobs = schedule(("A", 0, 0, 1, 1), ("ctx_B", 0, 1, 0.5, 1))
        lp = capacity.build_capacity_lp(jobs, 1, 1, release="easy", cut_edges=True)
        ablation.check_easy_projection(lp, jobs)
        np.testing.assert_array_equal(lp.free_capacity, [3600, 1800])
        np.testing.assert_array_equal(lp.easy_busy, [3600, 0])
        row = ablation.measure_loss(lp, np.repeat([10., 0.], 4), 1)
        self.assertAlmostEqual(row["at_easy"], 10)
        self.assertAlmostEqual(row["inf_pct"], 100)
        self.assertAlmostEqual(row["cap_pct"], 50)

    def test_no_advance_at_zero_budget_makes_relative_loss_undefined(self):
        jobs = schedule(("A", 0, 0.5, 1, 1))
        values = np.repeat([0., 10., 10.], 4)
        lp = capacity.build_capacity_lp(jobs, 1, 1, release="easy", cut_edges=True)
        row = ablation.measure_loss(lp, values, 0)
        self.assertAlmostEqual(row["inf_pct"], 0)
        self.assertAlmostEqual(row["loss_pp"], 0)
        self.assertTrue(np.isnan(row["loss_pct"]))
        for rule, cut in (("submit", True), ("easy", False)):
            lp = capacity.build_capacity_lp(jobs, 1, 1, release=rule, cut_edges=cut)
            free, _ = ablation.solve_pair(lp, values[::4], 0)
            self.assertAlmostEqual(free.reduction_pct, 100)
            self.assertAlmostEqual(free.delay_h, -0.5)

    def test_rejects_invalid_budget_short_signal_and_zero_reference(self):
        for budget in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                ablation.solve_pair(self.lp, self.intensity, budget)
        for bad in (self.intensity[:-1], np.zeros(4), -self.intensity, np.full(4, np.nan)):
            with self.assertRaises(ValueError):
                ablation.solve_pair(self.lp, bad, 1)

    def test_negligible_unrestricted_saving_only_reports_points(self):
        values = np.repeat([1., 1., 1. - 1e-9, 1.], 4)
        row = ablation.measure_loss(self.lp, values, 1)
        self.assertTrue(np.isfinite(row["loss_pp"]))
        self.assertTrue(np.isnan(row["loss_pct"]))

    def test_summary_counts_undefined_ratios_and_preserves_pairing(self):
        rows = []
        for trace, u, c in (("t1", 1., 0.), ("t2", 10., 9.), ("t3", 0., 0.)):
            rows.append(dict(trace=trace, zone="DE", workload="w", signal="water", release="easy",
                             edge="cut", max_lateness_h=6., budget_h=None,
                             inf_pct=u, cap_pct=c, loss_pp=u-c, loss_pct=100*(1-c/u) if u else np.nan,
                             d_inf_h=0., d_cap_h=0., weeks_pp=0., days_pp=0., intraday_pp=u-c))
        result = ablation.summarize(pd.DataFrame(rows))
        self.assertEqual(set(result.zone), {"DE", "all"})
        for row in result.itertuples():
            self.assertEqual((row.windows, row.n_relative, row.below_half), (3, 2, 1))
            self.assertAlmostEqual(row.loss_pct, 55)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ablation.summarize(pd.DataFrame(rows + rows))


class CampaignTest(unittest.TestCase):
    def test_pilot_selects_middle_dates(self):
        pilot = ablation.select_windows(True, None)
        self.assertEqual(len(pilot), 12)
        self.assertTrue(pilot.groupby(["zone", "season"]).size().eq(1).all())
        self.assertIn("traces/DE_2021-12-13.csv", set(pilot.file))
        self.assertIn("traces/FR_2022-08-01.csv", set(pilot.file))
        with self.assertRaisesRegex(ValueError, "Unknown"):
            ablation.select_windows(False, ["missing"])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        platform = "../workloads/platforms/mustang.xml"
        machine = helpers.platform(platform)
        # A tiny campaign with actual signal files and no external simulation archive.
        jobs = schedule(("A", 0, 0, 1, 1), ("ctx_B", 0, 1, 1, 1))
        jobs["profile"] = jobs.job_id
        jobs["requested_time"] = 3600
        jobs["final_state"] = "COMPLETED_SUCCESSFULLY"
        workload = self.root / "jobs.json"
        workload.write_text(json.dumps(dict(
            nb_res=machine["nodes"],
            jobs=[dict(id=name, subtime=0, res=1, walltime=3600, profile=name) for name in jobs.job_id],
            profiles={name: dict(type="parallel_homogeneous", cpu=3600 * machine["speed_flops"], com=0)
                      for name in jobs.job_id},
        )))
        self.traces = ["DE_2019-02-04", "PL_2020-07-20"]
        self.files = [f"traces/{trace}.csv" for trace in self.traces]
        self.campaign = self.root / "toy.toml"
        runs, experiments = [], []
        for workload_name in ("mustang-slack", "mustang-stress"):
            for trace in self.traces:
                name = f"{workload_name}_{trace}"
                runs.append(dict(name=name, policy="EASY", workload=workload_name))
                experiments.append(f'[[experiment]]\nname="{name}"\nworkload="{workload}"\n'
                                   f'platform="{platform}"\nenvironmental_trace="../intensities/traces/{trace}.csv"\n')
                (self.root / name).mkdir()
                jobs.to_csv(self.root / name / "out_jobs.csv", index=False)
        self.campaign.write_text("".join(experiments))
        options = self.root / "options/toy"
        options.mkdir(parents=True)
        pd.DataFrame(runs).to_csv(options / "runs.csv", index=False)

    def test_checks_context_and_detects_a_different_easy(self):
        refs = ablation.references(self.campaign, self.root, self.files, None)
        self.assertEqual(len(refs), 2)
        path = self.root / "mustang-slack_PL_2020-07-20/out_jobs.csv"
        jobs = pd.read_csv(path)
        jobs.loc[jobs.job_id == "ctx_B", ["starting_time", "finish_time"]] += 1800
        jobs.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "schedule differs"):
            ablation.references(self.campaign, self.root, self.files, None)
        jobs.iloc[:1].to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "IDs"):
            ablation.references(self.campaign, self.root, self.files, self.traces[1])

    def test_cli_reuses_reference_writes_both_edges_and_refuses_overwrite(self):
        destination = self.root / "result"
        command = [sys.executable, "-B", ablation.__file__, self.campaign, self.root, destination,
                   "--trace", self.traces[1], "--reuse-easy", self.traces[0], "--edge", "both", "--workers", "1"]
        subprocess.run(command, check=True, capture_output=True, text=True)
        paired = pd.read_csv(destination / "paired.csv")
        self.assertEqual(len(paired), 16)
        self.assertEqual(set(paired.trace), {self.traces[1]})
        self.assertEqual(set(paired.edge), {"whole", "cut"})
        self.assertEqual(set(paired.release), {"submit", "easy"})
        self.assertEqual(set(paired.budget_h), {1})
        self.assertEqual(set(paired.max_lateness_h), {6})
        self.assertEqual(len(pd.read_csv(destination / "summary.csv")), 32)
        manifest = json.loads((destination / "manifest.json").read_text())
        self.assertEqual(manifest["reuse_easy"], self.traces[0])
        self.assertEqual(list(manifest["signal_sha256"]), [self.files[1]])
        before = (destination / "paired.csv").read_bytes()
        repeated = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(repeated.returncode, 0)
        self.assertIn("already exists", repeated.stderr)
        self.assertEqual(before, (destination / "paired.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
