"""Run with python -m unittest discover -s experiments.

Set JOINT_BINARIES=1 with joint-enabled batsched and batsim on PATH for the two-host checks.
Set ORIGINAL_BATSCHED to compare with the pre-joint binary as well.
"""

import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

import prepare_joint_signal as joint
from prepare_victor_masters_final import (
    EXPERIMENTS, INTENSITIES, NAME, build_options, describe_configs, describe_delay_price, describe_run,
)

FORECASTS = ("known_future", "previous_day")


class BlendTest(unittest.TestCase):
    def test_scaling_and_queue_price_agree_with_standardized_score(self):
        past = np.random.default_rng(15).uniform([10, 1], [600, 4], (672, 2))
        candidates = np.array([[300., 1.], [200., 2.], [130., 4.]])
        for alpha in (0, .25, .5, .75, 1):
            blend = joint.Blend.fit(alpha, past)
            weights = np.array([alpha, 1 - alpha]) / past.std(axis=0)
            delay = np.array([0, .25, .5])
            # One hour of work, two hours of queued work in whole-machine units.
            reference = (candidates - past.mean(0)) @ weights + .1 * (past @ weights).std() * 3 * delay
            actual = blend.values(candidates) + .1 * blend.sigma * 3 * delay
            np.testing.assert_allclose(actual - actual[0], (reference - reference[0]) / weights.sum())
            self.assertEqual(actual.argmin(), reference.argmin())
            self.assertAlmostEqual(blend.sigma, blend.values(past).std())

    def test_coincident_signals_and_cancellation(self):
        c = np.arange(672, dtype=float)
        pairs = np.column_stack([c, c])
        np.testing.assert_array_equal(joint.Blend.fit(.5, pairs).values(pairs), c)
        for water in [671-c, np.ones(672), 1 + c*1e-16]:
            with self.assertRaises(ValueError):
                joint.Blend.fit(.5, np.column_stack([c, water]))
        for alpha in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                joint.Blend.fit(alpha, pairs)
        with self.assertRaises(ValueError):
            joint.Blend.fit(.5, pairs[:-1])

    def test_water_cannot_inherit_carbon_price(self):
        spec = describe_delay_price(.1, True, "previous_day", "past") | dict(signal="water")
        with self.assertRaises(ValueError):
            build_options(spec, "mustang", "trace", "history", {"past": 99.})

    def test_pure_json_matches_campaign_byte_for_byte(self):
        with (INTENSITIES / "windows.csv").open() as stream:
            windows = list(csv.DictReader(stream))
        self.assertEqual(len(windows), 36)
        for window in windows:
            key = Path(window["file"]).stem
            trace = Path("../intensities") / window["file"]
            history = Path("options") / NAME / "history" / f"{key}.csv"
            past = joint.past_means(window)
            for alpha in (0., 1.):
                decision = joint.prepare_decision(trace, history, past, alpha, Path("unused"))
                self.assertEqual((decision.trace, decision.history), (trace, history))
                for forecast, short in zip(FORECASTS, ("kf", "pd")):
                    cats = f"cats_{short}_h06" + ("" if alpha else "_water")
                    expected = EXPERIMENTS / "options" / NAME / f"{cats}_{key}.json"
                    options = decision.policy("CATS", forecast)[1]
                    self.assertEqual((json.dumps(options, indent=2) + "\n").encode(), expected.read_bytes())
                    config = f"easy-cr_{short}_h06_l0.1_queue_past-sigma_mustang_{key}.json"
                    reference = EXPERIMENTS / "options" / (NAME + "-m1-past-sigma") / config
                    expected = reference.read_bytes()
                    if not alpha:
                        # No legacy M1 water. Build an independent control from M1 carbon.
                        control = json.loads(expected)
                        control.update(signal="water", delay_price=.1 * float(past[:, 1].std()))
                        expected = (json.dumps(control, indent=2) + "\n").encode()
                    options = decision.policy("M1", forecast)[1]
                    self.assertEqual((json.dumps(options, indent=2) + "\n").encode(), expected, key)


def fixture(folder: Path, changed=False, background=20.):
    """Prices at t=0, 900 and 1800 seconds favour C, the blend and W respectively."""
    folder.mkdir()
    yesterday = np.full((96, 2), background)
    yesterday[:3] = [[1, 9], [3, 3], [9, 1]]
    today = yesterday[::-1].copy() if changed else yesterday.copy()
    trace, history = folder / "physical.csv", folder / "history.csv"
    for path, first, samples in [(trace, 0, today), (history, -96, np.vstack([yesterday, today]))]:
        with path.open("x") as out:
            out.write("timestamp,zone,property,value\n")
            for i, pair in enumerate(samples, first):
                for signal, value in zip(joint.SIGNALS, pair):
                    out.write(f"{i*900},AS0,{signal}_intensity,{value}\n")
    hourly = yesterday.reshape(24, 4, 2).mean(1)
    return trace, history, np.tile(hourly, (28, 1))


class TraceTest(unittest.TestCase):
    def test_native_options_do_not_confuse_carbon_weight_and_ema(self):
        with tempfile.TemporaryDirectory() as temp:
            data = fixture(Path(temp) / "input")
            decision = joint.prepare_native_decision(*data, .25)
            spec, cb = decision.policy("EASY-CB", smoothing=.8)
            self.assertEqual((cb["alpha"], cb["smoothing_factor"]), (.25, .8))
            self.assertEqual((spec["signal_alpha"], spec["alpha"]), (.25, .8))
            self.assertNotIn("forecast", cb)
            with self.assertRaises(ValueError):
                decision.policy("EASY-CB", "previous_day")
            for forecast in FORECASTS:
                for mechanism in ("M1", "EASY-CR", "CATS", "EASY-CC"):
                    spec, options = decision.policy(mechanism, forecast)
                    self.assertEqual(spec["score_signal"], "mixed")
                    self.assertEqual(options["signal"], "joint")
                    self.assertEqual(options["alpha"], .25)
                    self.assertEqual(options["forecast"], forecast)
                    self.assertEqual("delay_price" in options, mechanism == "M1")
                    day = mechanism == "CATS" or forecast == "previous_day"
                    self.assertEqual(options.get("intensity_trace", options.get("history_file")), str(data[int(day)]))

    def test_metadata_history_and_separation(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            trace, history, past = fixture(folder / "input")
            original = trace.read_bytes(), history.read_bytes()
            opts = trace, history, past, .5, folder
            decision = joint.prepare_decision(*opts)
            self.assertEqual(decision.environmental_trace, trace)
            self.assertNotIn(trace, (decision.trace, decision.history))
            self.assertEqual(original, (trace.read_bytes(), history.read_bytes()))
            cut = joint.read_signals(decision.history)["carbon"]
            future = joint.read_signals(decision.trace)["carbon"]
            self.assertEqual(list(cut), list(range(-86400, 86400, 900)))
            self.assertEqual(list(future), list(range(0, 86400, 900)))
            self.assertEqual(future, {t: v for t, v in cut.items() if t >= 0})
            self.assertEqual([float(future[t]) for t in (0, 900, 1800)], [5, 3, 5])
            for mechanism in ("CATS", "M1"):
                for forecast in FORECASTS:
                    spec, options = decision.policy(mechanism, forecast)
                    metadata = describe_run("test", "cfg", spec, options, "mustang-slack",
                                            dict(zone="FR", start_date="2018-03-12"))
                    self.assertEqual(metadata["score_signal"], "mixed")
                    self.assertEqual(metadata["signal_alpha"], .5)
                    self.assertEqual(options["signal"], "carbon")
                    if mechanism == "M1":
                        self.assertEqual(options["delay_price"], .1 * decision.blend.sigma)
                        self.assertTrue(options["price_queue_delay"])
                        self.assertEqual(options["min_relative_gain"], 0)
            with self.assertRaises(FileExistsError):
                joint.prepare_decision(*opts)
            with self.assertRaises(ValueError):
                joint.prepare_decision(trace, history, past+1, .25, folder)
            history.write_text(history.read_text().replace("0,AS0,water_intensity,9.0\n", ""))
            with self.assertRaises(ValueError):
                joint.prepare_decision(trace, history, past, .25, folder)


@unittest.skipUnless(os.getenv("JOINT_BINARIES") == "1", "requires local batsim and batsched")
class SchedulingTest(unittest.TestCase):
    def simulate(self, variant, options, trace, binary="batsched"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            platform = root / "platform.xml"
            hosts = "".join(f'<host id="{name}" speed="100Mf" coordinates="0 0 0">'
                            '<prop id="wattage_per_state" value="10:120:320"/></host>'
                            for name in ("master_host", "host0", "host1"))
            platform.write_text('<?xml version="1.0"?>\n<!DOCTYPE platform SYSTEM '
                                '"https://simgrid.org/simgrid.dtd">\n<platform version="4.1">'
                                f'<zone id="AS0" routing="Vivaldi">{hosts}</zone></platform>')
            workload = root / "workload.json"
            specs = [("job", 2, 0, 895, 100)]
            if variant == "greenfilling":
                # A small job can backfill next to long while head waits for both hosts.
                specs = [("long", 1, 0, 4000, 3500), ("head", 2, 10, 300, 100), ("job", 1, 901, 300, 100)]
            if variant == "capacity_withholding":
                specs = [("long", 1, 0, 4000, 3500), ("job", 1, 1, 300, 100)]
            jobs = [dict(id=name, res=n, subtime=t, walltime=w, profile=name) for name, n, t, w, _ in specs]
            profiles = {name: dict(type="delay", delay=runtime) for name, _, _, _, runtime in specs}
            workload.write_text(json.dumps(dict(nb_res=2, jobs=jobs, profiles=profiles)))
            config = root / "options.json"
            config.write_text(json.dumps(options))
            socket = ["--socket-endpoint", f"ipc://{root}/sock"]
            log = root / "scheduler.log"
            with log.open("w") as output:
                scheduler = subprocess.Popen([binary, "-v", variant, "--variant_options_filepath", config,
                                              *socket], stdout=output, stderr=output)
                try:
                    result = subprocess.run(["batsim", "-p", platform, "-w", workload, "-e", root / "out",
                                             "--environmental-footprint-dynamic", trace, *socket],
                                            capture_output=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr[-1600:])
                    self.assertEqual(scheduler.wait(timeout=5), 0, log.read_text()[-1600:])
                finally:
                    if scheduler.poll() is None:
                        scheduler.kill()
                        scheduler.wait()
            marker = {"cats": b"cats_admission ", "green_window_scheduling": b'{"event":"green_window_selected"',
                      "capacity_withholding": b'{"event":"capacity_blocks"', "greenfilling": b"Greenfilling decision"}[variant]
            choices = [line[line.index(marker):].split(b" (signal=")[0]
                       for line in log.read_bytes().splitlines() if marker in line]
            self.assertTrue(choices)
            jobs = root / "out_jobs.csv"
            with jobs.open() as stream:
                starts = {row["job_id"]: float(row["starting_time"]) for row in csv.DictReader(stream)}
            return choices, jobs.read_bytes(), starts["job"]

    def test_native_against_precomputed_for_every_mechanism(self):
        reference = os.getenv("ORIGINAL_BATSCHED", "batsched")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = fixture(root / "input", background=4.)
            changed = fixture(root / "changed", True, background=4.)
            starts = {}
            for alpha in (0., .25, .5, .75, 1.):
                native = joint.prepare_native_decision(*data, alpha)
                other = joint.prepare_native_decision(*changed, alpha)
                precomputed = joint.prepare_decision(*data, alpha, root / "index")
                for policy in ("EASY-CB", "EASY-CR", "M1", "EASY-CC", "CATS"):
                    for mode in ((None,) if policy == "EASY-CB" else FORECASTS):
                        with self.subTest(alpha=alpha, policy=policy, mode=mode):
                            def run(source, binary="batsched"):
                                spec, options = source.policy(policy, mode, withheld_nodes=1, dirty_fraction=1/96)
                                if policy == "EASY-CB":
                                    options["greenfilling_debug"] = True
                                return self.simulate(spec["variant"], options, data[0], binary)

                            result = run(native)
                            self.assertEqual(result, run(precomputed, reference))
                            starts.setdefault((policy, mode), set()).add(result[-1])
                            if mode == "previous_day":
                                changed_run = run(other)
                                if policy == "EASY-CC":
                                    # A block callback can trigger tomorrow's plan. At that
                                    # point the perturbed day is history, not future.
                                    self.assertEqual(result[0][0], changed_run[0][0])
                                    self.assertEqual(json.loads(result[0][0])["issued"], 0)
                                    self.assertEqual(result[1:], changed_run[1:])
                                    for original, revised in zip(result[0][1:], changed_run[0][1:]):
                                        self.assertGreaterEqual(json.loads(original)["issued"], 86400)
                                        self.assertNotEqual(original, revised)
                                else:
                                    self.assertEqual(result, changed_run)
            # Ensure each scenario can actually distinguish decision signals.
            for case, values in starts.items():
                self.assertGreater(len(values), 1, case)

    def test_conflict_pure_replay_and_unobserved_future(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = fixture(root / "standard")
            changed = fixture(root / "changed", True)
            trace, history, past = data
            for alpha, start in [(1., 0), (.5, 900), (0., 1800)]:
                decision = joint.prepare_decision(*data, alpha, root / "original")
                altered = joint.prepare_decision(*changed, alpha, root / "altered")
                for mechanism in ("CATS", "M1"):
                    for forecast, short in zip(FORECASTS, ("kf", "pd")):
                        with self.subTest(alpha=alpha, mechanism=mechanism, forecast=forecast):
                            spec, options = decision.policy(mechanism, forecast)
                            variant = spec["variant"]
                            run = self.simulate(variant, options, trace)
                            self.assertEqual(run[-1], start)
                            if alpha in (0., 1.):
                                column = "carbon" if alpha else "water"
                                if mechanism == "CATS":
                                    config = f"cats_{short}_h06" + ("" if alpha else "_water")
                                    pure = describe_configs()[config]
                                    control = build_options(pure, "mustang", str(trace), str(history), {})
                                else:
                                    pure = describe_delay_price(.1, True, forecast, "past") | dict(signal="carbon")
                                    sigma = float(past[:, 0 if alpha else 1].std())
                                    control = build_options(pure, "mustang", str(trace), str(history), {"past": sigma})
                                    control["signal"] = column
                                self.assertEqual(run, self.simulate(variant, control, trace))
                            if forecast == "previous_day":
                                alternative = altered.policy(mechanism, forecast)[1]
                                self.assertEqual(run, self.simulate(variant, alternative, trace))


if __name__ == "__main__":
    unittest.main()
