"""Audit the two EASY-CC campaigns and compute paired carbon comparisons on grid.

From the repository root after the two campaigns have finished:
    venv/bin/python analysis/scripts/cc_mean7_pilot.py

The standard evaluation tables cover both signals. paired.csv uses carbon only,
with differences M7 minus PD/KF at fixed r and at the *M7* delay. Linear
interpolation strictly within observed support, excluding the synthetic EASY
segment. No extrapolation. The policy cannot necessarily realize a mix.
"""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

import cats
import delay_metrics as dm
import helpers

PILOT = helpers.ROOT / "analysis/outputs/cc-mean7"
CASE = ["zone", "window", "workload"]
DAY = 86400
STEP = 900
FORECASTS = ("previous_day", "known_future", "mean_7_days")
MEASURES = ["saving_pct", "saving_weeks_pct", "saving_days_pct", "saving_intraday_pct",
            "delta_wrt_h", "slowdown_ratio", "area_share_above_24h", "hold_h", "queue_h"]


def carbon(path: Path, start: int, stop: int) -> np.ndarray:
    rows = pd.read_csv(path, float_precision="round_trip")
    rows = rows.loc[(rows.property == "carbon_intensity") & (rows.zone == "AS0")]
    if not np.array_equal(rows.timestamp, np.arange(start * DAY, stop * DAY, STEP)):
        raise ValueError(f"missing or irregular carbon trace in {path}")
    values = rows.value.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"invalid values in {path}")
    return values.reshape(-1, 96)


def plan_blocks(days: np.ndarray, issued: int) -> list[list[int]]:
    """Independent calculation of the 24 largest slots per day, earliest first."""
    blocks = []
    for day, profile in enumerate(days):
        highest = sorted(range(96), key=lambda i: (-profile[i], i))[:24]
        for i in sorted(highest):
            start = issued + day * DAY + i * STEP
            if blocks and start == blocks[-1][1]:
                blocks[-1][1] += STEP
            else:
                blocks.append([start, start + STEP])
    return blocks


def forecast_days(signal: np.ndarray, day: int, forecast: str) -> np.ndarray:
    """signal[0] is day -7. Use integer units of 0.0001 for exact ties."""
    if forecast == "known_future":
        return signal[7 + day:9 + day]
    if forecast == "previous_day":
        profile = signal[6 + day]
    elif forecast == "mean_7_days":
        profile = signal[day:day + 7].sum(axis=0)
    else:
        raise ValueError(f"unexpected forecast {forecast}")
    return np.stack([profile, profile])


def check_plans(run, signal: np.ndarray, profiles, jobs) -> tuple[np.ndarray, int]:
    """Check logged today and tomorrow including replanning, merged blocks and drain."""
    plans = dm.read_log_messages(run.folder, '{"event":"capacity_blocks"')
    dirty = np.zeros(28 * 96, dtype=bool)
    issued_days = set()
    previous = -1
    for line in plans:
        plan = json.loads(line)
        # The scheduler issues at the first event of a day. Drain days can be silent.
        issued = plan["issued"]
        if not 0 <= issued < 48 * DAY or issued % DAY or issued <= previous:
            raise ValueError(f"{run.name}: invalid issue {issued} after {previous}")
        day = int(issued // DAY)
        previous = issued
        issued_days.add(day)
        if plan["withheld_nodes"] != int(run.withheld_nodes):
            raise ValueError(f"{run.name} day {day}: expected {run.withheld_nodes} nodes, got {plan['withheld_nodes']}")
        if profiles is not None and run.forecast != "known_future":
            profile = profiles[run.forecast][day]
            days = np.stack([profile, profile])
        else:
            days = forecast_days(signal, day, run.forecast)
        expected = plan_blocks(days, day * DAY)
        if plan["blocks"] != expected:
            raise ValueError(f"wrong plan in {run.name}, day {day}")
        if day < 28:
            for begin, end in expected:
                dirty[begin // STEP:min(end // STEP, (day + 1) * 96)] = True
    if not (dirty.reshape(28, 96).sum(axis=1) == 24).all():
        raise ValueError(f"incomplete arrival-period plans in {run.name}")
    events = jobs[["submission_time", "starting_time", "finish_time"]].to_numpy()
    event_days = set(np.floor(events[events >= 0] / DAY).astype(int))
    missing = sorted(event_days - issued_days)
    if missing:
        raise ValueError(f"{run.name}: missing plans on job event days {missing}")
    gaps = sorted(set(range(max(issued_days))) - issued_days)
    if gaps:
        print(f"{run.name}: no job events or plans on drain days {gaps} (zero-based)")
    return dirty, len(plans)


def occupancy(jobs: pd.DataFrame, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Running nodes and waiting jobs over each interval starting at times[i]."""
    start = np.searchsorted(times, jobs.starting_time)
    end = np.searchsorted(times, jobs.finish_time)
    arrival = np.searchsorted(times, jobs.submission_time)
    size = jobs.requested_number_of_resources
    busy = np.zeros(len(times))
    queued = np.zeros(len(times))
    np.add.at(busy, start, size)
    np.add.at(busy, end, -size)
    np.add.at(queued, arrival, 1)
    np.add.at(queued, start, -1)
    return busy.cumsum()[:-1], queued.cumsum()[:-1]


def capacity_diagnostics(easy, jobs, dirty, nodes, r):
    """First 28 days only. Count node-hours on the reissued day's dirty slots.

    Idle nodes up to r while a job waits measure compatibility with the target.
    They need not be fake jobs. The net change against EASY may exceed r.
    """
    times = np.unique(np.r_[np.arange(len(dirty) + 1) * STEP,
                            easy.submission_time, easy.starting_time, easy.finish_time,
                            jobs.submission_time, jobs.starting_time, jobs.finish_time])
    baseline, _ = occupancy(easy, times)
    busy, waiting = occupancy(jobs, times)
    slot = (times[:-1] // STEP).astype(int)
    hours = np.diff(times) / 3600 * np.r_[dirty, False][np.minimum(slot, len(dirty))]
    return {"planned_node_h": r * hours.sum(),
            "net_busy_drop_node_h": hours @ (baseline - busy),
            "idle_up_to_r_with_queue_node_h": hours @ (np.minimum(nodes - busy, r) * (waiting > 0)),
            "mean_waiting_jobs_dirty": (hours @ waiting) / hours.sum()}


def audit_case(case, profiles=None):
    import evaluation_metrics as em

    row = case.iloc[0]
    real = helpers.ROOT / "experiments" / row.environmental_trace
    past = real.with_name(real.stem + "_past.csv")
    signal = np.rint(np.vstack([carbon(past, -7, 0), carbon(real, 0, 48)]) * 10000).astype(np.int64)
    machine = helpers.platform(row.platform)
    easy = cats.load(row.easy_folder / "out_jobs.csv")
    workload = json.loads((helpers.ROOT / "experiments" / row.workload_path).read_text())
    if set(easy.job_id) != {str(j["id"]) for j in workload["jobs"]}:
        raise ValueError(f"incomplete EASY schedule for {row.easy_name}")
    if not easy.finish_time.between(0, em.HORIZON_SECONDS).all():
        raise ValueError(f"unfinished EASY jobs for {row.easy_name}")
    cats.check_schedule(easy, easy, machine["nodes"])
    expected = {(m, n) for m in FORECASTS for n in (50, 100, 200)}
    if len(case) != 9 or set(zip(case.forecast, case.withheld_nodes.astype(int))) != expected:
        raise ValueError(f"incomplete pilot for {row.easy_name}")
    for run in case.itertuples():
        if run.score_signal != "carbon" or float(run.dirty_fraction) != .25 or run.policy != "EASY-CC":
            raise ValueError(f"unexpected settings for {run.name}")
        jobs = cats.load(run.folder / "out_jobs.csv")
        cats.check_schedule(jobs, easy, machine["nodes"])
        if not jobs.finish_time.between(0, em.HORIZON_SECONDS).all():
            raise ValueError(f"unfinished jobs for {run.name}")
        dirty, plans = check_plans(run, signal, profiles, jobs)
        diagnostics = capacity_diagnostics(easy, jobs, dirty, machine["nodes"], int(run.withheld_nodes))
        yield dict(name=run.name, plans=plans, last_finish_days=jobs.finish_time.max()/DAY, **diagnostics)


def pair_case(case: pd.DataFrame):
    """Pair M7 against each control with the same r and at M7's delay where supported."""
    for reference in FORECASTS[:2]:
        curve = case[case.forecast == reference].sort_values("delta_wrt_h")
        x = curve.delta_wrt_h.to_numpy()
        if len(x) != 3 or (np.diff(x) <= 0).any():
            raise ValueError(f"ambiguous {reference} interpolation")
        for _, run in case[case.forecast == "mean_7_days"].iterrows():
            same = curve.loc[curve.withheld_nodes == run.withheld_nodes].iloc[0]
            h = run.delta_wrt_h
            supported = bool(x[0] <= h <= x[-1])
            row = dict(run[CASE + ["name", "withheld_nodes", "delta_wrt_h"]])
            row.update(reference=reference, reference_min_h=x[0], reference_max_h=x[-1], supported=supported)
            for col in MEASURES:
                row[f"same_r_diff_{col}"] = run[col] - same[col]
                if col != "delta_wrt_h":
                    row[f"equal_delay_diff_{col}"] = run[col] - np.interp(h, x, curve[col]) if supported else np.nan
            yield row


def audit_inputs(root: Path):
    """Independently rebuild historical rankings from accounting values and observation times."""
    from prepare_cc_mean7 import EXPERIMENTS, read_samples

    profiles = {}
    manifests = []
    for group, count in (("cc36-controls", 504), ("cc36-weekly", 216)):
        path = root / f"{group}.toml"
        manifest = helpers.read_campaign_runs(path).set_index("name")
        manifests.append(manifest)
        rows = tomllib.loads(path.read_text())["experiment"]
        if len(rows) != count or len(manifest) != count:
            raise ValueError(f"incomplete {group}")
        for row in rows:
            spec = manifest.loc[row["name"]]
            real = EXPERIMENTS / row["environmental_trace"]
            key = real.stem
            if (real.parent.resolve() != root.resolve() or key != f"{spec.zone}_{spec.window}"
                    or (spec.policy == "EASY" and row["variant_options"])
                    or (group == "cc36-weekly") != (spec.forecast == "mean_7_days")):
                raise ValueError(row["name"])
            if spec.policy == "EASY":
                continue
            options = json.loads((EXPERIMENTS / row["variant_options"]).read_text())
            suffix = {"previous_day": "_pd", "mean_7_days": "_m7", "known_future": ""}[spec.forecast]
            if (EXPERIMENTS / options["intensity_trace"] != real.with_name(key + suffix + ".csv")
                    or options["forecast"] != ("previous_day" if suffix else "known_future")
                    or options["withheld_nodes"] != int(spec.withheld_nodes)
                    or options["dirty_fraction"] != .25 or options["signal"] != "carbon"):
                raise ValueError(row["name"])
            if key in profiles:
                continue
            samples = read_samples(key)
            observed = np.vstack([carbon(root / f"{key}_past.csv", -7, 0), carbon(real, 0, 48)])
            units = np.rint(observed * 10000).astype(np.int64)
            daily, weekly = [], []
            for day in range(48):
                week = units[day:day + 7].copy()
                stop = day * 96
                last = samples.index[samples.index < stop][-1]
                tail = stop - last - 1
                if tail:
                    week.ravel()[-tail:] = week.ravel()[-tail - 1]
                daily.append(week[-1])
                weekly.append(week.sum(axis=0))
            profiles[key] = {"previous_day": np.array(daily), "mean_7_days": np.array(weekly)}
            for method, tag, scale in (("previous_day", "pd", 10000), ("mean_7_days", "m7", 70000)):
                saved = carbon(root / f"{key}_{tag}.csv", -1, 47)
                np.testing.assert_array_equal(saved, profiles[key][method] / scale, err_msg=key)
        print(group, count)
    if len(profiles) != 36:
        raise ValueError("expected 36 windows")
    cases = pd.concat(manifests, verify_integrity=True).groupby(CASE)
    expected = {("EASY", "", "")} | {("EASY-CC", m, str(n)) for m in FORECASTS for n in (50, 100, 200)}
    if len(cases) != 72:
        raise ValueError("expected 72 cases")
    for key, case in cases:
        if set(zip(case.policy, case.forecast, case.withheld_nodes)) != expected:
            raise ValueError(key)
    print("Checked 36 windows x 48 issues x 2 forecasts")
    return profiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--causal36", action="store_true")
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    if args.inputs_only and not args.causal36:
        parser.error("--inputs-only requires --causal36")
    root = PILOT.with_name("cc-mean7-causal36") if args.causal36 else PILOT
    profiles = audit_inputs(root) if args.causal36 else {}
    if args.inputs_only:
        return
    import evaluation_metrics as em

    names = ("cc36-controls", "cc36-weekly") if args.causal36 else ("cc-mean7-controls", "cc-mean7-pilot")
    controls, pilot = (root / name for name in names)
    runs = em.locate_policy_runs(controls.with_suffix(".toml"), controls,
                                 [(pilot.with_suffix(".toml"), pilot)]).assign(facility="grid")
    cases = runs.groupby(CASE)
    if len(cases) != (72 if args.causal36 else 4) or len(runs) != 9 * len(cases):
        raise ValueError("incomplete grid")
    diagnostics = []
    for _, case in cases:
        key = Path(case.iloc[0].environmental_trace).stem
        diagnostics.extend(audit_case(case, profiles[key] if args.causal36 else None))
    diagnostics = pd.DataFrame(diagnostics)
    metrics = em.add_exchange_rates(em.compute_run_metrics(runs, None))
    carbon_rows = metrics.loc[metrics.signal == "carbon"].merge(diagnostics, on="name", validate="one_to_one")
    carbon_rows["slowdown_ratio"] = carbon_rows.bounded_slowdown / carbon_rows.easy_bounded_slowdown
    pairs = pd.DataFrame([row for _, case in carbon_rows.groupby(CASE) for row in pair_case(case)])
    destination = root / "eval-grid"
    em.write_tables(metrics, em.compute_case_comparisons(metrics), destination)
    carbon_rows.to_csv(destination / "carbon.csv", index=False)
    pairs.to_csv(destination / "paired.csv", index=False)
    if args.causal36:
        from cc_mean7_sensitivity import reverse_pairs
        reverse = [row for _, case in carbon_rows.groupby(CASE) for row in reverse_pairs(case)]
        pd.DataFrame(reverse).to_csv(destination / "pd-anchor.csv", index=False)
    print(f"Checked {len(carbon_rows)} schedules against EASY and {diagnostics.plans.sum()} plans")
    print(pairs.groupby(["reference", "withheld_nodes"]).supported.sum())


if __name__ == "__main__":
    main()
