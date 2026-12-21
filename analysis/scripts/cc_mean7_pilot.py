"""Audit the two EASY-CC campaigns and compute paired carbon comparisons on grid.

From the repository root after the two campaigns have finished:
    venv/bin/python analysis/scripts/cc_mean7_pilot.py

The standard evaluation tables cover both signals. paired.csv uses carbon only,
with differences M7 minus PD/KF at fixed r and at the *M7* delay. Linear
interpolation strictly within observed support, excluding the synthetic EASY
segment. No extrapolation. The policy cannot necessarily realize a mix.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import cats
import delay_metrics as dm
import evaluation_metrics as em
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


def check_plans(run, signal: np.ndarray) -> tuple[np.ndarray, int]:
    """Check logged today and tomorrow including replanning, merged blocks and drain."""
    plans = dm.read_log_messages(run.folder, '{"event":"capacity_blocks"')
    dirty = np.zeros(28 * 96, dtype=bool)
    for day, line in enumerate(plans):
        plan = json.loads(line)
        if day >= 48 or plan["issued"] != day * DAY or plan["withheld_nodes"] != int(run.withheld_nodes):
            raise ValueError(f"unexpected issue or capacity in {run.name}, day {day}")
        expected = plan_blocks(forecast_days(signal, day, run.forecast), day * DAY)
        if plan["blocks"] != expected:
            raise ValueError(f"wrong plan in {run.name}, day {day}")
        if day < 28:
            for begin, end in expected:
                dirty[begin // STEP:min(end // STEP, (day + 1) * 96)] = True
    if not (dirty.reshape(28, 96).sum(axis=1) == 24).all():
        raise ValueError(f"incomplete arrival-period plans in {run.name}")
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


def audit_case(case):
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
        dirty, plans = check_plans(run, signal)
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


def main():
    controls, pilot = PILOT / "cc-mean7-controls", PILOT / "cc-mean7-pilot"
    runs = em.locate_policy_runs(controls.with_suffix(".toml"), controls,
                                 [(pilot.with_suffix(".toml"), pilot)]).assign(facility="grid")
    cases = runs.groupby(CASE)
    if len(cases) != 4:
        raise ValueError("expected two Mustang workloads in each of two pilot windows")
    diagnostics = pd.DataFrame([row for _, case in cases for row in audit_case(case)])
    metrics = em.add_exchange_rates(em.compute_run_metrics(runs, None))
    carbon_rows = metrics.loc[metrics.signal == "carbon"].merge(diagnostics, on="name", validate="one_to_one")
    carbon_rows["slowdown_ratio"] = carbon_rows.bounded_slowdown / carbon_rows.easy_bounded_slowdown
    pairs = pd.DataFrame([row for _, case in carbon_rows.groupby(CASE) for row in pair_case(case)])
    destination = PILOT / "eval-grid"
    em.write_tables(metrics, em.compute_case_comparisons(metrics), destination)
    carbon_rows.to_csv(destination / "carbon.csv", index=False)
    pairs.to_csv(destination / "paired.csv", index=False)
    print(f"Checked {len(carbon_rows)} schedules against EASY and {diagnostics.plans.sum()} plans")
    print(pairs.groupby(["reference", "withheld_nodes"]).supported.sum())


if __name__ == "__main__":
    main()
