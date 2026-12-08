"""Non-CCS factor sensitivity of the CCGrid 2027 savings, computed offline from the finished runs.

python analysis/scripts/ccgrid27_ccs.py <testbed root> <new output dir>

The paper's traces average UNECE coal and gas variants with and without carbon capture.
This script rebuilds each campaign window with the validation's `non_ccs` profile
(intensities/validation/factors.csv: hard coal and coal-derived gas 933.33, gas, oil and
other 430 gCO2eq/kWh, every other source unchanged). It first checks that the `study`
profile reproduces every tracked window trace. Then, for each of the 108 EASY runs and
under both profiles, it computes the window's mean intensity and mean daily swing, the
delay-only bound and offline shifting at 6 h, and the savings of the EASY-CR and CATS
runs at 6 h rescored with their schedules unchanged. The online policies chose their
starts on the study traces, so their non-CCS values are rescorings, not new decisions.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "analysis/scripts"))
sys.path.insert(0, str(ROOT / "intensities"))

import helpers  # noqa: E402
from ccgrid27_data import HORIZON, awrt, carbon_g, easy_runs, load, platform, runs  # noqa: E402
from offline_shifting import shift_jobs  # noqa: E402
from validation.carbon_validation import (  # noqa: E402
    COUNTRY_TIMEZONES,
    _load_clean_generation,
    load_factor_profiles,
)

BUDGET = 6
STEP = 900
DAY_STEPS = 96
WINDOW_DAYS = 28
WORKERS = 8
POLICY_CONFIGS = ("easy-cr_kf_h06", "cats_kf_h06", "easy-cr_pd_h06", "cats_pd_h06")
PROFILES = ("study", "non_ccs")


def window_descriptors(values: np.ndarray) -> tuple[float, float]:
    """Mean intensity and mean daily swing (daily max - min over the window mean) of the 28-day portion."""
    days = values[: WINDOW_DAYS * DAY_STEPS].reshape(WINDOW_DAYS, DAY_STEPS)
    mean = float(days.mean())
    return mean, float((days.max(axis=1) - days.min(axis=1)).mean() / mean)


def build_traces(out: Path) -> tuple[dict, pd.DataFrame]:
    """Write one non-CCS copy of every campaign window trace. Returns trace paths and window descriptors."""
    factors = load_factor_profiles()
    windows = easy_runs()[["zone", "window", "trace", "environmental_trace"]].drop_duplicates("trace")
    if len(windows) != 36:
        raise ValueError(f"expected 36 windows, got {len(windows)}")
    folder = out / "traces"
    folder.mkdir()
    paths, rows = {}, []
    for zone, group in windows.groupby("zone"):
        generation = _load_clean_generation(ROOT / f"intensities/raw/{zone}.csv", zone)
        total = generation.sum(axis=1)
        series = {
            profile: generation.mul(factors[profile].reindex(generation.columns), axis="columns").sum(axis=1) / total
            for profile in PROFILES
        }
        for window in group.itertuples():
            tracked = pd.read_csv(ROOT / "experiments" / window.environmental_trace)
            is_carbon = (tracked.property == "carbon_intensity").to_numpy()
            carbon = tracked.loc[is_carbon]
            steps = len(carbon)
            if not np.array_equal(carbon.timestamp.to_numpy(), np.arange(steps) * STEP):
                raise ValueError(f"{window.trace}: irregular carbon grid")
            position = series["study"].index.get_loc(pd.Timestamp(window.window, tz=COUNTRY_TIMEZONES[zone]))
            values = {
                profile: series[profile].iloc[position : position + steps].round(4).to_numpy() for profile in PROFILES
            }
            error = float(np.abs(values["study"] - carbon.value.to_numpy()).max())
            if len(values["study"]) != steps or error > 5e-5:
                raise ValueError(f"{window.trace}: study profile does not reproduce the tracked trace ({error})")
            rebuilt = tracked.copy()
            rebuilt.loc[is_carbon, "value"] = values["non_ccs"]
            path = folder / f"{window.trace}.csv"
            rebuilt.to_csv(path, index=False)
            paths[window.trace] = {"study": window.environmental_trace, "non_ccs": str(path)}
            for profile in PROFILES:
                mean, swing = window_descriptors(values[profile])
                rows.append({"zone": zone, "trace": window.trace, "profile": profile, "mean": mean, "swing": swing})
    return paths, pd.DataFrame(rows)


def run_rows(task: dict) -> list[dict]:
    run, paths, policies = task["run"], task["paths"], task["policies"]
    machine = platform(run["platform"])
    jobs = load(run["name"])
    easy_awrt = awrt(jobs)
    scheduled = {config: load(name) for config, name in policies.items()}
    rows = []
    for profile in PROFILES:
        carbon = helpers.load_signals(paths[profile])["carbon"]
        easy_total = carbon_g(jobs, machine, carbon)
        bound = (
            helpers.relaxed_opportunity(jobs, carbon, machine, HORIZON, "carbon", (BUDGET,), allow_advance=False)
            .set_index("delay_hours")
            .savings_pct[float(BUDGET)]
        )
        starts, _ = shift_jobs(jobs, carbon, machine, HORIZON, BUDGET)
        shifted = jobs.assign(
            starting_time=starts, finish_time=starts + jobs.execution_time, waiting_time=starts - jobs.submission_time
        )
        row = {
            "workload": run["workload"],
            "zone": run["zone"],
            "window": run["window"],
            "trace": run["trace"],
            "profile": profile,
            "easy_carbon_kg": easy_total / 1000,
            "bound_pct": float(bound),
            "shift_pct": 100 * (1 - carbon_g(shifted, machine, carbon) / easy_total),
            "shift_response_pct": 100 * (awrt(shifted) / easy_awrt - 1),
        }
        for config, policy_jobs in scheduled.items():
            row[f"{config}_pct"] = 100 * (1 - carbon_g(policy_jobs, machine, carbon) / easy_total)
        rows.append(row)
    return rows


def main() -> None:
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True)
    paths, windows = build_traces(out)
    windows.to_csv(out / "windows.csv", index=False)
    print(f"rebuilt {len(paths)} windows, study profile reproduces every tracked trace")
    table = runs()
    tasks = []
    for run in easy_runs().to_dict("records"):
        same = table.loc[(table.workload == run["workload"]) & (table.trace == run["trace"])]
        policies = dict(zip(same.config, same.name))
        tasks.append(
            {"run": run, "paths": paths[run["trace"]], "policies": {config: policies[config] for config in POLICY_CONFIGS}}
        )
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [row for result in pool.map(run_rows, tasks) for row in result]
    pd.DataFrame(rows).to_csv(out / "ccs.csv", index=False)
    print(f"{len(rows)} rows saved to {out}")


if __name__ == "__main__":
    main()
