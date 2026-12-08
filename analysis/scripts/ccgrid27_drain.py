"""How much the days after the last job finishes weigh in the CCGrid 2027 percentages.

python analysis/scripts/ccgrid27_drain.py <testbed root> <new output dir>

The paper counts emissions over 37 days, while the last job of a pair finishes earlier.
After that, every node draws its no-job power, which adds the same amount to both runs
of a pair and lowers the percentage saving. This matters little at 10 W and more with
nodes kept on (a third of busy power). For each pair this script recomputes the saving
with the horizon ending at the pair's last completion, at both no-job powers, and
reports the share of EASY's emissions that fall after its last completion. The
delay-only bound is recomputed with its horizon ending 6 h after EASY's last completion,
the latest a delayed job can finish.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "analysis/scripts"))

import helpers  # noqa: E402
from ccgrid27_data import HORIZON, easy_runs, idle_third, load, platform, runs, signal  # noqa: E402

BUDGET = 6
WORKERS = 8
POLICY_CONFIGS = (
    "easy-cr_kf_h06",
    "cats_kf_h06",
    "easy-cr_pd_h06",
    "cats_pd_h06",
    "easy-cr_kf_h06_idle3",
    "easy-cr_pd_h06_idle3",
)


def total(jobs: pd.DataFrame, machine: dict, carbon: dict, idle_w: float, horizon: float) -> float:
    return helpers.physical_totals(jobs, machine | {"idle_w": idle_w}, {"carbon": carbon}, horizon)["carbon_g"]


def bound(jobs: pd.DataFrame, machine: dict, carbon: dict, idle_w: float, horizon: float) -> float:
    table = helpers.relaxed_opportunity(
        jobs, carbon, machine | {"idle_w": idle_w}, horizon, "carbon", (BUDGET,), allow_advance=False
    )
    return float(table.set_index("delay_hours").savings_pct[float(BUDGET)])


def run_rows(task: dict) -> list[dict]:
    run, policies = task["run"], task["policies"]
    machine, carbon = platform(run["platform"]), signal(run["environmental_trace"])
    easy = load(run["name"])
    easy_end = float(easy.finish_time.max())
    powers = {"off": machine["idle_w"], "kept_on": idle_third(machine)}
    base = {k: run[k] for k in ("workload", "zone", "window", "trace")}
    rows = []
    for power, idle_w in powers.items():
        full = total(easy, machine, carbon, idle_w, HORIZON)
        bound_end = min(easy_end + BUDGET * 3600, HORIZON)
        rows.append(
            base
            | {
                "config": "easy",
                "power": power,
                "end_days": easy_end / 86400,
                "tail_share_pct": 100 * (1 - total(easy, machine, carbon, idle_w, easy_end) / full),
            }
        )
        rows.append(
            base
            | {
                "config": "bound",
                "power": power,
                "end_days": bound_end / 86400,
                "saving_pct": bound(easy, machine, carbon, idle_w, HORIZON),
                "saving_to_end_pct": bound(easy, machine, carbon, idle_w, bound_end),
            }
        )
        for config, name in policies.items():
            jobs = load(name)
            end = max(easy_end, float(jobs.finish_time.max()))
            rows.append(
                base
                | {
                    "config": config,
                    "power": power,
                    "end_days": end / 86400,
                    "saving_pct": 100 * (1 - total(jobs, machine, carbon, idle_w, HORIZON) / full),
                    "saving_to_end_pct": 100
                    * (1 - total(jobs, machine, carbon, idle_w, end) / total(easy, machine, carbon, idle_w, end)),
                }
            )
    return rows


def main() -> None:
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True)
    table = runs()
    tasks = []
    for run in easy_runs().to_dict("records"):
        same = table.loc[(table.workload == run["workload"]) & (table.trace == run["trace"])]
        policies = dict(zip(same.config, same.name))
        tasks.append({"run": run, "policies": {config: policies[config] for config in POLICY_CONFIGS}})
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [row for result in pool.map(run_rows, tasks) for row in result]
    frame = pd.DataFrame(rows)
    if not np.isfinite(frame.end_days).all():
        raise ValueError("missing end dates")
    frame.to_csv(out / "drain.csv", index=False)
    print(f"{len(frame)} rows saved to {out}")


if __name__ == "__main__":
    main()
