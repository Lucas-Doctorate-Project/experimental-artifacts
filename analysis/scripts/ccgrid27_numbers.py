"""Every number the CCGrid 2027 paper quotes, from analysis/outputs/ccgrid27-analysis/.

python analysis/scripts/ccgrid27_numbers.py [--results DIR]

Prints the tables and medians and writes them to numbers.txt in the results directory.
Savings and AWRT changes are medians over the 36 windows of each workload unless a
line says otherwise.
"""

import argparse
import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

import helpers
from ccgrid27_data import RESULTS, WORKLOADS
from ccgrid27_plots import RUNTIME_CONFIGS, runtime_shares, share_class

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
MAIN = ["easy-cb_a050", "cats_pd_h06", "cats_kf_h06", "easy-cr_pd_h06", "easy-cr_kf_h06"]
ORDER = list(WORKLOADS)


def by_workload(table, value, index="config"):
    return table.pivot_table(index=index, columns="workload", values=value, aggfunc="median")[ORDER]


def section(title):
    print(f"\n## {title}\n")


def workload_table(easy):
    extracts = pd.read_csv(helpers.ROOT / "workloads/ccgrid27/extracts.csv").set_index("workload")
    waits = easy.groupby("workload").easy_mean_wait_s.agg(["min", "max"])
    if (waits["max"] - waits["min"] > 1e-6).any():
        print("EASY mean wait differs across windows:\n", waits)
    table = extracts.loc[ORDER, ["nodes", "start_local", "replay_jobs", "context_running", "context_waiting",
                                 "mean_nodes_per_job", "mean_use", "hours_at_least_95pct_busy", "hours_below_20pct_busy"]].copy()
    table["easy_mean_wait_min"] = (waits["min"] / 60).loc[ORDER].round(1)
    table["easy_awrt_h"] = (easy.groupby("workload").easy_awrt_s.median() / 3600).loc[ORDER].round(2)
    print(table.T.to_string())


def main_results(pairs, offline):
    for value in ("saving_pct", "response_pct", "moved_intensity_pct"):
        print(f"{value}:\n{by_workload(pairs.loc[pairs.config.isin(MAIN)], value).loc[MAIN].round(3).to_string()}\n")
    for value in ("saving_pct", "response_pct", "bound_saving_pct"):
        print(f"offline {value} by limit:\n{by_workload(offline, value, 'hours').round(3).to_string()}\n")
    print("Range over windows (min, max) at 6 h:")
    six = offline.loc[offline.hours == 6]
    for config in MAIN:
        rows = pairs.loc[pairs.config == config]
        print(config, {w: (round(g.saving_pct.min(), 3), round(g.saving_pct.max(), 3)) for w, g in rows.groupby("workload")})
    print("bound", {w: (round(g.bound_saving_pct.min(), 3), round(g.bound_saving_pct.max(), 3)) for w, g in six.groupby("workload")})
    print("offline", {w: (round(g.saving_pct.min(), 3), round(g.saving_pct.max(), 3)) for w, g in six.groupby("workload")})
    print("\nWindows with a negative saving (of 36):")
    print(pairs.loc[pairs.config.isin(MAIN)].assign(neg=lambda t: t.saving_pct < 0)
          .pivot_table(index="config", columns="workload", values="neg", aggfunc="sum")[ORDER].loc[MAIN].to_string())
    print("offline negative:", six.groupby("workload").saving_pct.apply(lambda s: int((s < 0).sum())).to_dict())
    ratio = six.saving_pct / six.bound_saving_pct
    print("\nOffline / bound, median per-pair ratio at 6 h:",
          six.assign(r=ratio).groupby("workload").r.median().round(3).to_dict(), "pooled", round(ratio.median(), 3))
    print("\nPooled over 108 pairs (only where workloads agree):")
    print(pairs.loc[pairs.config.isin(MAIN)].groupby("config")[["saving_pct", "response_pct"]].median().loc[MAIN].round(3).to_string())
    print(six[["saving_pct", "response_pct", "bound_saving_pct"]].median().round(3).to_string())


def forecasts(pairs):
    print("Previous-day minus known-future saving, median per pair:")
    for policy in ("cats", "easy-cr"):
        kf = pairs.loc[pairs.config == f"{policy}_kf_h06"].set_index(["workload", "trace"]).saving_pct
        pd_ = pairs.loc[pairs.config == f"{policy}_pd_h06"].set_index(["workload", "trace"]).saving_pct
        print(policy, (pd_ - kf).groupby("workload").median().round(3).to_dict())


def limits(pairs):
    rows = pairs.loc[(pairs.policy == "EASY-CR") & (pairs.forecast == "known_future") & (pairs.score_idle_watts <= 10)]
    print("EASY-CR known future by limit (s):")
    for value in ("saving_pct", "response_pct"):
        print(value, "\n", by_workload(rows, value, "delay_limit_s").round(3).to_string())


def idle(pairs, offline):
    print("Accounting at a third of busy power (saving_idle3_pct), same schedules:")
    print(by_workload(pairs.loc[pairs.config.isin(MAIN)], "saving_idle3_pct").loc[MAIN].round(3).to_string())
    six = offline.loc[offline.hours == 6]
    print("offline", six.groupby("workload").saving_idle3_pct.median().round(3).to_dict())
    print("bound", six.groupby("workload").bound_saving_idle3_pct.median().round(3).to_dict())
    print("\nEASY-CR scored with idle power at a third of busy power, accounted the same way:")
    rows = pairs.loc[pairs.config.isin(["easy-cr_kf_h06_idle3", "easy-cr_pd_h06_idle3"])]
    print(by_workload(rows, "saving_idle3_pct").round(3).to_string())
    print(by_workload(rows, "response_pct").round(3).to_string())


def alpha(pairs):
    base = pairs.loc[pairs.config == "easy-cb_a050"].set_index(["workload", "trace"]).saving_pct
    for config in ("easy-cb_a030", "easy-cb_a080"):
        other = pairs.loc[pairs.config == config].set_index(["workload", "trace"]).saving_pct
        print(config, "minus a050, median per pair:", (other - base).groupby("workload").median().round(4).to_dict(),
              "max |median|:", round((other - base).groupby("workload").median().abs().max(), 4))
    print("EASY-CB saving by alpha:\n", by_workload(pairs.loc[pairs.policy == "EASY-CB"], "saving_pct").round(3).to_string())


def absolute(pairs, offline, easy):
    """Table III: EASY emissions and median savings in kg per machine and grid country."""
    easy = easy.assign(machine=np.where(easy.workload == "trinity", "Trinity", "Mustang"))
    rows = [easy.assign(config="EASY emissions (t)", value=easy.easy_carbon_kg / 1000)]
    keyed = easy.set_index(["workload", "trace"]).easy_carbon_kg
    for config in ["cats_kf_h06", "easy-cr_kf_h06", "easy-cb_a050"]:
        part = pairs.loc[pairs.config == config].copy()
        part["value"] = part.saving_pct / 100 * keyed.loc[list(zip(part.workload, part.trace))].to_numpy()
        rows.append(part.assign(config=f"{config} (kg)"))
    six = offline.loc[offline.hours == 6]
    for column, label in (("saving_pct", "offline 6 h (kg)"), ("bound_saving_pct", "bound 6 h (kg)")):
        part = six.copy()
        part["value"] = part[column] / 100 * keyed.loc[list(zip(part.workload, part.trace))].to_numpy()
        rows.append(part.assign(config=label))
    table = pd.concat(rows, ignore_index=True)
    table["machine"] = np.where(table.workload == "trinity", "Trinity", "Mustang")
    print(table.pivot_table(index=["machine", "config"], columns="zone", values="value", aggfunc="median").round(1).to_string())
    print("pairs per cell:", table.groupby(["machine", "config", "zone"]).size().unique())


def held_jobs(held):
    columns = ["delayed_pct", "others_pct", "net_pct", "delayed_jobs", "delayed_job_pct", "delayed_node_hour_pct"]
    print(held.groupby(["config", "scoring", "workload"])[columns].median().round(3).to_string())


def delay_cost(costs):
    columns = ["awrt_change_pct", "chosen_delay_pct", "delayed_rest_pct", "others_pct"]
    print(costs.groupby(["config", "workload"])[columns].median().round(2).to_string())
    print("\nMedian share of the AWRT change from chosen delays:")
    print(costs.assign(share=costs.chosen_delay_pct / costs.awrt_change_pct).groupby(["config", "workload"]).share.median().round(3).to_string())


def runtime(jobs, limits_table):
    jobs = jobs.loc[jobs.config.isin(RUNTIME_CONFIGS)].copy()
    jobs["share_class"] = share_class(jobs.used_share)
    print(runtime_shares(jobs).to_string(index=False, float_format="%.1f"))
    runs = jobs.groupby(["config", "name"])[["expected", "real", "best"]].sum()
    print("\nMean per run (% of EASY emissions), pooled over 108 runs:\n", runs.groupby("config").mean().round(3).to_string())
    print("by workload:\n", runs.join(jobs.groupby("name").workload.first(), on="name").groupby(["config", "workload"]).mean().round(3).to_string())
    over = jobs.loc[jobs.share_class == "Over 90%"].merge(limits_table, on=["workload", "job_id"], how="left", validate="many_to_one")
    if over.raised.isna().any():
        raise ValueError("delayed job missing from requested_times.csv")
    raised_nh = over.loc[over.raised].groupby("config").node_hours.sum() / over.groupby("config").node_hours.sum()
    print("\nShare of the over-90% delayed node-hours from jobs with a raised requested time:", raised_nh.round(3).to_dict())


def requested_times(limits_table):
    limits_table = limits_table.assign(node_hours=limits_table.nodes * limits_table.runtime_s / 3600)
    replay = limits_table.loc[limits_table.job_id.str.startswith("job_")]
    for label, table in (("all jobs", limits_table), ("replay jobs", replay)):
        share = table.groupby("workload").apply(
            lambda t: pd.Series({"jobs_pct": 100 * t.raised.mean(),
                                 "node_hours_pct": 100 * t.node_hours[t.raised].sum() / t.node_hours.sum()}),
            include_groups=False)
        print(label, "\n", share.loc[ORDER].round(1).to_string())
    raised = limits_table.loc[limits_table.raised]
    overrun = raised.runtime_s - raised.limit_s
    print("overrun (s) median by workload:", overrun.groupby(raised.workload).median().round(1).to_dict(),
          "max:", round(overrun.max(), 1))
    print("overrun as share of the limit, median:", (overrun / raised.limit_s).groupby(raised.workload).median().round(5).to_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=__import__("pathlib").Path, default=RESULTS)
    args = parser.parse_args()
    read = lambda name: pd.read_csv(args.results / f"{name}.csv", dtype={"window": str})
    pairs, offline, easy = read("pairs"), read("offline"), read("easy")
    pairs["score_idle_watts"] = pd.to_numeric(pairs.score_idle_watts)
    limits_table = pd.read_csv(helpers.ROOT / "workloads/ccgrid27/requested_times.csv")
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        section("Workloads"), workload_table(easy)
        section("Main comparison at 6 h"), main_results(pairs, offline)
        section("Forecasts"), forecasts(pairs)
        section("Delay limits"), limits(pairs)
        section("Idle power"), idle(pairs, offline)
        section("EASY-CB smoothing factor"), alpha(pairs)
        section("Absolute emissions and savings"), absolute(pairs, offline, easy)
        section("Jobs delayed on purpose"), held_jobs(read("held"))
        section("Who pays for delays"), delay_cost(read("delay_cost"))
        section("Run times"), runtime(read("runtime"), limits_table)
        section("Raised requested times"), requested_times(limits_table)
        section("EASY-CB backfilling allowed (reconstructed)")
        backfill = read("backfill")
        print(backfill.pivot_table(index="category", columns="workload", values="open_share_pct", aggfunc="median")[ORDER].round(1).to_string())
    text = buffer.getvalue()
    (args.results / "numbers.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
