"""How much of a policy's saving comes from reading the signal of its own week, and how much from habit.

A policy may look aware of carbon only because it leaves the early evening idle,
and the early evening is almost always dirty. A clock would do the same. This
test separates the two without any new simulation. Every window has the same
jobs, and EASY does not read the signal, so a schedule decided in one window can
be counted with the signal of another one of the same country. All windows start
on a Monday at local midnight, so the hour and the day of the week still match.

Example: one job of 1 h that EASY runs at 19h, at 500 g/kWh in both weeks. The
policy moves it to 3h in week 1 and to 13h in week 2.

                              counted in week 1    counted in week 2
    decided in week 1 (3h)          40%                  20%
    decided in week 2 (13h)         20%                  60%

- own: the saving counted in the week it was decided in, the diagonal. It is the
  saving_pct of evaluation_metrics.py. Here, 50% on average.
- habit: what the schedules of the other weeks of the country save in this one.
  Here, 20%.
- knowledge: own minus habit, in percentage points. Here, 30.

Usage, from the repository root, with a new output directory:

    python analysis/scripts/signal_swap.py \\
      experiments/final-campaign.toml analysis/outputs/final-campaign /tmp/signal-swap

CHOSEN_CONFIGS has one configuration of each policy, fixed before the campaign
ran. --configs measures others. It writes:

- swaps.csv: the saving of every schedule in every window of its country, over the
  EASY footprint of the machine, for the total and for the intraday part of the
  signal (footprint_scales.py);
- knowledge.csv: own, habit and knowledge of each window. window_summary.py
  gives their medians by country;
- knowledge_test.csv: the mean knowledge and its p-value. If reading the week did not
  help, any pairing of schedules and windows inside a country would do as well.
  p counts how many of 20,000 random pairings save as much as the real one.
  p_holm corrects it for the number of rows of the same signal and scale.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation_metrics as em
import footprint_scales as fs
import helpers

# The middle point of each policy, and the larger price of EASY-CR. Fixed before the campaign ran.
CHOSEN_CONFIGS = (
    "easy-cb_a050",
    *(
        config.format(forecast)
        for forecast in ("kf", "pd", "m7")
        for config in ("easy-cr_{}_h06_l0.1_queue", "cats_{}_h12", "easy-cc_{}_r100_ahead", "easy-cc_{}_r100_current")
    ),
)
PAIRINGS = 20_000
SEED = 0
GROUP_KEYS = ["workload", "config", "zone"]
CASE_KEYS = ["workload", "config", "signal", "scale"]


# --- Counting each schedule in each window ------------------------------------


def measure_swaps(runs: pd.DataFrame) -> pd.DataFrame:
    """The rows of swaps.csv for the runs of one policy, workload and country (locate_policy_runs), one per window."""
    machine = helpers.platform(runs.platform.iloc[0])
    easy = load_shared_easy(runs.easy_folder)
    policies = {run.window: em.load_jobs(run.folder) for run in runs.itertuples()}
    rows = []
    for run in runs.itertuples():
        for name, signal in helpers.load_signals(run.environmental_trace).items():
            savings = count_in_window(easy, policies, machine, name, signal)
            rows += [{"signal": name, "counted_window": run.window} | saving for saving in savings]
    return pd.DataFrame(rows).assign(**runs.iloc[0][GROUP_KEYS])


def load_shared_easy(folders: pd.Series) -> pd.DataFrame:
    """The EASY schedule of the windows. Refuses windows where it differs, because EASY does not read the signal."""
    schedules = [em.load_jobs(folder) for folder in folders]
    columns = ["job_id", "starting_time", "finish_time"]
    for folder, schedule in zip(folders, schedules, strict=True):
        if not schedule[columns].equals(schedules[0][columns]):
            raise ValueError(f"cannot swap schedules: EASY is not the same in {folder} and {folders.iloc[0]}")
    return schedules[0]


def count_in_window(
    easy: pd.DataFrame, policies: dict[str, pd.DataFrame], machine: dict, name: str, signal: dict
) -> list[dict]:
    """What each schedule saves under the signal of one window, in % of the footprint of EASY there."""
    easy_total = em.compute_footprint(easy, machine, name, signal)
    scales = {"total": signal, "intraday": fs.split_signal_by_time_scale(signal)["intraday"]}
    return [
        {"scale": scale, "decided_window": window, "saving_pct": saving}
        for window, policy in policies.items()
        for scale, saving in fs.compute_saving_by_scale(easy, policy, machine, scales, easy_total).items()
    ]


# --- Own, habit and knowledge -------------------------------------------------


def split_saving(swaps: pd.DataFrame) -> pd.DataFrame:
    """The rows of knowledge.csv: the saving of each window, split into habit and knowledge."""
    is_own = swaps.decided_window == swaps.counted_window
    keys = [*CASE_KEYS, "zone", "counted_window"]
    split = pd.DataFrame(
        {
            "own_pct": swaps[is_own].groupby(keys).saving_pct.mean(),
            "habit_pct": swaps[~is_own].groupby(keys).saving_pct.mean(),
        }
    )
    split = split.assign(knowledge_pp=split.own_pct - split.habit_pct)
    return split.reset_index().rename(columns={"counted_window": "window"})


# --- Test ---------------------------------------------------------------------


def assess_knowledge(swaps: pd.DataFrame, knowledge: pd.DataFrame) -> pd.DataFrame:
    """The rows of knowledge_test.csv, one per policy, workload, signal and scale."""
    tests = knowledge.groupby(CASE_KEYS).knowledge_pp.agg(windows="size", mean_knowledge_pp="mean")
    tests["p"] = pd.Series({case: compute_p_value(rows) for case, rows in swaps.groupby(CASE_KEYS)})
    tests["p_holm"] = tests.groupby(["signal", "scale"]).p.transform(correct_for_many_tests)
    return tests.reset_index()


def compute_p_value(swaps: pd.DataFrame) -> float:
    """How often a random pairing of schedules and windows, inside each country, saves as much as the real one.

    One is added to both counts, so that p is never zero (Phipson and Smyth, 2010).
    """
    rng = np.random.default_rng(SEED)
    own, random = 0.0, np.zeros(PAIRINGS)
    for _, country in swaps.groupby("zone"):
        savings = country.pivot(index="decided_window", columns="counted_window", values="saving_pct").to_numpy()
        own += np.trace(savings)
        random += draw_pairings(savings, rng)
    return float((1 + (random >= own - 1e-9).sum()) / (1 + PAIRINGS))


def draw_pairings(savings: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The total saving of many random pairings, each using every schedule and every window once."""
    windows = len(savings)
    schedules = np.argsort(rng.random((PAIRINGS, windows)), axis=1)
    return savings[schedules, np.arange(windows)].sum(axis=1)


def correct_for_many_tests(p: pd.Series) -> pd.Series:
    """Holm's correction. The smallest of n p-values is multiplied by n, the next by n - 1, never decreasing."""
    ordered = p.sort_values()
    corrected = (ordered * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return corrected.reindex(p.index)


# --- Command line -------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", type=Path, help="the campaign TOML, such as experiments/final-campaign.toml")
    parser.add_argument("outputs", type=Path, help="the folder with one subfolder per run")
    parser.add_argument("output_dir", type=Path, help="a new directory for the three tables")
    parser.add_argument("--configs", nargs="+", default=CHOSEN_CONFIGS, help="configurations to measure")
    parser.add_argument("--workers", type=int, default=2, help="groups measured at once (default %(default)s)")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists")
    return args


def select_groups(runs: pd.DataFrame, configs: list[str]) -> list[pd.DataFrame]:
    """The runs of the configurations, by policy, workload and country."""
    missing = set(configs) - set(runs.config)
    if missing:
        raise ValueError(f"the campaign does not run {sorted(missing)}")
    return [group for _, group in runs[runs.config.isin(configs)].groupby(GROUP_KEYS)]


def main() -> None:
    args = parse_arguments()
    groups = select_groups(em.locate_policy_runs(args.campaign, args.outputs), args.configs)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        swaps = pd.concat(pool.map(measure_swaps, groups), ignore_index=True)
    knowledge = split_saving(swaps)
    args.output_dir.mkdir(parents=True)
    swaps.to_csv(args.output_dir / "swaps.csv", index=False)
    knowledge.to_csv(args.output_dir / "knowledge.csv", index=False)
    assess_knowledge(swaps, knowledge).to_csv(args.output_dir / "knowledge_test.csv", index=False)


if __name__ == "__main__":
    main()
