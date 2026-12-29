# Analysis

From the repository root, enter `nix develop ./nix`. Run scripts with `python analysis/scripts/<script>.py`.

## Figures

Figures go to `analysis/figures/{png,pdf}/`, replacing previous versions.

| Script | Figure content |
| --- | --- |
| `results.py` | Footprint, service metrics, and alpha sensitivity |
| `opportunity.py` | Delay-only savings bound and Greenfilling |
| `backfill_allowed.py` | When Greenfilling allows backfilling |
| `policy_comparison.py` | Carbon saving, area-weighted response time, shifted-job intensity, and horizon sensitivity |
| `oracle.py` | Shared policy figures plus delay by job class |
| `queue_gain_loss.py` | Gain from jobs that ran cleaner and loss from jobs that ran dirtier, for job shifting and CATS, and by job size |
| `held_jobs.py` | Savings from jobs delayed on purpose and all other jobs, for job shifting and CATS |
| `held_walltime.py` | Expected, real, and best possible saving of delayed jobs by share of requested time used |
| `swing.py` | Savings versus daily intensity variation |

Use `--output-dir PATH` for another destination and `--data-dir PATH` to export per-case CSVs to a new directory.

To compute offline shifting, use a new output directory, then render the shared comparison from its CSV.

```sh
python analysis/scripts/offline_shifting.py --output-dir /tmp/offline-shifting
python analysis/scripts/offline_shifting.py --output-dir /tmp/offline-shifting --figure-dir analysis/figures
```

## Inputs and accounting

Simulation archives live in `analysis/outputs/` and are excluded from Git. Oracle analysis reads both `green-window-scheduling/` and `green-window-scheduling-resume/`. `held_jobs.py`, `held_walltime.py`, and `queue_gain_loss.py` compare job shifting and CATS at the 6 h limit with known future intensity, through `delayed_jobs.py`. They read the job-shifting decision logs in `green-window-scheduling-debug-6h/` and the CATS admissions in `forecast-cross-20261104/full/cats_known_future_*`. The 24 h decision logs of `experiments/green-window-scheduling-debug.toml` are no longer read by any figure. They are kept only on `ime`, in `~/greenfilling/experimental-artifacts-gws-debug-20261103/`. `swing.py` reads `offline-shifting/results.csv`, or a file selected with `--offline-results PATH`.

Footprints include idle nodes and context jobs over 37 days for original campaigns, 35 for alpha sensitivity, and 70 for resampled campaigns. Service metrics exclude context jobs.

The campaigns ran with PUE 1 and WUE 0, the grid intensities alone. `helpers.load_signals(path, facility=...)` instead gives the intensities per kWh of IT energy of a facility scenario of `intensities/facility/` (`dry`, `continuous` or `economizer`), so `physical_totals` gives the facility footprint without new simulations. Test with `python -m unittest discover -s analysis/scripts`.

## Evaluation metrics

`evaluation_metrics.py` compares every policy run of a campaign with the EASY run of its workload and window. Use a new output directory.

```sh
python analysis/scripts/evaluation_metrics.py \
  experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/evaluation
```

`runs.csv` has one row per policy run and footprint signal (`signal`, carbon or water). It repeats what the campaign says of each run and adds:

| Column | Meaning | Unit |
| --- | --- | --- |
| `easy_name` | The EASY run it is compared with | |
| `facility` | Where the footprint is counted: `grid`, as simulated, or a scenario of `--facility` | |
| `awrt_change_h` | Change in the area-weighted response time (AWRT) | h |
| `chosen_delay_h` | Its part that the policy chose, beyond the EASY start of each job. Empty for EASY-CB, which logs no decision | h |
| `remaining_awrt_change_h` | `awrt_change_h` minus `chosen_delay_h` | h |
| `delayed_above_6h_pct`, `_12h_`, `_24h_` | Node-hours in jobs that finished more than 6, 12 or 24 h later than under EASY | % |
| `largest_delay_h` | Delay of the job that finished latest against EASY | h |
| `bounded_slowdown_ratio` | Mean bounded slowdown under the policy, over the one under EASY. Every job counts the same, whatever its size | |
| `moved_context_pct` | Node-hours of the context jobs that started at another time than under EASY | % |
| `jobs_saving_pct` | Footprint saved, over that of the replay jobs under EASY. The available saving uses the same base | % |
| `saving_pct` | Footprint saved, over the EASY footprint of the whole machine | % |
| `saving_kg_or_l` | The same saving, in kg CO2eq for carbon and L for water | kg, L |
| `saving_weeks_pct`, `_days_`, `_intraday_` | The parts of `saving_pct` that came from changes in intensity over weeks, between days and within the day. They add up to it | % |

`--facility dry`, `continuous` or `economizer` counts the same schedules with the country's PUE and on-site WUE (`intensities/facility/README.md`). Run once per facility, into separate directories.

`--frontier /tmp/saving-frontier/saving_frontier.csv` compares each run with the [saving frontier](available-saving.md#saving-frontier) of the same EASY run, and adds:

| Column | Meaning | Unit |
| --- | --- | --- |
| `frontier_saving_pct` | Largest `jobs_saving_pct` that the frontier allows at the delay of the run | % |
| `frontier_fraction_pct` | Part of it that the run saved | % |

Both count delay and saving in the whole hours of the frontier. They are empty if some job was delayed more than the 11 days that the frontier admits. When `moved_context_pct` is above 0 the fraction is approximate, because the frontier keeps the context jobs in place.

The final campaign has [parts](../README.md#final-campaign). Measure each one into its own directory, with the same options, and join the tables before comparing policies:

```sh
awk 'NR == 1 || FNR > 1' /tmp/evaluation-*/runs.csv > /tmp/evaluation.csv
```

### Policies at the same delay

The runs of a policy that differ only in how much delay they allow form a curve. `policy_curves.py` reads that curve at the delay of the runs of another policy, so both are compared at the same cost.

```sh
python analysis/scripts/policy_curves.py /tmp/evaluation/runs.csv /tmp/policy-curves
```

`gaps.csv` has one row per run and reference curve. `gap_pp` is the saving of the run minus that of the curve, in percentage points of `saving_pct`, and it is empty when the delay of the run is outside the curve. Between two runs the curve is a straight line, which is an estimate. Therefore only curves with at least two runs are read. The CCGrid 2027 campaign has a single delay limit for CATS, so there CATS is compared with the other curves but is never a reference.

`exchange_rates.csv` has the saving per hour of delay of each run, on average since EASY (`average_rate_pp_per_h`) and in the last step of its curve (`marginal_rate_pp_per_h`), in percentage points per hour. Close to zero delay the average grows without meaning, so read it next to `awrt_change_h`.

Only curves that differ for one reason are compared: one policy with one setting changed, or two policies with the same forecast and the same decision signal.

### Summary over the windows

`window_summary.py` summarizes any of the tables with one row per window: the median, the quartiles, a confidence interval for the median, and in how many windows the value is above zero.

```sh
python analysis/scripts/window_summary.py /tmp/evaluation/runs.csv /tmp/runs-summary.csv \
  --by config workload signal facility --values awrt_change_h saving_pct bounded_slowdown_ratio

python analysis/scripts/window_summary.py /tmp/policy-curves/gaps.csv /tmp/gaps-summary.csv \
  --by config reference_curve workload signal facility --values gap_pp

python analysis/scripts/window_summary.py /tmp/contention-loss/contention_loss.csv /tmp/loss-summary.csv \
  --by workload signal --values lost_share_pct --pool-countries
```

Each country has its own rows, because a saving in % depends on how much its signal varies. Only a value that is already relative to its window, such as `lost_share_pct`, can pool them. A value that exists in fewer than 3/4 of the windows keeps its counts and gets no median.

### Saving from reading the week

A policy may save only because it leaves the same hours idle in every week, as a clock would. `signal_swap.py` counts the schedule decided in one window with the signal of the other windows of the country, and splits the saving into habit and knowledge of the week.

```sh
python analysis/scripts/signal_swap.py \
  experiments/final-campaign.toml analysis/outputs/final-campaign /tmp/signal-swap
```

It measures one configuration of each policy, chosen before the campaign ran (`CHOSEN_CONFIGS`, or `--configs`). The docstring explains the three tables and the test, with an example.

## Available saving

`available_saving.py` measures how much could be saved in each window by a scheduler that knew every job and the whole signal in advance. [available-saving.md](available-saving.md) says what each step measures and against which baseline.

## CATS and matched-forecast analysis

Recompute metrics using fresh output paths.

```sh
python analysis/scripts/cats.py \
  experiments/experimental-campaigns/cats-carbon/full.toml \
  analysis/outputs/cats-carbon-20261104/full \
  /tmp/cats-metrics.csv

python analysis/scripts/forecast_comparison.py \
  experiments/experimental-campaigns/forecast-cross/full.toml \
  analysis/outputs/forecast-cross-20261104/full \
  /tmp/forecast-comparison
```

The first command writes run metrics. The second writes `metrics.csv` and `contrasts.csv`, using both campaign archives and the original EASY and six-hour head-job schedules.

Generate campaign inputs with `experiments/prepare_cats.py` and `experiments/prepare_forecast_comparison.py`. For simulation reruns, build the scheduler using the patch and build record in each archive's `provenance/` directory. Use a new output directory and place that binary first in PATH. The flake lock selects the original scheduler.
