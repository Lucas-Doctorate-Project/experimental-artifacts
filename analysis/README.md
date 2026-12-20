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

## Shared capacity ablation

`ceiling/capacity_ablation.py` measures the savings lost to the shared machine constraint.
It reads existing Mustang EASY schedules and grid signals. It does not launch simulations.
For the 36 windows, run from the repository root with a new destination directory.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analysis/ceiling/capacity_ablation.py \
  experiments/victor-masters-final.toml analysis/outputs/victor-masters-final \
  analysis/outputs/ablation-h6-b1 --workers 2
python -m unittest discover -s analysis/ceiling -v
```

Each replay job keeps its work in node-seconds and its maximum width. Both LPs can split
work across hours. The default `--edge cut` bounds each job's area by its width times the
seconds of overlap with its allowed interval. The interval ends H hours after the EASY
finish (`--max-lateness-h 6`). It starts at submission (`release=submit`) or at the
job's EASY start (`release=easy`, no advance relative to EASY). Both use the same
EASY reference. The second LP alone limits the total in each hour to the machine's
node-seconds left after the fixed context jobs. This is an hourly relaxation, so jobs
can still compete for the same minutes within an hour.

`--budget-h 1` limits the shift of the replay work's hourly center of mass, using
slot midpoints and EASY's actual overlaps. This budget permits advances to offset
delays under `submit`. It does not bound the completion time of a fluid job. Use
`--no-budget` for the zero-price optimum with only individual deadlines.
`--edge whole` admits entire touched hours as in the original T3, including time before
the lower endpoint. Use `--pilot --edge both` for both conventions on the middle date
of each zone and season, or repeat `--trace DE_2019-02-04` with other names to select windows.

By default the script verifies that all selected EASY exports agree within each
workload before sharing constraints across signals. It checks the work and context
against the campaign inputs. If only one previously verified reference per workload is
available, use `--reuse-easy DE_2019-02-04` with an outputs directory containing that
window's two EASY runs under their campaign names. This option does not check other
exports. It still evaluates all selected signals. The final individual deadline must
fit the 37-day accounting horizon.

- `paired.csv` has one row per window, workload, signal, release and edge convention.
  `at_easy` is the replay work's mean hourly grid intensity. `inf_pct` and `cap_pct`
  are savings relative to that reference, without and with the shared constraint.
  `loss_pp` is their difference in percentage points. `loss_pct` is 100 times the
  difference divided by `inf_pct`, blank for `inf_pct` at or below 0.000001%.
  `weeks_pp`, `days_pp` and `intraday_pp` split the difference using the two
  optimal profiles and `footprint_scales.py`. The split and the two delays in
  hours can vary across tied optima. `gap_inf_pp` and `gap_cap_pp` report absolute
  primal-dual discrepancies in percentage points.
- `summary.csv` gives medians by zone and across all selected windows (`zone=all`),
  with loss quartiles. `n_relative` counts defined fractions among `windows` and
  `below_half` counts those below 50%. All differences and ratios precede aggregation.
- `manifest.json` records settings, library versions and hashes of the code, signals
  and reference schedules. The schedule digest includes the job ID, width, submission,
  request, start, runtime and finish, sorted by ID with times to six decimals.

## Evaluation metrics

`evaluation_metrics.py` compares every policy run of a campaign with the EASY run of its workload and window, and the policies with each other at equal delay. It reads the campaign TOML, the `runs.csv` its prepare script writes to `experiments/options/<campaign>/`, and the run outputs. Use a new output directory. `--increment CAMPAIGN OUTPUTS`, repeatable, adds the runs of a campaign written as an increment of this one (`write_campaign_files` with `base` in `experiments/prepare_victor_masters_final.py`, such as `victor-masters-final-m1-past-sigma`): they are paired with this campaign's EASY runs and compared with all its curves.

Footprints are those of the grid, as the campaigns simulated them. With `--facility dry`, `continuous` or `economizer` they are those of the facility, per kWh of IT energy with the country's PUE and on-site WUE (`helpers.load_signals`, `intensities/facility/README.md`), and the fraction of T3 uses T3's curve of the same facility. Run once per facility, into separate directories. Both tables name the facility. A constant PUE leaves savings in % as on the grid, a constant WUE (`continuous`) dilutes water savings by the on-site share, and only the economizer's WUE varies in time.

```sh
python analysis/scripts/evaluation_metrics.py \
  experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/evaluation \
  --ceiling analysis/ceiling/t3_capacity.csv
```

`runs.csv` has one row per policy run and footprint signal (carbon, water): ΔWRT and its held and queue parts (CATS and EASY-CR, from the decisions they write to `batsched.log`; EASY-CR needs `green_window_scheduling_debug`), the share of the replay area with more than 6, 12 and 24 h of extra response time, bounded slowdown, the footprint saving over 37 days in total, by time scale (weeks, days, intraday) and the part that came from moving context jobs (`context_saving_pct`, so `saving_pct - context_saving_pct` is the replay jobs' saving), the average and marginal exchange rates, the share of the context jobs' area the run started at another time than EASY (`context_moved_area_share`), and, with `--ceiling`, the fraction of T3 captured at the run's own ΔWRT. `comparisons.csv` has one row per run and other policy curve of the same case and signal, with the gap to that curve at the run's ΔWRT. A curve joins the runs of one policy, forecast and score idle power across delay limits or smoothing factors. With `--offline`, every case also gets the curve `offline`, one run per budget of 3, 6, 12 and 24 h (its `delay_limit_h`): the EASY schedule with its replay jobs moved after the fact, with their real runtimes, into cleaner free capacity (`offline_shifting.shift_jobs`), each by at most the budget and context jobs fixed. It is a clairvoyant reference, optimized on the signal and facility measured, so carbon and water rows come from different schedules, and it has no decision log (held and queue are empty). It is compared and aggregated like any policy curve. It is slow, so leave it out unless needed. Exchange rates are empty for runs that cost no delay, and grow without meaning near zero ΔWRT, so read them next to it. The T3 table must come from the same EASY runs, `python analysis/ceiling/capacity_results.py experiments/ccgrid27.toml analysis/outputs/ccgrid27`. T3 keeps context jobs where EASY ran them, so read the fraction of T3 as approximate where `context_moved_area_share` is above 0. `python analysis/ceiling/ladder_results.py experiments/ccgrid27.toml` writes T0 to T2 for the same workloads. `delay_metrics.py`, `footprint_scales.py` and `frontier_metrics.py` define each metric.

`window_aggregates.py` summarizes those tables over the windows of each workload, zone, signal and facility, never pooling zones. Give it the same T3 table, which it checks against `runs.csv`.

```sh
python analysis/scripts/window_aggregates.py /tmp/evaluation /tmp/aggregates \
  --ceiling analysis/ceiling/t3_capacity.csv
```

Each row has the windows with a row and the `n` where the value is defined, the median and quartiles over those `n`, the order-statistic 95% interval of the median (the 3rd and 10th of 12 values, empty under 6) and how many windows are above 0. Values are paired within a window before summarizing. `points.csv` has every metric of `runs.csv` per run setting of each curve, plus `bounded_slowdown_ratio`, the run's bounded slowdown over its EASY run's, so the exchange rates and that ratio are medians of each window's value. `points.csv` and `curves.csv` mark with `moves_context` the curves and settings whose runs moved context jobs in some window, where the fraction of T3 is approximate. `gaps.csv` has the gap to each other curve at the run's ΔWRT, and its `positive` column counts the windows the run wins, out of `n`. Like `curves.csv`, it gives no statistics where fewer than 3/4 of the windows define the gap. `curves.csv` reads every curve, and T3, at ΔWRT of 1, 2, 4, 8 and 16 h in each window, without extrapolating, and gives no statistics where fewer than 3/4 of the windows reach that ΔWRT. A run setting is its delay limit or smoothing factor. The script refuses two runs of one curve and setting in a window.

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
