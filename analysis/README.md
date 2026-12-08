# Analysis

From the repository root, enter `nix develop ./nix`. Run scripts with `python analysis/scripts/<script>.py`.

## Figures

Figures go to `analysis/figures/{png,pdf}/`, replacing previous versions.

| Script | Figure content |
| --- | --- |
| `results.py` | Footprint, service metrics, and alpha sensitivity |
| `opportunity.py` | Delay-only savings bound and Greenfilling |
| `backfill_allowed.py` | When Greenfilling allows backfilling |
| `policy_comparison.py` | Carbon saving, area-weighted response time, shifted-job intensity, horizon sensitivity, and results by workload. Prints EASY emissions and median savings in kg by grid country |
| `oracle.py` | Shared policy figures plus delay by job class |
| `queue_gain_loss.py` | Gain from jobs that ran cleaner and loss from jobs that ran dirtier, for job shifting and CATS, and by job size |
| `held_jobs.py` | Savings from jobs delayed on purpose and all other jobs, for job shifting and CATS |
| `held_walltime.py` | Expected, real, and best possible saving of delayed jobs by share of requested time used |
| `delay_cost.py` | Who pays the response-time cost of job shifting (EASY-CR) and CATS: AWRT change split into chosen delays, the rest of the delayed jobs' change, and all other jobs, by workload |
| `swing.py` | Savings versus daily intensity variation |

On the `paper-ccgrid27` branch, figures use the CCGrid 2027 names (EASY-CB for Greenfilling, EASY-CR for job shifting), the FreeSerif font to match the paper's Times, carry no figure title, and are sized for the IEEE two-column page. The data keep the old names.

Use `--output-dir PATH` for another destination and `--data-dir PATH` to export per-case CSVs to a new directory.

To compute offline shifting, use a new output directory, then render the shared comparison from its CSV.

```sh
python analysis/scripts/offline_shifting.py --output-dir /tmp/offline-shifting
python analysis/scripts/offline_shifting.py --output-dir /tmp/offline-shifting --figure-dir analysis/figures
```

## Inputs and accounting

Simulation archives live in `analysis/outputs/` and are excluded from Git. Oracle analysis reads both `green-window-scheduling/` and `green-window-scheduling-resume/`. `held_jobs.py`, `held_walltime.py`, and `queue_gain_loss.py` compare job shifting and CATS at the 6 h limit with known future intensity, through `delayed_jobs.py`. They read the job-shifting decision logs in `green-window-scheduling-debug-6h/` and the CATS admissions in `forecast-cross-20261104/full/cats_known_future_*`. The 24 h decision logs of `experiments/green-window-scheduling-debug.toml` are no longer read by any figure. They are kept only on `ime`, in `~/greenfilling/experimental-artifacts-gws-debug-20261103/`. `swing.py` reads `offline-shifting/results.csv`, or a file selected with `--offline-results PATH`.

Footprints include idle nodes and context jobs over 37 days for original campaigns, 35 for alpha sensitivity, and 70 for resampled campaigns. Service metrics exclude context jobs.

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

## CCGrid 2027 campaign

The paper's results come from `experiments/ccgrid27.toml`: 12 configurations on the three workloads in `workloads/ccgrid27/` and 36 intensity windows, 1,296 runs. Its outputs go in `analysis/outputs/ccgrid27/`, each run with `out_jobs.csv`, plus `decisions.txt` for EASY-CR and `admissions.tsv` for CATS, extracted from the scheduler logs. The `ccgrid27_*` scripts read only this campaign and write to `analysis/outputs/ccgrid27-analysis/`, refusing to overwrite. Run them in this order:

| Script | Output |
| --- | --- |
| `ccgrid27_metrics.py` | `easy.csv`, `pairs.csv` (saving at both idle powers, AWRT change, intensity of moved jobs) and `offline.csv` (offline shifting and delay-only bound at 3, 6, 12 and 24 h) |
| `ccgrid27_delays.py` | `held.csv`, `delay_cost.csv` and `runtime.csv` for EASY-CR and CATS at 6 h with both forecasts |
| `ccgrid27_backfill.py` | `backfill.csv`, when EASY-CB at alpha 0.5 allows backfilling, reconstructed |
| `ccgrid27_plots.py` | The paper's figures, `ccgrid27_*` in `analysis/figures/{pdf,png}/` or `--output-dir`, and `runtime_shares.csv` |
| `ccgrid27_numbers.py` | `numbers.txt`, every number the paper quotes |

Five later scripts read the same outputs offline, with no new simulations. All but `ccgrid27_swing.py` take the testbed root and an output directory, and the three that write tables refuse an existing one. `ccgrid27_swing.py` runs from the testbed root and prints its tables.

| Script | Output |
| --- | --- |
| `ccgrid27_absolute_heatmap.py` | The paper's heatmap of median savings per machine and country at 6 h |
| `ccgrid27_swing.py` | Savings by third of windows ranked by mean daily swing, and the AWRT split |
| `ccgrid27_whatif.py` | `whatif.csv`: offline shifting with more nodes, both offline baselines with the previous-day forecast, and the suspend-and-resume bound |
| `ccgrid27_ccs.py` | Window traces rebuilt with the `non_ccs` factors of `intensities/validation/factors.csv`, `windows.csv`, and `ccs.csv` with both offline baselines and the EASY-CR and CATS savings rescored under each factor profile |
| `ccgrid27_drain.py` | `drain.csv`: savings with the accounting ending at each pair's last completion, at both idle powers |

`ccgrid27_data.py` holds the shared loading and accounting. The unrelated-window control scores a run on the next window of the same country in date order, the last followed by the first. Idle sensitivity accounts the same schedules with idle power at a third of busy power.
