# Experimental artifacts

Batsim experiments comparing Greenfilling with EASY backfilling.

```text
analysis/
  outputs/
    original/                         # 432 simulation runs
    resampled/                        # 216 simulation runs
    alpha-sensitivity/                # 168 simulation runs
    green-window-scheduling/          # 608 of the 864 oracle runs
    green-window-scheduling-resume/   # the remaining 256 oracle runs
    green-window-scheduling-debug-6h/ # 144 carbon oracle runs at 6 h with decision logs
    offline-shifting/                 # results of analysis/scripts/offline_shifting.py
    ccgrid27/                         # 1,296 runs of experiments/ccgrid27.toml
  figures/
    pdf/                  # PDF figures
    png/                  # PNG figures
  fonts/                  # existing results-figure font
  scripts/
    results.py            # footprint, service metrics and alpha sensitivity
    results_metrics.py    # paired comparisons
    results_plots.py      # results figures
    opportunity.py        # available saving versus Greenfilling
    backfill_allowed.py   # when Greenfilling allows backfilling
    oracle.py             # Greenfilling compared with the green-window oracle
    offline_shifting.py   # EASY jobs moved into cleaner free capacity
    queue_gain_loss.py    # job shifting and CATS saving split into jobs run cleaner and dirtier
    held_jobs.py          # job shifting and CATS saving split into delayed jobs and the rest
    held_walltime.py      # saving of delayed jobs by share of requested time used
    delayed_jobs.py       # jobs each policy delayed on purpose, at 6 h
    helpers.py            # shared numerical calculations
experiments/
  main.go                 # simulation runner
  original.toml
  resampled.toml
  alpha-sensitivity.toml
  green-window-scheduling.toml
  green-window-scheduling-resume.toml
  green-window-scheduling-debug.toml  # the 24 h oracle runs again, with decision logs
  green-window-scheduling-debug-6h.toml  # the 6 h carbon oracle runs again, with decision logs
  displacement-modes-6h.toml  # those runs in Victor Lima's displacement modes easy and score, θ = 0
  ccgrid27.toml           # CCGrid 2027: 3 local-time workloads x 36 windows x 12 configurations
  ccgrid27-pilot.toml     # its 36 runs on one window
  prepare_final_campaign.py  # the final campaign of Victor Lima's thesis, generated and not committed
  options/
workloads/                # workload inputs, platforms and preparation
intensities/              # intensity inputs and preparation
nix/                      # simulation and notebook environment
```

## Analyze results

See the [analysis README](analysis/README.md) for results and figures.

## Run simulations

From the repository root:

```sh
nix develop ./nix
cd experiments
go run . --campaign original.toml --out-dir ../analysis/outputs/original-rerun
```

Choose `resampled.toml` or `alpha-sensitivity.toml` for the other inputs. Paths inside TOML and scheduler option files are relative to `experiments/`. Use `--concurrency 4` to control simultaneous runs and `--timeout 30s` for the grace period after one simulator process exits. The runner requires a new output directory, writes one directory per run, and exits unsuccessfully if a simulation fails.

### Final campaign

The campaign has parts, so that one can run while another waits for a decision. The options are generated, not committed, one part at a time:

```sh
python experiments/prepare_final_campaign.py final-campaign
```

It writes `experiments/final-campaign.toml`, its pilot with one window of each study, and `experiments/options/final-campaign/`. Its function `list_configs` has the configurations, and the constants at the top have their values. Every study has its own EASY runs, so each part is measured alone.

| Part | Study | Workloads | Windows | Configurations | Runs |
| --- | --- | ---: | ---: | ---: | ---: |
| `final-campaign` | Every policy on the busy machine, without a delay price | 2 | 36 | 89 | 6,408 |
| | EASY-CR and EASY-CC on the [lighter workloads](workloads/README.md#lighter-mustang-workloads) | 13 | 12 | 19 | 2,964 |
| `final-campaign-delay-price` | EASY-CR with a delay price on the busy machine | 2 | 36 | 25 | 1,800 |
| `final-campaign-easy-cc-ahead` | EASY-CC planning ahead on the lighter workloads | 13 | 12 | 10 | 1,560 |
| `final-campaign-lighter-signals` | CATS and EASY-CB on the lighter workloads, and the four policies there on water and on the joint signal | 13 | 12 | 32 | 4,992 |

### Batsched revision of each campaign

| Campaign | Batsched |
| --- | --- |
| `ccgrid27` | `3d61d14`, the revision in `nix/flake.lock` |
| `final-campaign` | one with `include_queue_delay`, `plan_ahead` and `backfill_reference`, not in `nix/flake.lock` yet |

An older Batsched ignores options that it does not know, so it would run the final campaign with the wrong policies and no error. Choose the revision explicitly:

```sh
nix develop ./nix --override-input batsched github:Lucas-Doctorate-Project/batsched/<revision>
```

### Intensities of each campaign

The carbon and water intensities changed in December 2026, for the final campaign of Victor Lima's thesis. [intensities](intensities/README.md#intensity-factors) says how. The older campaigns, `ccgrid27` included, ran on the previous ones, and nothing warns when their results are read with the new ones. To run or analyze an older campaign, first restore the intensities of the tag `ccgrid27-signals`:

```sh
git checkout ccgrid27-signals -- intensities
```

### Podman

On a host with Podman, run from the repository root:

```sh
./run.sh experiments/original.toml --out-dir ../analysis/outputs/original-rerun
```

For a campaign that needs [another Batsched](#batsched-revision-of-each-campaign), set `BATSCHED_REVISION`:

```sh
BATSCHED_REVISION=<revision> ./run.sh experiments/final-campaign.toml
```

The container runs detached; the script prints commands to follow logs or stop it. To copy results from another host, use ordinary `rsync` or `scp`; analysis only needs each run's `out_jobs.csv` and the input traces and platform files.

Workload preparation is documented in [workloads](workloads/README.md); intensity preparation is documented in [intensities](intensities/README.md).

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite this repository. Code uses the [Apache License 2.0](LICENSE); third-party data retain their source terms.
