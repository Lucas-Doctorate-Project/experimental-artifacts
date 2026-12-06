# Workloads and platforms

Batsim workloads and SimGrid platforms built from production cluster traces. Each trace gets its own notebook implementing the same pipeline. The Mustang pipeline lives in [mustang.ipynb](notebooks/mustang.ipynb) and writes JSON files to `original/` and platform XML files to `platforms/`.

## Directory guide

| Directory | Contents |
| --- | --- |
| `original/` | Four Batsim workloads used by the earlier campaigns, starting at Monday 00:00 UTC |
| `ccgrid27/` | Three workloads for the CCGrid 2027 campaign, starting at Monday 00:00 LANL time, built by [ccgrid27_extracts.py](ccgrid27_extracts.py) |
| `platforms/` | Mustang and Trinity SimGrid XML files |
| `resampled/` | Two selected resamples and their export records |
| `sources/` | Original trace CSVs; excluded from Git |
| `notebooks/` | Mustang and Trinity conversion notebooks |
| `resampling/` | Resampling notebook, helper, saved collection, and calibration figures |

The JSON, XML, CSV, and selected export files were moved without changing their contents. Generation notebooks find these paths from the repository root. Running a conversion notebook can regenerate inputs; the analysis scripts only read them.

## Datasets

| Dataset | Settings | Main Batsim-conversion caveats |
|---|---|---|
| Mustang | LANL capacity cluster, 1600 homogeneous nodes (24 cores each). 61 months (2011-2016), 2.1M jobs, 565 users. | Done in [mustang.ipynb](notebooks/mustang.ipynb). Invalid node counts, TIMEOUT jobs overran their walltime, 365-day default walltimes. All handled by hygiene and clipping. |
| Trinity | LANL capability machine (Cray XC40), 9408 homogeneous nodes (32 cores each). About 3 months (Feb-Apr 2016), 25k jobs. | First implementation in [trinity.ipynb](notebooks/trinity.ipynb). Same formatted schema as Mustang, but the trace is short and leaves few 4-week candidate windows. Covers the pre-production open-science period, so the job mix is not steady production. Failed jobs have empty `start_time`. |

## Extract selection

The goal is to replay 4-week windows in Batsim to evaluate environmental-aware scheduling (carbon and water intensity signals) against an EASY backfilling baseline. The windows must span multiple weeks because intensity signals vary on diurnal and weather timescales, and they must exercise both a relaxed and a saturated regime.

Candidate windows cover the whole trace, anchored at Monday 00:00 UTC and slid by 1 week, so the weekly phase is identical across extracts. Each window is described by metrics normalized by machine size: mean and standard deviation of node utilization, fraction of saturated hours (>= 95% capacity), fraction and longest streak of low-utilization hours (< 20%), normalized queue depth, top-user share, node-seconds share of wide jobs (>= 10% of the machine), and the share of narrow short jobs that EASY can backfill.

Feasibility constraints shared by both regimes exclude pathological periods (ramp-up, drains, single-user bursts):

- `frac_low <= 0.05` and `max_low_streak_h <= 6`
- `top_user_share <= 0.5`
- `wide_ns_share >= 0.2` and `frac_bf_candidates >= 0.3`, so backfilling has a real effect

Two extracts are then selected, one per regime:

- **slack**: busy but not saturated (`0.5 <= mean_util <= 0.9`, `frac_saturated <= 0.3`). Ranked by `z(std_util) + z(mean_queue_norm)`. The friendly regime for time-shifting jobs.
- **stress**: heavily saturated (`mean_util <= 0.95`, `0.3 < frac_saturated <= 0.5`). Ranked by `z(frac_saturated) + z(mean_queue_norm)`. The regime where disabling backfilling has real consequences.

## Workload generation

Each job gets its own `parallel_homogeneous` profile with `cpu = runtime * node_speed` and `com = 0` (network not modelled). Walltimes come from the trace's `wallclock_limit`, clipped so that `runtime <= walltime` always holds, since walltime violations are not modelled. EASY needs these estimates to build its reservations.

The simulation starts with an empty machine, so warm-up jobs reconstruct the system state at the extract start `T0`. Jobs running at `T0` are submitted at `t = 0` with their remaining runtime and walltime, ordered by original start time. Jobs queued at `T0` are submitted at `t = 0` with their full runtime, ordered by original submit time. The steady state begins when the first replay job (submitted inside the 4-week window) arrives. Evaluation metrics should be computed on the steady state only.

### CCGrid 2027 extracts

[ccgrid27_extracts.py](ccgrid27_extracts.py) rebuilds three of the four extracts, `mustang-slack`, `mustang-stress` and `trinity` (the notebooks' `trinity_slack`), with three changes. `trinity_stress` failed its own stress criterion and shared three weeks with `trinity_slack`, so it is dropped.

- Each extract starts at Monday 00:00 America/Denver, the local time at LANL, because the intensity windows start at Monday 00:00 local time in their own zone. The notebooks started at Monday 00:00 UTC, which put the LANL working day six or seven hours later on the grid's clock.
- Batsched orders jobs submitted at the same time by comparing their IDs as text. The notebooks' IDs put every `ctx_queued` job ahead of every `ctx_run` job, and `ctx_queued10` ahead of `ctx_queued2`, so jobs running at the extract start could wait behind queued ones. The new IDs (`ctx_1run_0001`, `ctx_2queued_0001`, `job_00001`) sort in the intended order.
- Context jobs carry `"deferrable": false`. Batsched's environmental policies (CATS, green window scheduling, Greenfilling) then never delay them on purpose, because they rebuild the machine state at `T0` and are not part of the measured work. Replay jobs omit the field and are deferrable.

Before writing, the script rebuilds the notebooks' UTC files and requires them to match `original/`. `extracts.csv` lists each extract's start, job counts and use. `--limits` writes `requested_times.csv`, with each job's requested-time limit in the trace, its run time, and `raised` where the run time exceeds the limit and the workload raised the requested time to it. It rebuilds the workloads and requires them to match the files. The campaign that runs them is `experiments/ccgrid27.toml`, made by `experiments/prepare_ccgrid27.py`.

### User-resampled Mustang traces

The [resampling workflow](resampling/README.md) contains the Mustang user-resampling notebook, helper, saved collection, and calibration figures. It samples complete user subtraces while preserving submission times and job attributes. The canonical context jobs are reused.

The notebook loads the saved collection by default. Generation and export are disabled until explicitly enabled. Selected exports remain under `resampled/<workload ID>/`. The experimental campaign is configured under `experiments/`; its results are in `analysis/outputs/`.

Resampling changes both job composition and offered load. The slack and stress labels refer to the original source windows and do not establish that the resampled runs have the same load regime.

## Platform generation

`mustang.xml` is a homogeneous SimGrid platform modelled after Mustang. Hosts are full nodes (no `core` attribute) computing at full-node speed. Power states use the SimGrid `wattage_per_state` format `idle:epsilon:all_cores`.

## References

- Mustang and Trinity: Amvrosiadis et al., *On the Diversity of Cluster Workloads and its Impact on Research Results*, USENIX ATC 2018. <https://www.usenix.org/conference/atc18/presentation/amvrosiadis>
