# Available saving

The available saving is the largest footprint reduction that some schedule could reach, for a given workload, signal, slack and machine. It knows every job and the whole signal in advance, which no policy does. It is a reference for the policies, not a target.

It is an offline analysis, separate from the campaigns, and it is measured in steps. Each step adds one thing that the step before left out.

| Step | What it measures | Baseline | Table |
| --- | --- | --- | --- |
| Isolated job | What the signal offers to one job of a given length | The same job, started at its arrival | `isolated_job.csv` |
| Workload without contention | The same, for the lengths and arrivals of a workload | The same jobs, all started at submission | `workload.csv` |
| Saving frontier | What is left for each average delay, when the jobs share the nodes | The EASY schedule of the same jobs | `saving_frontier.csv` |
| Loss to contention | How much of the saving the lack of nodes takes away | The EASY schedule of the same jobs, with and without contention | `contention_loss.csv` |
| Joint share | How much of the carbon and of the water saving one schedule keeps | Submission without pauses, EASY with them | `joint_saving.csv` |

The baselines differ, so a value of one step must not be subtracted from a value of another. The loss to contention solves both of its sides against the same EASY schedule, and only there can the two savings be subtracted.

Every percentage (`jobs_saving_pct`) is over the footprint of the jobs alone. Idle nodes stay out of it, because they draw the same power with or without the shift.

## Without contention

In the first two steps each job is alone on the machine and may wait up to 6, 12 or 24 h (`slack_h`), without a pause (`deferrable`) or with free pauses (`interruptible`). Among our policies, only EASY-CP pauses jobs. The saving of the others must be compared with the `deferrable` rows.

```sh
python analysis/scripts/available_saving.py experiments/ccgrid27.toml /tmp/available-saving
```

The command needs no simulation output. It takes less than a minute for the 36 windows, and stops if the output directory exists.

## Saving frontier

A linear program (`capacity_lp.py`) spreads the jobs of an EASY run over the cleanest hours of the machine. Several prices per hour of delay give several points, and together they draw the largest saving for each average delay.

```sh
python analysis/scripts/saving_frontier.py \
  experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/saving-frontier --workers 2
```

It reads the EASY run of each Mustang workload in each window. Each worker takes up to 3.4 GB of memory. The command stops before solving anything if the output directory exists.

The frontier rests on four assumptions, and a value read from it should state them:

- **Whole hours.** Each hour has its mean intensity, and work counts at the center of its hour. A policy can also save by moving a job inside an hour, which the frontier does not see. It is the best of this hourly model and not a bound on every schedule. `HourlyModelTest`, in `test_capacity_lp.py`, has an example.
- **Eleven days.** A job may finish up to 264 h after its EASY finish. A schedule that delays some job more than this could save more.
- **Freedoms that policies do not have.** The program knows the whole signal, pauses jobs and runs them on fewer nodes for longer. Among our policies, only EASY-CP pauses jobs, and none changes their nodes.
- **Context jobs stay.** They keep the start they have under EASY.

## Loss to contention

The same linear program runs twice for each EASY run, without and with the limit of nodes. Nothing else changes, so the difference is what contention takes away.

```sh
python analysis/scripts/contention_loss.py \
  experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/contention-loss
```

Here a job runs between its EASY start and 6 h after its EASY finish (`--slack-h`). Counting from the EASY start keeps the time in the queue from becoming slack. The LPs are much smaller than those of the frontier and take seconds.

Both savings allow pauses, so they are above what a policy without pauses could reach. `--workloads` measures other workloads of the campaign.

## Aggregate saving

`aggregate_saving.py` computes the same savings again without looking at the jobs, from the total work that the machine may do in each hour. By construction it is never below the savings above, so it checks both tables and fails if some value is wrong. When the two are close, the saving is a property of the machine and its queue, and not of which jobs are in it.

```sh
python analysis/scripts/aggregate_saving.py \
  experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/aggregate-saving \
  --contention-loss /tmp/contention-loss/contention_loss.csv \
  --frontier /tmp/saving-frontier/saving_frontier.csv
```

It takes less than a second per EASY run. It is a second reference, and the fraction of the frontier still uses `saving_frontier.csv`.

## Carbon and water in the same schedule

The best schedule for carbon is not the best one for water. The joint share is the largest fraction of both available savings that a single schedule keeps. Two unrelated signals would give about 71%.

```sh
python analysis/scripts/joint_saving_tables.py experiments/ccgrid27.toml /tmp/joint-saving \
  --outputs analysis/outputs/ccgrid27
```

Without `--outputs` it needs no simulation output, takes seconds and writes only the rows without pauses. A share must always come with the savings it is a share of. When nodes are scarce the share can stay high while both savings fall.

`tradeoff.csv` has the carbon and the water saving for each weight between the two, to draw the curve of a window.

## One more node

`extra_node.py` asks whether buying a node to open room in the clean hours would avoid more carbon than the node emits by standing idle. It compares the aggregate saving with and without one more node, for three average delays and two idle powers.

```sh
python analysis/scripts/extra_node.py \
  experiments/ccgrid27.toml analysis/outputs/ccgrid27 /tmp/extra-node
```

The emissions of making the node are not included. `break_even_idle_w` is the idle power above which the node never pays off.
