# Available saving

The available saving is the largest footprint reduction that some schedule could reach, for a given workload, signal, slack and machine. It knows every job and the whole signal in advance, which no policy does. It is a reference for the policies, not a target.

It is an offline analysis, separate from the campaigns, and it is measured in steps. Each step adds one thing that the step before left out.

| Step | What it measures | Baseline | Table |
| --- | --- | --- | --- |
| Isolated job | What the signal offers to one job of a given length | The same job, started at its arrival | `isolated_job.csv` |
| Workload without contention | The same, for the lengths and arrivals of a workload | The same jobs, all started at submission | `workload.csv` |

In both steps each job is alone on the machine and may wait up to 6, 12 or 24 h (`slack_h`), without a pause (`deferrable`) or with free pauses (`interruptible`). Among our policies, only EASY-CP pauses jobs. The saving of the others must be compared with the `deferrable` rows.

Every percentage (`jobs_saving_pct`) is over the footprint of the jobs alone. Idle nodes stay out of it, because they draw the same power with or without the shift.

```sh
python analysis/scripts/available_saving.py experiments/ccgrid27.toml /tmp/available-saving
```

The command needs no simulation output. It takes less than a minute for the 36 windows, and stops if the output directory exists.
