"""When EASY-CB allows backfilling, reconstructed from the schedules of the CCGrid 2027 campaign.

python analysis/scripts/ccgrid27_backfill.py

Batsched does not log EASY-CB's permission, so it is estimated from each run's
submission and completion times with one moving-average update per distinct
timestamp. Writes analysis/outputs/ccgrid27-analysis/backfill.csv.
"""

import pandas as pd

from backfill_allowed import allowed_shares
from ccgrid27_data import RESULTS, load, runs, signal

CONFIG = "easy-cb_a050"


def main() -> None:
    path = RESULTS / "backfill.csv"
    if path.exists():
        raise FileExistsError(path)
    table = runs()
    rows = []
    for run in table.loc[table.config == CONFIG].to_dict("records"):
        shares = allowed_shares(load(run["name"]), signal(run["environmental_trace"]), run["options"]["smoothing_factor"])
        rows.append(shares.assign(workload=run["workload"], trace=run["trace"]))
    shares = pd.concat(rows, ignore_index=True)
    if shares.trace.nunique() != 36 or shares.workload.nunique() != 3:
        raise ValueError("expected 36 windows on 3 workloads")
    shares.to_csv(path, index=False)
    print(shares.pivot_table(index="workload", columns="category", values="open_share_pct", aggfunc="median").round(1).to_string())


if __name__ == "__main__":
    main()
