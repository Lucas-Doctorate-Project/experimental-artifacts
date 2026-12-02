"""Who pays the response-time cost of EASY-CR and CATS, at the 6 h limit with known future intensity.

Splits each pair's AWRT change into the deliberate delay of the jobs delayed on
purpose, the rest of their change, and the change of all other replay jobs. All
parts are area-weighted like AWRT and add up to its change. Prints medians by
workload, in percent of the EASY AWRT. Example: python analysis/scripts/delay_cost.py.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from delayed_jobs import delayed_on_purpose, load_pair, policy_tasks

WORKERS = 8


def split_cost(task: dict) -> dict:
    _, easy, policy = load_pair(task)
    replay = ~easy.is_context.to_numpy()
    area = (easy.execution_time * easy.requested_number_of_resources).to_numpy()[replay]
    ids = easy.job_id.to_numpy()[replay]
    change = ((policy.finish_time - easy.finish_time).to_numpy())[replay]
    delayed = delayed_on_purpose(task)
    key = pd.Index(ids).str.split("!").str[-1]
    is_delayed = key.isin(delayed.index)
    own = np.zeros(len(ids))
    own[is_delayed] = (delayed.begin - delayed.decided).reindex(key[is_delayed]).to_numpy()
    easy_awrt = np.average((easy.finish_time - easy.submission_time).to_numpy()[replay], weights=area)
    scale = 100 / (area.sum() * easy_awrt)
    total = (area * change).sum() * scale
    parts = {
        "deliberate_delay_pct": (area * own).sum() * scale,
        "delayed_rest_pct": (area * (change - own))[is_delayed].sum() * scale,
        "others_pct": (area * change)[~is_delayed].sum() * scale,
    }
    if abs(sum(parts.values()) - total) > 1e-9:
        raise ValueError(f"{task['name']}: parts do not add up to the AWRT change")
    return {"policy": task["policy"], "workload": task["workload"], "trace": task["trace"],
            "awrt_change_pct": total, "easy_mean_wait_h": float(np.mean((easy.starting_time - easy.submission_time).to_numpy()[replay])) / 3600, **parts}


def main() -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = pd.DataFrame(pool.map(split_cost, policy_tasks()))
    columns = ["awrt_change_pct", "deliberate_delay_pct", "delayed_rest_pct", "others_pct", "easy_mean_wait_h"]
    print("Medians over 36 windows, in % of the EASY AWRT (EASY mean wait in hours):")
    print(rows.groupby(["policy", "workload"])[columns].median().round(2).to_string())


if __name__ == "__main__":
    main()
