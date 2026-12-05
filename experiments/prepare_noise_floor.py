"""Prepare the noise-floor campaign: EASY on copies of the Mustang workloads with slightly moved submissions.

Tiny changes to a workload can move scheduling metrics a lot (Tsafrir and
Feitelson, IPDPS 2006). To tell which differences between a policy and EASY are
larger than that noise, this campaign runs EASY on COPIES perturbed copies of each
Mustang workload of workloads/ccgrid27/, plus the unperturbed workload as the
reference. In each copy, every replay job's submission moves by a whole number of
seconds drawn uniformly from [-MAX_JITTER_S, MAX_JITTER_S]. Context jobs, the
initial backlog, keep their submission.

EASY ignores the intensity signal, so its schedule is the same in every window:
one window per run suffices, and footprints are rescored offline over the 36
windows. The analysis compares each copy with the reference
(delay_metrics.compute_noise_floor).

Writes noise-floor.toml, options/noise-floor/runs.csv and the copies in
workloads/noise-floor/, which Git ignores because this script regenerates them
from the seeds. Run from any directory.
"""

import csv
import json
import random
from pathlib import Path

from prepare_cats import EXPERIMENTS
from prepare_ccgrid27 import PILOT_WINDOW, write_campaign

NAME = "noise-floor"
WORKLOADS = ("mustang-slack", "mustang-stress")
# With 20 copies the 95th percentile is almost exactly the second largest change.
COPIES = 20
# Reorders jobs inside submission bursts, yet stays ~1% of a 900 s signal step.
MAX_JITTER_S = 10
SOURCE_DIR = EXPERIMENTS.parent / "workloads" / "ccgrid27"
COPIES_DIR = EXPERIMENTS.parent / "workloads" / NAME
OPTIONS = Path("options") / NAME
TRACE = f"../intensities/traces/{PILOT_WINDOW}.csv"


def jitter_submissions(workload: dict, seed: int, max_jitter_s: int) -> dict:
    """A copy of a Batsim workload with each replay job's submission moved by up to max_jitter_s seconds.

    The shift is a whole number of seconds drawn uniformly from
    [-max_jitter_s, max_jitter_s] with the given seed, and never takes a
    submission below 0. Context jobs ("ctx_" IDs) keep theirs. The jobs stay
    sorted by submission; the sort is stable, so equal submissions keep their order.
    """
    draw = random.Random(seed)
    jobs = []
    for job in workload["jobs"]:
        moved = dict(job)
        if not job["id"].startswith("ctx_"):
            moved["subtime"] = max(0.0, job["subtime"] + draw.randint(-max_jitter_s, max_jitter_s))
        jobs.append(moved)
    jobs.sort(key=lambda job: job["subtime"])
    return workload | {"jobs": jobs}


def write_perturbed_copy(workload_name: str, seed: int) -> Path:
    """Write one perturbed copy of a ccgrid27 workload and return its path relative to experiments/."""
    source = json.loads((SOURCE_DIR / f"{workload_name}.json").read_text())
    path = COPIES_DIR / f"{workload_name}_seed{seed:02d}.json"
    path.write_text(json.dumps(jitter_submissions(source, seed, MAX_JITTER_S)))
    return Path("..") / path.relative_to(EXPERIMENTS.parent)


def make_run(name: str, workload_path: str) -> dict:
    """One EASY run of the campaign on the Mustang platform and the pilot window."""
    return {
        "name": name,
        "workload": workload_path,
        "platform": "../workloads/platforms/mustang.xml",
        "environmental_trace": TRACE,
        "variant_name": "easy_bf",
        "variant_options": "",
    }


def prepare() -> None:
    if (EXPERIMENTS / f"{NAME}.toml").exists():
        raise FileExistsError(EXPERIMENTS / f"{NAME}.toml")
    COPIES_DIR.mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS / OPTIONS).mkdir(parents=True, exist_ok=False)

    runs, described = [], []
    for workload_name in WORKLOADS:
        reference = f"easy_{workload_name}-reference_{PILOT_WINDOW}"
        runs.append(make_run(reference, f"../workloads/ccgrid27/{workload_name}.json"))
        described.append({"name": reference, "workload": workload_name, "seed": "", "max_jitter_s": 0})
        for seed in range(1, COPIES + 1):
            name = f"easy_{workload_name}-seed{seed:02d}_{PILOT_WINDOW}"
            runs.append(make_run(name, str(write_perturbed_copy(workload_name, seed))))
            described.append(
                {"name": name, "workload": workload_name, "seed": seed, "max_jitter_s": MAX_JITTER_S}
            )

    with (EXPERIMENTS / OPTIONS / "runs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(described[0]))
        writer.writeheader()
        writer.writerows(described)
    write_campaign(NAME, runs)


if __name__ == "__main__":
    prepare()
