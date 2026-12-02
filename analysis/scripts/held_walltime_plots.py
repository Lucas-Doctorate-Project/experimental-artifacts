"""Matplotlib rendering for the saving of delayed jobs by share of requested time used."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from plot_style import POLICY_COLORS, POLICY_LABELS, pale
from results_plots import RESULT_STYLE, _results_typography

# share of requested time used: lower edge, upper edge, label
SHARES = [
    (-np.inf, 0.1, "Up to 10%"),
    (0.1, 0.5, "10 to 50%"),
    (0.5, 0.9, "50 to 90%"),
    (0.9, np.inf, "Over 90%"),
]
POLICIES = {"Job shifting": POLICY_COLORS["Head"], "CATS": POLICY_COLORS["CATS"]}
VALUES = {
    "expected": "Expected",
    "real": "Real",
    "best": "Best possible",
}


def _bar_style(value: str, color: str) -> dict:
    face = {"expected": "white", "real": color, "best": pale(color)}[value]
    return {"facecolor": face, "edgecolor": color, "linewidth": 0.8, "hatch": "///" if value == "best" else None}


def share_table(jobs: pd.DataFrame) -> pd.DataFrame:
    """Share of jobs and node-hours delayed on purpose in each class, pooled over runs, per policy."""
    rows = []
    for policy in POLICIES:
        held = jobs.loc[jobs.policy == policy]
        for _, _, label in SHARES:
            group = held.loc[held.share_class == label]
            rows.append(
                {
                    "policy": POLICY_LABELS[policy],
                    "share_class": label,
                    "job_pct": 100 * len(group) / len(held),
                    "node_hour_pct": 100 * group.node_hours.sum() / held.node_hours.sum(),
                }
            )
    return pd.DataFrame(rows)


def _held_walltime_figure(jobs: pd.DataFrame) -> Figure:
    """One axis: per share class, the three values of EASY-CR, then those of CATS."""
    fig, ax = plt.subplots(figsize=(4.8, 3.3), layout="constrained")
    width = 0.1
    offsets = {"Job shifting": (-0.3, -0.2, -0.1), "CATS": (0.1, 0.2, 0.3)}
    for policy, color in POLICIES.items():
        rows = jobs.loc[jobs.policy == policy]
        runs = rows[["workload", "trace"]].drop_duplicates().shape[0]
        for position, (_, _, label) in enumerate(SHARES):
            group = rows.loc[rows.share_class == label]
            for offset, value in zip(offsets[policy], VALUES):
                ax.bar(position + offset, group[value].sum() / runs, width, zorder=2, **_bar_style(value, color))
    ax.set_xticks(range(len(SHARES)), [label for _, _, label in SHARES])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color=".5", linewidth=0.8, zorder=1)
    ax.set_xlabel("Share of requested time used")
    ax.set_ylabel("Saving (% of EASY emissions,\nmean per run)")
    policy_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor=color, label=POLICY_LABELS[policy])
        for policy, color in POLICIES.items()
    ]
    value_handles = [
        plt.Rectangle((0, 0), 1, 1, label=label, **_bar_style(value, "#555555")) for value, label in VALUES.items()
    ]
    ax.legend(
        handles=policy_handles + value_handles,
        loc="upper left",
        frameon=False,
        fontsize=10,
        handlelength=1.4,
    )
    _results_typography(fig)
    return fig


def save_held_walltime_figure(jobs: pd.DataFrame, destination: Path) -> None:
    """Render the figure without a display. Example: save_held_walltime_figure(jobs, Path('/tmp/results'))."""
    for suffix in ("pdf", "png"):
        (destination / suffix).mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RESULT_STYLE):
        figure = _held_walltime_figure(jobs)
        for suffix in ("pdf", "png"):
            figure.savefig(destination / suffix / f"held_walltime.{suffix}", bbox_inches="tight")
        plt.close(figure)
    table = share_table(jobs)
    table.to_csv(destination / "held_walltime_shares.csv", index=False, float_format="%.1f")
    print(table.to_string(index=False, float_format="%.1f"))
