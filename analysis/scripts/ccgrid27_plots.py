"""Figures of the CCGrid 2027 paper, drawn at their printed size from analysis/outputs/ccgrid27-analysis/.

python analysis/scripts/ccgrid27_plots.py [--results DIR] [--output-dir DIR]

Run ccgrid27_metrics.py, ccgrid27_delays.py and ccgrid27_backfill.py first. Figures
are sized for the IEEE two-column page (3.5 in column, 7.16 in page width) with
8 pt FreeSerif text, so the paper includes them without scaling.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ccgrid27_data import RESULTS, WORKLOADS
from plot_style import FORECAST_LABELS, POLICY_COLORS, RESULT_STYLE, pale

COLUMN, PAGE = 3.5, 7.16
STYLE = RESULT_STYLE | {
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "axes.labelpad": 3,
    "axes.titlepad": 4,
    "lines.linewidth": 0.9,
}
COLORS = {
    "EASY-CB": POLICY_COLORS["Greenfilling"],
    "CATS": POLICY_COLORS["CATS"],
    "EASY-CR": POLICY_COLORS["Head"],
    "Offline": POLICY_COLORS["Offline"],
    "Bound": POLICY_COLORS["Bound"],
}
CONTROL = "#9a9a9a"
CUE = {"color": ".35", "fontsize": 7.5}
MORE_SAVING = r"More saving $\rightarrow$"
LESS_TIME = r"$\leftarrow$ Less time in system"


def box(ax, values, position, color, filled=True, width=0.3, vertical=False):
    """One box of the 36 (or more) paired values, outliers as open circles."""
    ax.boxplot(
        np.asarray(values, dtype=float),
        positions=[position],
        widths=width,
        orientation="vertical" if vertical else "horizontal",
        whis=1.5,
        zorder=2,
        patch_artist=True,
        manage_ticks=False,
        boxprops={"facecolor": pale(color, 0.4) if filled else "white", "edgecolor": color, "linewidth": 0.8},
        medianprops={"color": color, "linewidth": 1.4},
        whiskerprops={"color": color, "linewidth": 0.7},
        capprops={"color": color, "linewidth": 0.7},
        flierprops={
            "marker": "o",
            "markersize": 2,
            "markerfacecolor": "none",
            "markeredgecolor": color,
            "markeredgewidth": 0.5,
            "alpha": 0.7,
        },
    )


def category_axis(ax, positions, labels, vertical=False):
    if vertical:
        ax.set_xticks(positions, labels)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.spines["bottom"].set_color(".7")
        return
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=".5", lw=0.7, ls="--", zorder=0)


def save(fig, destination, name):
    for fmt in ("pdf", "png"):
        (destination / fmt).mkdir(parents=True, exist_ok=True)
        fig.savefig(destination / fmt / f"{name}.{fmt}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# Fig. 1: every configuration at 6 h, per workload
ROWS = [
    ("EASY-CB", "easy-cb_a050", None, 0.0),
    ("CATS", "cats_pd_h06", "previous_day", 0.82),
    ("CATS", "cats_kf_h06", "known_future", 1.18),
    ("EASY-CR", "easy-cr_pd_h06", "previous_day", 1.82),
    ("EASY-CR", "easy-cr_kf_h06", "known_future", 2.18),
    ("Offline", None, None, 3.0),
    ("Bound", None, None, 4.0),
]
ROW_LABELS = ["EASY-CB", "CATS", "EASY-CR", "Offline shifting", "Delay-only bound"]


def policies_figure(pairs, offline):
    fig, axes = plt.subplots(3, 2, figsize=(PAGE, 3.9), sharex="col", sharey=True)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.915, bottom=0.14, wspace=0.1, hspace=0.3)
    six = offline.loc[offline.hours == 6]
    for row, workload in enumerate(WORKLOADS):
        for col, column in enumerate(("saving_pct", "response_pct")):
            ax = axes[row, col]
            for policy, config, forecast, position in ROWS:
                if policy == "Bound":
                    if column != "saving_pct":
                        continue
                    values = six.loc[six.workload == workload, "bound_saving_pct"]
                elif policy == "Offline":
                    values = six.loc[six.workload == workload, column]
                else:
                    values = pairs.loc[(pairs.config == config) & (pairs.workload == workload), column]
                if len(values) != 36:
                    raise ValueError(f"{policy} {config} {workload}: expected 36 windows, got {len(values)}")
                box(ax, values, position, COLORS[policy], filled=forecast != "previous_day", width=0.3)
            category_axis(ax, [0, 1, 2, 3, 4], ROW_LABELS)
            ax.set_ylim(4.5, -0.5)
        axes[row, 0].set_title(WORKLOADS[workload], loc="left", fontweight="bold")
    axes[0, 0].text(1, 1.06, MORE_SAVING, transform=axes[0, 0].transAxes, ha="right", **CUE)
    axes[0, 1].text(0, 1.06, LESS_TIME, transform=axes[0, 1].transAxes, **CUE)
    axes[-1, 0].set_xlabel("Carbon saving against EASY (%)")
    axes[-1, 1].set_xlabel("Increase in AWRT against EASY (%)")
    fig.legend(
        handles=[
            Patch(facecolor="white", edgecolor="#555555", linewidth=0.8, label=FORECAST_LABELS["previous_day"]),
            Patch(facecolor="#cccccc", edgecolor="#555555", linewidth=0.8, label=FORECAST_LABELS["known_future"]),
        ],
        loc="lower center",
        bbox_to_anchor=(0.56, 0.0),
        ncol=2,
        frameon=False,
        handlelength=1.3,
        columnspacing=2,
    )
    return fig


# Fig. 2: when EASY-CB allows backfilling
SHADES = {"mustang-slack": "white", "mustang-stress": "#c8c8c8", "trinity": "#7a7a7a"}
LEVELS = {"Q1": "Cleanest\n25%", "Q2": "25 to\n50%", "Q3": "50 to\n75%", "Q4": "Dirtiest\n25%"}
DIRECTIONS = {"falling": "Fell", "rising": "Rose"}


def backfill_figure(shares):
    fig, axes = plt.subplots(
        1, 2, figsize=(COLUMN, 1.9), sharey=True, gridspec_kw={"width_ratios": [4, 2]}
    )
    fig.subplots_adjust(left=0.13, right=0.99, top=0.895, bottom=0.36, wspace=0.08)
    color = COLORS["EASY-CB"]
    for ax, (kind, categories, title, label) in zip(
        axes,
        [
            ("level", LEVELS, "By intensity level", "Rank within the window"),
            ("direction", DIRECTIONS, "By last change", "Over the last 15 min"),
        ],
    ):
        for position, category in enumerate(categories):
            for offset, (workload, shade) in zip((-0.27, 0, 0.27), SHADES.items()):
                values = shares.loc[
                    (shares.kind == kind) & (shares.category == category) & (shares.workload == workload),
                    "open_share_pct",
                ]
                if len(values) != 36:
                    raise ValueError(f"{kind} {category} {workload}: expected 36 windows")
                ax.boxplot(
                    values,
                    positions=[position + offset],
                    widths=0.22,
                    patch_artist=True,
                    manage_ticks=False,
                    zorder=2,
                    boxprops={"facecolor": shade, "edgecolor": color, "linewidth": 0.7},
                    medianprops={"color": "black" if shade != "#7a7a7a" else "white", "linewidth": 1.1},
                    whiskerprops={"color": color, "linewidth": 0.6},
                    capprops={"color": color, "linewidth": 0.6},
                    flierprops={"marker": "o", "markersize": 1.8, "markerfacecolor": "none", "markeredgecolor": color, "markeredgewidth": 0.4},
                )
        category_axis(ax, range(len(categories)), list(categories.values()), vertical=True)
        ax.set_xlim(-0.55, len(categories) - 0.45)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(label)
    axes[0].set_ylabel("Backfilling allowed,\nreconstructed (% of time)")
    axes[0].set_ylim(-3, 103)
    fig.legend(
        handles=[Patch(facecolor=shade, edgecolor=color, linewidth=0.7, label=WORKLOADS[w]) for w, shade in SHADES.items()],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.0),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.2,
    )
    return fig


# Fig. 3: saving of jobs delayed on purpose and all other jobs
HELD_ROWS = [
    ("EASY-CR", "easy-cr_kf_h06", "delayed_pct", 0.0),
    ("EASY-CR", "easy-cr_kf_h06", "others_pct", 1.0),
    ("CATS", "cats_kf_h06", "delayed_pct", 2.25),
    ("CATS", "cats_kf_h06", "others_pct", 3.25),
]
HELD_LABELS = ["EASY-CR, delayed\non purpose", "EASY-CR,\nall other jobs", "CATS, delayed\non purpose", "CATS,\nall other jobs"]


def held_figure(held):
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.85), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.87, bottom=0.3, wspace=0.08)
    for ax, workload in zip(axes, WORKLOADS):
        for policy, config, column, position in HELD_ROWS:
            for offset, scoring, color in ((-0.17, "real", COLORS[policy]), (0.17, "unrelated", CONTROL)):
                values = held.loc[
                    (held.config == config) & (held.workload == workload) & (held.scoring == scoring), column
                ]
                if len(values) != 36:
                    raise ValueError(f"{config} {workload} {scoring}: expected 36 windows")
                box(ax, values, position + offset, color, width=0.28)
        category_axis(ax, [p for *_, p in HELD_ROWS], HELD_LABELS)
        ax.axhline(1.625, color=".85", lw=0.6, zorder=0)
        ax.set_ylim(3.6, -0.4)
        ax.set_title(WORKLOADS[workload], loc="left", fontweight="bold")
    axes[-1].text(1, 1.04, MORE_SAVING, transform=axes[-1].transAxes, ha="right", va="bottom", **CUE)
    axes[1].set_xlabel("Contribution to the carbon saving (% of EASY emissions)")
    fig.legend(
        handles=[
            Patch(facecolor=pale(COLORS["EASY-CR"], 0.4), edgecolor=COLORS["EASY-CR"], linewidth=0.8, label="EASY-CR"),
            Patch(facecolor=pale(COLORS["CATS"], 0.4), edgecolor=COLORS["CATS"], linewidth=0.8, label="CATS"),
            Patch(facecolor=pale(CONTROL, 0.4), edgecolor=CONTROL, linewidth=0.8, label="Same moves scored on an unrelated window (control)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.0),
        ncol=3,
        frameon=False,
        handlelength=1.3,
        columnspacing=1.6,
    )
    return fig


# Fig. 4: delay limits
LIMITS = [3, 6, 12, 24]


def limits_figure(pairs, offline):
    fig, axes = plt.subplots(2, 3, figsize=(COLUMN, 2.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.15, right=0.99, top=0.908, bottom=0.23, wspace=0.1, hspace=0.18)
    series = [
        ("EASY-CR", "o", "-", lambda w: pairs.loc[(pairs.policy == "EASY-CR") & (pairs.forecast == "known_future")
                                                  & (pairs.score_idle_watts.astype(float) <= 10) & (pairs.workload == w)]
         .assign(hours=lambda t: t.delay_limit_s.astype(float) / 3600)),
        ("Offline", "s", "--", lambda w: offline.loc[offline.workload == w]),
    ]
    for col, workload in enumerate(WORKLOADS):
        for policy, marker, style, select in series:
            rows = select(workload)
            for row, column in enumerate(("saving_pct", "response_pct")):
                stats = rows.groupby("hours")[column].quantile([0.25, 0.5, 0.75]).unstack()
                x = [LIMITS.index(int(h)) for h in stats.index]
                if (rows.groupby("hours").size() != 36).any():
                    raise ValueError(f"{policy} {workload}: expected 36 windows per limit")
                ax = axes[row, col]
                ax.fill_between(x, stats[0.25], stats[0.75], color=pale(COLORS[policy], 0.25), lw=0, zorder=1)
                ax.plot(x, stats[0.5], color=COLORS[policy], marker=marker, ms=3, ls=style, lw=0.9, zorder=2)
        axes[0, col].set_title(WORKLOADS[workload], loc="left", fontweight="bold", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks(range(len(LIMITS)), [str(h) for h in LIMITS])
        ax.set_xlim(-0.3, len(LIMITS) - 0.7)
        ax.axhline(0, color=".5", lw=0.6, ls="--", zorder=0)
    axes[0, 0].set_ylabel("Carbon\nsaving (%)")
    axes[1, 0].set_ylabel("Increase\nin AWRT (%)")
    axes[1, 1].set_xlabel("Delay limit (h)")
    fig.legend(
        handles=[
            Line2D([], [], color=COLORS["EASY-CR"], marker="o", ms=3, lw=0.9, label="EASY-CR, known future"),
            Line2D([], [], color=COLORS["Offline"], marker="s", ms=3, lw=0.9, ls="--", label="Offline shifting"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.0),
        ncol=2,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.5,
    )
    return fig


# Fig. 5: expected, real and best possible saving of delayed jobs
SHARE_CLASSES = [(-np.inf, 0.1, "Up to 10%"), (0.1, 0.5, "10 to 50%"), (0.5, 0.9, "50 to 90%"), (0.9, np.inf, "Over 90%")]
VALUES = {"expected": "Expected", "real": "Real", "best": "Best possible"}
RUNTIME_CONFIGS = {"easy-cr_kf_h06": "EASY-CR", "cats_kf_h06": "CATS"}


def share_class(used_share):
    labels = pd.Series(pd.NA, index=used_share.index, dtype="object")
    for low, high, label in SHARE_CLASSES:
        labels[(used_share > low) & (used_share <= high)] = label
    if labels.isna().any():
        raise ValueError("a delayed job falls outside every share class")
    return labels


def bar_style(value, color):
    face = {"expected": "white", "real": color, "best": pale(color, 0.35)}[value]
    return {"facecolor": face, "edgecolor": color, "linewidth": 0.6, "hatch": "/////" if value == "best" else None}


def runtime_figure(jobs):
    fig, ax = plt.subplots(figsize=(COLUMN, 1.75))
    fig.subplots_adjust(left=0.15, right=0.99, top=0.97, bottom=0.223)
    width = 0.1
    offsets = {"EASY-CR": (-0.31, -0.21, -0.11), "CATS": (0.11, 0.21, 0.31)}
    for config, policy in RUNTIME_CONFIGS.items():
        rows = jobs.loc[jobs.config == config]
        runs = rows.name.nunique()
        for position, (_, _, label) in enumerate(SHARE_CLASSES):
            group = rows.loc[rows.share_class == label]
            for offset, value in zip(offsets[policy], VALUES):
                ax.bar(position + offset, group[value].sum() / runs, width, zorder=2, **bar_style(value, COLORS[policy]))
    ax.set_xticks(range(len(SHARE_CLASSES)), [label for *_, label in SHARE_CLASSES])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color=".5", lw=0.6, zorder=1)
    ax.set_xlabel("Share of requested time used")
    ax.set_ylabel("Saving, mean per run\n(% of EASY emissions)")
    handles = [Patch(facecolor=COLORS[p], edgecolor=COLORS[p], label=p) for p in RUNTIME_CONFIGS.values()]
    handles += [Patch(label=label, **bar_style(value, "#555555")) for value, label in VALUES.items()]
    ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.3, ncol=1, labelspacing=0.3)
    return fig


def runtime_shares(jobs):
    """Share of the delayed jobs and node-hours in each class, pooled over runs, per policy."""
    rows = []
    for config, policy in RUNTIME_CONFIGS.items():
        delayed = jobs.loc[jobs.config == config]
        for *_, label in SHARE_CLASSES:
            group = delayed.loc[delayed.share_class == label]
            rows.append(
                {
                    "policy": policy,
                    "share_class": label,
                    "job_pct": 100 * len(group) / len(delayed),
                    "node_hour_pct": 100 * group.node_hours.sum() / delayed.node_hours.sum(),
                    "real_saving_pct": 100 * group.real.sum() / delayed.real.sum(),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    args = parser.parse_args()
    pairs = pd.read_csv(args.results / "pairs.csv", dtype={"window": str})
    offline = pd.read_csv(args.results / "offline.csv", dtype={"window": str})
    held = pd.read_csv(args.results / "held.csv", dtype={"window": str})
    backfill = pd.read_csv(args.results / "backfill.csv")
    runtime = pd.read_csv(args.results / "runtime.csv", dtype={"window": str})
    runtime = runtime.loc[runtime.config.isin(RUNTIME_CONFIGS)].copy()
    runtime["share_class"] = share_class(runtime.used_share)
    with plt.rc_context(STYLE):
        save(policies_figure(pairs, offline), args.output_dir, "ccgrid27_policies")
        save(backfill_figure(backfill), args.output_dir, "ccgrid27_backfill")
        save(held_figure(held), args.output_dir, "ccgrid27_held_jobs")
        save(limits_figure(pairs, offline), args.output_dir, "ccgrid27_limits")
        save(runtime_figure(runtime), args.output_dir, "ccgrid27_runtime")
    shares = runtime_shares(runtime)
    shares.to_csv(args.results / "runtime_shares.csv", index=False, float_format="%.1f")
    print(shares.to_string(index=False, float_format="%.1f"))
    print(f"Figures saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
