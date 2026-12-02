"""Render the shared policy comparison, execution-intensity diagnostic, and horizon sensitivity."""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from plot_style import FORECAST_LABELS, POLICY_COLORS, POLICY_LABELS, RESULT_STYLE, pale

POLICIES = [
    ("Greenfilling", POLICY_LABELS["Greenfilling"], POLICY_COLORS["Greenfilling"], 0),
    ("CATS", POLICY_LABELS["CATS"], POLICY_COLORS["CATS"], 1.3),
    ("Head", POLICY_LABELS["Head"], POLICY_COLORS["Head"], 2.6),
    ("Offline", POLICY_LABELS["Offline"], POLICY_COLORS["Offline"], 3.9),
]
FORECASTS = [("previous_day", -0.18), ("known_future", 0.18)]


def main_groups(results):
    for policy, label, color, position in POLICIES:
        rows = results.loc[
            (results.policy == policy) & ((results.hours == 6) | (results.hours == 0))
        ]
        if policy in ("CATS", "Head"):
            for forecast, offset in FORECASTS:
                yield (
                    label,
                    color,
                    position + offset,
                    forecast,
                    rows.loc[rows.forecast == forecast],
                )
        else:
            yield label, color, position, "reference", rows


def boxplot(ax, values, position, color, forecast, width=0.26):
    return ax.boxplot(
        values,
        positions=[position],
        widths=width,
        orientation="horizontal",
        whis=1.5,
        zorder=2,
        showfliers=True,
        patch_artist=True,
        manage_ticks=False,
        boxprops={
            "facecolor": "white" if forecast == "previous_day" else pale(color),
            "edgecolor": color,
            "linewidth": 1.4,
        },
        medianprops={"color": color, "linewidth": 2.3},
        whiskerprops={"color": color, "linewidth": 1.1},
        capprops={"color": color, "linewidth": 1.1},
        flierprops={
            "marker": "o",
            "markersize": 3,
            "markerfacecolor": "none",
            "markeredgecolor": color,
            "markeredgewidth": 0.7,
            "alpha": 0.65,
        },
    )


def forecast_legend(fig, anchor=0.59, height=0.01):
    handles = [
        Patch(facecolor="white", edgecolor="#555555", label=FORECAST_LABELS["previous_day"]),
        Patch(facecolor="#cccccc", edgecolor="#555555", label=FORECAST_LABELS["known_future"]),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(anchor, height),
        ncol=2,
        frameon=False,
        fontsize=11,
        handlelength=1.4,
        columnspacing=2.5,
    )


def policy_axes(ax, policies):
    ax.set_yticks(
        [position for _, _, _, position in policies],
        [label for _, label, _, _ in policies],
    )
    ax.tick_params(axis="y", length=0, pad=12, labelsize=12)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(".7")
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=".5", lw=0.9, ls="--", zorder=0)
    ax.margins(x=0.06)


def heading(fig, title):
    """No figure title on the paper branch: the caption carries the message."""


def panel_heading(ax, title, cue):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=27)
    ax.text(0, 1.025, cue, transform=ax.transAxes, fontsize=11, color=".35")


def stacked_cue(ax, cue):
    """Direction cue above a panel of a stacked figure, where the x label names the metric."""
    ax.text(0, 1.02, cue, transform=ax.transAxes, fontsize=11, color=".35")


def comparison_figure(results, bounds):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.82, bottom=0.2, wspace=0.16)
    for ax, column, title, cue in zip(
        axes,
        ["saving_pct", "response_pct"],
        ["Carbon saving", "Area-weighted response time"],
        [r"More saving $\longrightarrow$", r"$\longleftarrow$ Less time in system"],
    ):
        for _, color, position, forecast, rows in main_groups(results):
            boxplot(ax, rows[column], position, color, forecast)
        policy_axes(ax, POLICIES)
        panel_heading(ax, title, cue)
        ax.set_xlabel(
            "Reduction from EASY (%)"
            if column == "saving_pct"
            else "Increase from EASY (%)",
            labelpad=10,
        )
    bound = bounds.loc[bounds.hours == 6, "bound_saving_pct"]
    boxplot(axes[0], bound, 5.3, POLICY_COLORS["Bound"], "reference")
    axes[0].set_yticks(
        [0, 1.3, 2.6, 3.9, 5.3],
        [label for _, label, _, _ in POLICIES] + [POLICY_LABELS["Bound"]],
    )
    axes[0].set_ylim(5.85, -0.55)
    heading(fig, "Carbon savings and their response-time cost")
    forecast_legend(fig, height=-0.1)
    return fig


def moved_figure(results):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(left=0.23, right=0.97, top=0.82, bottom=0.23)
    for label, color, position, forecast, rows in main_groups(results):
        if label != "Offline shifting":
            boxplot(ax, -rows.moved_intensity_pct, position, color, forecast)
    policy_axes(ax, POLICIES[:3])
    ax.set_ylim(3.15, -0.5)
    ax.set_xlabel(
        "Reduction in shifted jobs' mean execution intensity vs. EASY (%)", labelpad=10
    )
    ax.text(
        0, 1.06, r"$\longleftarrow$ Dirtier hours", transform=ax.transAxes, color=".35"
    )
    ax.text(
        1,
        1.06,
        r"Cleaner hours $\longrightarrow$",
        transform=ax.transAxes,
        ha="right",
        color=".35",
    )
    heading(fig, "CATS shifts jobs into cleaner hours")
    forecast_legend(fig)
    return fig


def horizon_figure(results):
    hours = [3, 6, 12, 24]
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 5.6), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.95, bottom=0.15, hspace=0.42)
    handles = []
    for (policy, label, color, _), offset in zip(POLICIES[2:], [-0.18, 0.18]):
        rows = results.loc[
            (results.policy == policy)
            & results.forecast.isin(["known_future", "known_future_runtime"])
        ]
        for position, limit in enumerate(hours):
            group = rows.loc[rows.hours == limit]
            if group.empty:
                continue
            for ax, column in zip(axes, ["saving_pct", "response_pct"]):
                boxplot(ax, group[column], position + offset, color, "reference")
        handles.append(Patch(facecolor=pale(color), edgecolor=color, label=label))
    for ax in axes:
        ax.set_yticks(range(len(hours)), [f"{limit} h" for limit in hours])
        ax.set_ylim(3.6, -0.6)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=".5", lw=0.9, ls="--", zorder=0)
        ax.margins(x=0.06)
    for ax in axes:
        ax.set_ylabel("Delay limit", labelpad=8)
    stacked_cue(axes[0], r"More saving $\longrightarrow$")
    stacked_cue(axes[1], r"$\longleftarrow$ Less time in system")
    axes[0].set_xlabel("Carbon saving against EASY (%)", labelpad=6)
    axes[1].set_xlabel("Increase in AWRT against EASY (%)", labelpad=6)
    heading(fig, "Longer shifting limits increase time in the system")
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.55, -0.01),
        ncol=2,
        frameon=False,
    )
    return fig


WORKLOADS = [
    ("mustang_slack", "Mustang slack"),
    ("mustang_stress", "Mustang stress"),
    ("trinity_slack", "Trinity slack"),
    ("trinity_stress", "Trinity stress"),
]
WORKLOAD_BOXES = [
    ("CATS", "previous_day", -0.33),
    ("CATS", "known_future", -0.11),
    ("Head", "previous_day", 0.11),
    ("Head", "known_future", 0.33),
]


def workload_figure(results):
    """CATS and EASY-CR by workload, both forecasts, at the 6 h limit."""
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 7.0), sharey=True)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.96, bottom=0.15, hspace=0.3)
    for ax, column, cue in zip(
        axes,
        ["saving_pct", "response_pct"],
        [r"More saving $\longrightarrow$", r"$\longleftarrow$ Less time in system"],
    ):
        for position, (workload, _) in enumerate(WORKLOADS):
            for policy, forecast, offset in WORKLOAD_BOXES:
                rows = results.loc[
                    (results.policy == policy)
                    & (results.forecast == forecast)
                    & (results.hours == 6)
                    & (results.workload == workload)
                ]
                if len(rows) != 36:
                    raise ValueError(f"{policy} {forecast} {workload}: expected 36 windows")
                boxplot(ax, rows[column], position + offset, POLICY_COLORS[policy], forecast, 0.18)
            if position:
                ax.axhline(position - 0.5, color=".88", lw=0.8, zorder=0)
        ax.set_yticks(range(len(WORKLOADS)), [label for _, label in WORKLOADS])
        ax.tick_params(axis="y", length=0, pad=10, labelsize=12)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=".5", lw=0.9, ls="--", zorder=0)
        ax.margins(x=0.06)
        stacked_cue(ax, cue)
        ax.set_xlabel(
            "Carbon saving against EASY (%)" if column == "saving_pct" else "Increase in AWRT against EASY (%)",
            labelpad=6,
        )
    axes[0].set_ylim(len(WORKLOADS) - 0.5, -0.5)
    handles = [
        Patch(
            facecolor="white" if forecast == "previous_day" else pale(POLICY_COLORS[policy]),
            edgecolor=POLICY_COLORS[policy],
            label=f"{POLICY_LABELS[policy]}, {FORECAST_LABELS[forecast].lower()}",
        )
        for policy, forecast, _ in WORKLOAD_BOXES
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.0),
        ncol=2,
        frameon=False,
        fontsize=10.5,
        handlelength=1.4,
        columnspacing=1.6,
    )
    return fig


def save_comparison_figures(results, bounds, destination):
    for fmt in ("png", "pdf"):
        (destination / fmt).mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RESULT_STYLE):
        for name, figure in [
            ("policy_comparison", comparison_figure(results, bounds)),
            ("moved_job_intensity", moved_figure(results)),
            ("horizon_sensitivity", horizon_figure(results)),
            ("policy_by_workload", workload_figure(results)),
        ]:
            for fmt in ("png", "pdf"):
                figure.savefig(destination / fmt / f"{name}.{fmt}", bbox_inches="tight")
            plt.close(figure)
