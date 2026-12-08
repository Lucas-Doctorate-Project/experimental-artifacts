"""Fig.: median savings per machine and country at 6 h, known future (replaces the absolute table).

python analysis/scripts/ccgrid27_absolute_heatmap.py <testbed root> <output dir>
"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "analysis/scripts"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402

from ccgrid27_plots import COLUMN, STYLE, save  # noqa: E402

D = ROOT / "analysis/outputs/ccgrid27-analysis"
METHODS = [
    ("Delay-only bound", "offline", "bound_saving_pct", None),
    ("Offline shifting", "offline", "saving_pct", None),
    ("CATS", "pairs", "saving_pct", "cats_kf_h06"),
    ("EASY-CR", "pairs", "saving_pct", "easy-cr_kf_h06"),
    ("EASY-CB", "pairs", "saving_pct", "easy-cb_a050"),
]
ZONES = {"DE": "Germany", "FR": "France", "PL": "Poland"}
MACHINES = {"mustang": "Mustang", "trinity": "Trinity"}


def medians():
    easy = pd.read_csv(D / "easy.csv")
    easy["machine"] = easy.workload.str.split("-").str[0]
    frames = {"offline": pd.read_csv(D / "offline.csv").query("hours == 6"), "pairs": pd.read_csv(D / "pairs.csv")}
    pct = np.zeros((len(METHODS), 6))
    kg = np.zeros_like(pct)
    for i, (_, source, column, config) in enumerate(METHODS):
        frame = frames[source] if config is None else frames[source].query("config == @config")
        frame = frame.drop(columns=["machine", "zone"], errors="ignore").merge(
            easy[["workload", "trace", "zone", "machine", "easy_carbon_kg"]], on=["workload", "trace"]
        )
        for j, (machine, zone) in enumerate((m, z) for m in MACHINES for z in ZONES):
            cell = frame.query("machine == @machine and zone == @zone")
            if len(cell) != (24 if machine == "mustang" else 12):
                raise ValueError(f"{METHODS[i][0]} {machine} {zone}: {len(cell)} pairs")
            pct[i, j] = cell[column].median()
            kg[i, j] = (cell[column] / 100 * cell.easy_carbon_kg).median()
    totals = easy.groupby(["machine", "zone"]).easy_carbon_kg.median()
    return pct, kg, totals


def figure(pct, kg, totals):
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(COLUMN, 1.6))
    image = ax.imshow(pct, cmap="viridis", norm=PowerNorm(0.5, vmin=0, vmax=np.ceil(pct.max())), aspect="auto")
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            dark = image.norm(max(pct[i, j], 0)) < 0.6
            ax.text(j, i - 0.13, f"{round(kg[i, j]) + 0:,}".replace("-", "\u2212"), ha="center", va="center", fontsize=7, color="white" if dark else "black")
            ax.text(j, i + 0.22, f"{round(pct[i, j], 2) + 0:.2f}%".replace("-", "\u2212"), ha="center", va="center", fontsize=5.5, color="white" if dark else "black")
    labels = [f"{ZONES[z]}\n{totals[m, z] / 1000:,.0f} t" for m in MACHINES for z in ZONES]
    ax.set_xticks(range(6), labels)
    ax.set_yticks(range(len(METHODS)), [m[0] for m in METHODS])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    ax.axvline(2.5, color="white", lw=2)
    for x, machine in ((1, "Mustang"), (4, "Trinity")):
        ax.text(x, -1.55, machine, ha="center", va="bottom", fontweight="bold")
    bar = fig.colorbar(image, ax=ax, pad=0.02, fraction=0.05, ticks=[0, 0.5, 1, 2, 4, 6])
    bar.set_label("Median saving (%)")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, labelsize=6.5)
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[2])
    pct, kg, totals = medians()
    save(figure(pct, kg, totals), out, "ccgrid27_absolute")
    print(np.round(kg), np.round(pct, 2), sep="\n")
