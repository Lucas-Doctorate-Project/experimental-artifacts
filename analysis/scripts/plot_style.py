"""Shared typography and semantic colors for analysis figures."""

from pathlib import Path

import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.text import Text

FONT_DIR = Path(__file__).resolve().parents[1] / "fonts"
# On the paper branch, figures use FreeSerif, which derives from Nimbus Roman No9 L,
# the Times font of the IEEE template, so figure text matches the paper.
FONT = "FreeSerif"
for name in ("FreeSerif", "FreeSerifBold"):
    font_manager.fontManager.addfont(str(FONT_DIR / f"{name}.ttf"))

POLICY_COLORS = {
    "Greenfilling": "#737373",
    "CATS": "#00765e",
    "Head": "#2677ad",
    "Offline": "#b85d18",
    "Bound": "#a17940",
}
CONDITION_COLORS = {
    "carbon slack": "#b49bc8",
    "carbon stress": "#6f428c",
    "water slack": "#df9aa9",
    "water stress": "#a83e59",
}

RESULT_STYLE = {
    "font.family": FONT,
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": ".7",
    "axes.grid": True,
    "axes.axisbelow": True,
    "text.color": "#292929",
    "axes.labelcolor": "#292929",
    "xtick.color": "#505050",
    "ytick.color": "#292929",
    "grid.alpha": 0.15,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}


def pale(color, amount=0.28):
    """Mix with white without transparency so guides cannot show through boxes."""
    return tuple(amount * np.array(to_rgb(color)) + (1 - amount))


def typography(fig):
    for text in fig.findobj(Text):
        text.set_fontfamily(FONT)
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(12)
        ax.yaxis.label.set_fontsize(12)
        ax.tick_params(labelsize=11)
    if fig._suptitle is not None:
        fig._suptitle.set(fontsize=20, fontweight="bold", x=0.025, ha="left")


# Names used in the CCGrid 2027 paper. Data keep the older internal names.
POLICY_LABELS = {
    "Greenfilling": "EASY-CB",
    "Head": "EASY-CR",
    "Job shifting": "EASY-CR",
    "CATS": "CATS",
    "Offline": "Offline shifting",
    "Bound": "Delay-only bound",
}
FORECAST_LABELS = {
    "previous_day": "Previous-day forecast",
    "known_future": "Known-future forecast",
}


def drop_title(fig):
    """Remove the figure title on the paper branch, where the caption carries the message."""
    if fig._suptitle is not None:
        fig._suptitle.remove()
        fig._suptitle = None
