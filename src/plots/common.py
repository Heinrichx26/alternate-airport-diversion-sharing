"""Shared plotting settings; plotting scripts only read files under results."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

NAVY = "#1b3a5c"
BLUE = "#2f6ea5"
SKY = "#a9c6e3"
ORANGE = "#c8611f"
SAND = "#f1c9a5"
TEAL = "#2a8c82"
GREY = "#7f7f7f"
LIGHT = "#e9edf2"
INK = "#222222"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#444444", "ytick.color": "#444444", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.2,
    "legend.frameon": False, "legend.handlelength": 1.6, "savefig.dpi": 300,
})


def panel(ax, letter, title=None):
    ax.text(-0.02, 1.06, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold",
            ha="right", va="bottom")
    if title:
        ax.text(0.0, 1.06, " " + title, transform=ax.transAxes, fontsize=8, ha="left", va="bottom", color=INK)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
