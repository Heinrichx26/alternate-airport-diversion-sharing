"""Time-risk frontier of alternate allocation policies (reads bootstrap summary)."""
import os

import pandas as pd
from matplotlib.lines import Line2D

from common import RES, plt, save

tab = pd.read_csv(os.path.join(RES, "allocation_summary.csv"))
main = tab[tab.setting == "main"].set_index("metric")
bench = pd.read_csv(os.path.join(RES, "benchmark_summary.csv")).set_index(["rule", "metric"])


def point(name):
    t, r = main.loc[f"{name}_total_change"], main.loc[f"{name}_tarmac_change"]
    return (100 * t.estimate, 100 * r.estimate, 100 * (t.estimate - t.lo95), 100 * (t.hi95 - t.estimate),
            100 * (r.estimate - r.lo95), 100 * (r.hi95 - r.estimate))


def draw(ax, name, marker, ms, mfc="black"):
    p = point(name)
    ax.errorbar(p[0], p[1], xerr=[[p[2]], [p[3]]], yerr=[[p[4]], [p[5]]], fmt=marker, color="black", mfc=mfc, ms=ms,
                capsize=1.5, elinewidth=0.6)
    return p


fig, ax = plt.subplots(figsize=(6.0, 3.6))
lams = [60, 240, 600, 1200, 3000, 6000]
pts = [draw(ax, f"priced{k}", "o", 4) for k in lams]
ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color="black", lw=1.0, zorder=0)
for lam, p in zip(lams, pts):
    ax.annotate(f"{lam}", (p[0], p[1]), textcoords="offset points", xytext=(5, -10), fontsize=7)
offsets = {"cap2": (-14, -11), "cap4": (4, -10), "cap8": (4, 3), "infcap2": (4, 3), "infcap4": (-10, 5),
           "infcap8": (4, 2)}
for prefix, marker in [("cap", "s"), ("infcap", "^")]:
    for k in [2, 3, 4, 6, 8]:
        p = draw(ax, f"{prefix}{k}", marker, 4.5, "white")
        if f"{prefix}{k}" in offsets:
            ax.annotate(f"K={k}", (p[0], p[1]), textcoords="offset points", xytext=offsets[f"{prefix}{k}"], fontsize=7)
draw(ax, "informed", "D", 5.5)
for k, lam in enumerate([0, 1200, 3000]):
    t, r = bench.loc[(f"opt{lam}", "total")], bench.loc[(f"opt{lam}", "tarmac")]
    ax.plot(100 * t.estimate, 100 * r.estimate, "*", color="black", mfc="white", ms=8.5, zorder=5)
for rule, marker in [("leastload", "v"), ("central4", "P")]:
    t, r = bench.loc[(rule, "total")], bench.loc[(rule, "tarmac")]
    ax.plot(100 * t.estimate, 100 * r.estimate, marker, color="black", mfc="white", ms=6, zorder=5)
ax.plot([0], [0], "X", color="black", ms=7)
ax.axhline(0, color="grey", lw=0.5)
ax.axvline(0, color="grey", lw=0.5)
ax.set_xlabel("Change in total time (%)")
ax.set_ylabel("Change in congestion-related tarmac risk (%)")
handles = [Line2D([], [], marker="X", ls="none", color="black", ms=7, label="Observed"),
           Line2D([], [], marker="D", ls="none", color="black", ms=5.5, label="Shared information"),
           Line2D([], [], marker="*", ls="none", color="black", mfc="white", ms=8, label="Exact optimum, λ = 0, 1200, 3000"),
           Line2D([], [], marker="v", ls="none", color="black", mfc="white", ms=6, label="Least-loaded choice"),
           Line2D([], [], marker="P", ls="none", color="black", mfc="white", ms=6, label="Capacity-limited assignment, K=4"),
           Line2D([], [], marker="s", ls="none", color="black", mfc="white", ms=4.5, label="Acceptance cap K"),
           Line2D([], [], marker="^", ls="none", color="black", mfc="white", ms=4.5, label="Shared information + cap K"),
           Line2D([], [], marker="o", ls="-", color="black", ms=4, label="Priced acceptance, λ (min)")]
ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper right")
save(fig, "frontier")
