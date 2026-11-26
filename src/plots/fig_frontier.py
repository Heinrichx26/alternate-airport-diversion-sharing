"""Time-risk frontier of alternate allocation policies (reads bootstrap summary)."""
import os

import pandas as pd
from matplotlib.lines import Line2D

from common import GREY, INK, NAVY, ORANGE, RES, TEAL, plt, save

tab = pd.read_csv(os.path.join(RES, "allocation_summary.csv"))
main = tab[tab.setting == "main"].set_index("metric")
bench = pd.read_csv(os.path.join(RES, "benchmark_summary.csv")).set_index(["rule", "metric"])


def point(name):
    t, r = main.loc[f"{name}_total_change"], main.loc[f"{name}_tarmac_change"]
    return 100 * t.estimate, 100 * r.estimate, 100 * t.lo95, 100 * t.hi95, 100 * r.lo95, 100 * r.hi95


def bpoint(rule):
    return 100 * bench.loc[(rule, "total")].estimate, 100 * bench.loc[(rule, "tarmac")].estimate


def series(ax, names, marker, color, ms, mfc, lw):
    pts = [point(n) for n in names]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=color, lw=lw, zorder=3)
    for p in pts:
        ax.errorbar(p[0], p[1], xerr=[[p[0] - p[2]], [p[3] - p[0]]], yerr=[[p[1] - p[4]], [p[5] - p[1]]],
                    fmt=marker, color=color, mfc=mfc, mec=color, ms=ms, mew=0.9, elinewidth=0.5,
                    ecolor=color + "70", capsize=0, zorder=4)
    return pts


fig, ax = plt.subplots(figsize=(5.6, 3.5))
ax.grid(axis="both", color="#eeeeee", lw=0.5)
ax.fill_between([-15, 0], -52, 0, color="#f3f6fa", lw=0, zorder=0)
ax.axhline(0, color="#9a9a9a", lw=0.5, zorder=1)
ax.axvline(0, color="#9a9a9a", lw=0.5, zorder=1)
series(ax, [f"cap{k}" for k in [2, 3, 4, 6, 8]], "s", GREY, 3.6, "white", 0.7)
series(ax, [f"infcap{k}" for k in [2, 3, 4, 6, 8]], "^", TEAL, 3.8, "white", 0.7)
lams = [60, 240, 600, 1200, 3000, 6000]
pts = series(ax, [f"priced{k}" for k in lams], "o", NAVY, 3.8, NAVY, 1.6)
for lam in (60, 6000):
    p = pts[lams.index(lam)]
    ax.annotate(f"λ = {lam:,}", p[:2], xytext=(6, 5) if lam == 60 else (0, -11), textcoords="offset points",
                fontsize=6.5, color=NAVY, ha="left" if lam == 60 else "center")
for lam in (0, 1200, 3000):
    xy = bpoint(f"opt{lam}")
    ax.plot(*xy, "*", color=ORANGE, ms=8.5, mec="white", mew=0.4, zorder=6)
    if lam:
        src = pts[lams.index(lam)]
        ax.annotate("", xy=xy, xytext=src[:2], arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.6, shrinkA=3,
                                                              shrinkB=5, mutation_scale=6), zorder=5)
series(ax, ["informed"], "D", ORANGE, 4.6, ORANGE, 0)
ax.plot(*bpoint("leastload"), "v", color=INK, mfc="white", ms=4.8, mew=0.8, zorder=6)
ax.plot(*bpoint("central4"), "P", color=INK, mfc="white", ms=5, mew=0.8, zorder=6)
ax.plot(0, 0, "X", color=INK, ms=6.5, mec="white", mew=0.5, zorder=7)
handles = [Line2D([], [], marker="X", ls="none", color=INK, ms=6, label="Observed"),
           Line2D([], [], marker="D", ls="none", color=ORANGE, ms=4.5, label="Shared load information"),
           Line2D([], [], marker="o", color=NAVY, lw=1.6, ms=3.8, label="Priced acceptance"),
           Line2D([], [], marker="*", ls="none", color=ORANGE, ms=8, label="Exact optimum"),
           Line2D([], [], marker="^", color=TEAL, mfc="white", lw=0.7, ms=3.8, label="Shared information + cap"),
           Line2D([], [], marker="s", color=GREY, mfc="white", lw=0.7, ms=3.6, label="Acceptance cap"),
           Line2D([], [], marker="v", ls="none", color=INK, mfc="white", ms=4.5, label="Least-loaded choice"),
           Line2D([], [], marker="P", ls="none", color=INK, mfc="white", ms=4.5, label="Capacity-limited assignment")]
ax.legend(handles=handles, loc="upper right", fontsize=6.8, labelspacing=0.45, borderaxespad=0.3)
ax.set_xlim(-15, 0.8)
ax.set_ylim(-52, 90)
ax.set_xlabel("Change in total time (%)")
ax.set_ylabel("Change in congestion-related risk (%)")
save(fig, "frontier")
