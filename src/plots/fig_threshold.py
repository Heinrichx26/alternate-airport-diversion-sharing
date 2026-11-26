"""Concentration threshold of time-based alternate choice (reads describe outputs)."""
import json
import os

import numpy as np
import pandas as pd

from common import GREY, NAVY, ORANGE, RES, SKY, panel, plt, save

info = json.load(open(os.path.join(RES, "describe", "describe.json"), encoding="utf-8"))
pairs = pd.read_csv(os.path.join(RES, "describe", "pair_gaps.csv"))
g0, beta = info["g0_median"], info["beta"]
cuts = {n: g0 * ((1 + n) ** beta - 1) for n in (4, 8)}
shares = {n: 100 * float((pairs.gap_min >= c).mean()) for n, c in cuts.items()}
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35), gridspec_kw={"wspace": 0.3})

ax = axes[0]
gap = np.linspace(0, 20, 400)
lo, hi = ((1 + gap / g0) ** (1 / b) - 1 for b in (0.18, 0.11))
ax.fill_between(gap, lo, hi, color=SKY, alpha=0.5, lw=0, label="β from 0.11 to 0.18")
ax.plot(gap, (1 + gap / g0) ** (1 / beta) - 1, color=NAVY, lw=1.5, label=f"β = {beta:.3f}")
for n, c in cuts.items():
    ax.plot([0, c, c], [n, n, 0], ":", color=GREY, lw=0.7)
    ax.plot(c, n, "o", ms=3.5, color=ORANGE, mfc="white", mew=1.0, zorder=4)
ax.set_xlim(0, 20)
ax.set_ylim(0, 30)
ax.set_xticks([0, cuts[4], cuts[8], 15, 20], ["0", f"{cuts[4]:.1f}", f"{cuts[8]:.1f}", "15", "20"])
ax.set_yticks([0, 4, 8, 15, 20, 25, 30])
ax.legend(loc="upper left")
ax.set_xlabel("Flying-time advantage Δf (min)")
ax.set_ylabel(r"Threshold load $\bar{n}$")
panel(ax, "a")

ax = axes[1]
vals = np.sort(pairs.gap_min.to_numpy())
surv = 100 * (1 - np.arange(len(vals)) / len(vals))
ax.fill_between(vals, 0, surv, step="post", color=SKY, alpha=0.45, lw=0)
ax.step(vals, surv, where="post", color=NAVY, lw=1.3)
for n, c in cuts.items():
    ax.plot([0, c, c], [shares[n], shares[n], 0], ":", color=GREY, lw=0.7)
    ax.plot(c, shares[n], "o", ms=3.5, color=ORANGE, mfc="white", mew=1.0, zorder=4)
ax.set_xlim(0, 90)
ax.set_ylim(0, 102)
ax.set_yticks([0, 20, 40, round(shares[8]), round(shares[4]), 100])
ax.set_xlabel("Δf between co-used alternates (min)")
ax.set_ylabel("Share of pairs above (%)")
panel(ax, "b")
save(fig, "threshold")
