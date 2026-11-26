"""Concentration threshold of time-based alternate choice (reads describe outputs)."""
import json
import os

import numpy as np
import pandas as pd

from common import RES, plt, save

info = json.load(open(os.path.join(RES, "describe", "describe.json"), encoding="utf-8"))
pairs = pd.read_csv(os.path.join(RES, "describe", "pair_gaps.csv"))
g0, beta = info["g0_median"], info["beta"]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
gap = np.linspace(0, 40, 200)
for b, style in [(0.11, ":"), (beta, "-"), (0.18, "--")]:
    axes[0].plot(gap, (1 + gap / g0) ** (1 / b) - 1, style, color="black", lw=1.1, label=f"β = {b:.2f}")
axes[0].axhspan(4, 30, color="0.9", lw=0)
axes[0].set_ylim(0, 30)
axes[0].set_xlim(0, 40)
axes[0].set_xlabel("Flying-time advantage Δf (min)")
axes[0].set_ylabel("Threshold load $\\bar n$")
axes[0].set_title("(a) Threshold load", fontsize=9)
axes[0].legend(frameon=False, loc="lower right")
vals = np.sort(pairs.gap_min.to_numpy())
axes[1].step(vals, np.arange(1, len(vals) + 1) / len(vals), where="post", color="black", lw=1.1)
for n, style in [(4, "--"), (8, ":")]:
    cut = g0 * ((1 + n) ** beta - 1)
    share = float((pairs.gap_min >= cut).mean())
    axes[1].axvline(cut, color="black", ls=style, lw=0.8)
    axes[1].annotate(f"$\\bar n$ = {n}: Δf = {cut:.1f} min\n{100 * share:.0f}% of pairs above", (cut, 0.12 + 0.25 * (n == 8)),
                     xytext=(6, 0), textcoords="offset points", fontsize=7)
axes[1].set_xlim(0, 120)
axes[1].set_xlabel("Flying-time difference of co-used alternates (min)")
axes[1].set_ylabel("Cumulative share")
axes[1].set_title("(b) Observed alternate pairs", fontsize=9)
fig.tight_layout()
save(fig, "threshold")
