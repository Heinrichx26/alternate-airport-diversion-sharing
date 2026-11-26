"""Ground-time and tarmac-risk response to alternate load and its out-of-sample check (reads saved estimates)."""
import json
import os

import numpy as np

from common import BLUE, LIGHT, NAVY, ORANGE, RES, SAND, SKY, panel, plt, save

est = json.load(open(os.path.join(RES, "congestion", "estimates.json"), encoding="utf-8"))
rob = json.load(open(os.path.join(RES, "robustness", "estimates.json"), encoding="utf-8"))
labels = ["0", "1", "2–3", "4–7", "≥8"]
x = np.arange(5)
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw={"wspace": 0.38})

ax = axes[0]
coef = np.r_[0, [est["bins"][f"load_b{k}"]["coef"] for k in range(4)]]
se = np.r_[0, [est["bins"][f"load_b{k}"]["se"] for k in range(4)]]
mid, lo, hi = (100 * (np.exp(v) - 1) for v in (coef, coef - 1.96 * se, coef + 1.96 * se))
ax.bar(x, mid, width=0.6, color=SKY, edgecolor=BLUE, lw=0.6, zorder=2)
ax.errorbar(x[1:], mid[1:], yerr=[mid[1:] - lo[1:], hi[1:] - mid[1:]], fmt="none", ecolor=NAVY, elinewidth=0.8,
            capsize=2, zorder=3)
ax.set_ylabel("Total tarmac time (%)")
panel(ax, "a")

ax = axes[1]
for key, color, fill, name in [("risk_tarmac_2h", NAVY, SKY, "≥ 2 h"), ("risk_tarmac_3h", ORANGE, SAND, "≥ 3 h")]:
    c = 100 * np.r_[0, [est[key][f"load_b{k}"]["coef"] for k in range(4)]]
    s = 100 * np.r_[0, [est[key][f"load_b{k}"]["se"] for k in range(4)]]
    ax.fill_between(x, c - 1.96 * s, c + 1.96 * s, color=fill, alpha=0.5, lw=0, zorder=1)
    ax.plot(x, c, "-o", color=color, ms=3, mfc="white", mew=1.0, zorder=3, label=name)
ax.axhline(0, color="#999999", lw=0.5)
ax.set_yticks([0, 4, 8, 12, 16])
ax.legend(loc="upper left")
ax.set_ylabel("Longest tarmac period (pp)")
panel(ax, "b")

ax = axes[2]
cal = rob["oos_2024_to_2025"]["calibration"]
obs = 100 * np.array([c["observed"] for c in cal])
num = np.array([c["n"] for c in cal])
err = 196 * np.sqrt(obs / 100 * (1 - obs / 100) / num)
ax.bar(x, obs, width=0.6, color=LIGHT, edgecolor="#9aa5b1", lw=0.6, zorder=2, label="Observed")
ax.errorbar(x, obs, yerr=err, fmt="none", ecolor="#7d8995", elinewidth=0.8, capsize=2, zorder=3)
ax.plot(x, [100 * c["predicted"] for c in cal], "-o", color=NAVY, ms=3, zorder=4, label="With load")
ax.plot(x, [100 * c["predicted_without"] for c in cal], "--s", color=ORANGE, ms=2.8, mfc="white", mew=1.0, zorder=4,
        label="Without load")
ax.legend(loc="upper left")
ax.set_ylabel("Share ≥ 2 h in 2025 (%)")
panel(ax, "c")
for ax in axes:
    ax.set_xticks(x, labels)
fig.supxlabel("Diverted arrivals at the alternate in the previous 60 min", fontsize=8, y=-0.05)
save(fig, "dose_response")
