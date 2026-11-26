"""Ground-time and tarmac-risk response to alternate load and its out-of-sample check (reads saved estimates)."""
import json
import os

import numpy as np

from common import RES, plt, save

est = json.load(open(os.path.join(RES, "congestion", "estimates.json"), encoding="utf-8"))
labels = ["1", "2–3", "4–7", "≥8"]
x = np.arange(4)
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
coef = np.array([est["bins"][f"load_b{k}"]["coef"] for k in range(4)])
se = np.array([est["bins"][f"load_b{k}"]["se"] for k in range(4)])
mid, lo, hi = (np.exp(v) - 1 for v in (coef, coef - 1.96 * se, coef + 1.96 * se))
axes[0].errorbar(x, 100 * mid, yerr=[100 * (mid - lo), 100 * (hi - mid)], fmt="o-", color="black", capsize=3, ms=4)
axes[0].set_ylabel("Change in total tarmac time (%)")
axes[0].set_title("(a) Total tarmac time", fontsize=9)
for key, style, name in [("risk_tarmac_2h", "o-", "≥ 2 h"), ("risk_tarmac_3h", "s--", "≥ 3 h")]:
    c = np.array([est[key][f"load_b{k}"]["coef"] for k in range(4)])
    s = np.array([est[key][f"load_b{k}"]["se"] for k in range(4)])
    axes[1].errorbar(x, 100 * c, yerr=196 * s, fmt=style, color="black", capsize=3, ms=4,
                     mfc="white" if "3h" in key else "black", label=name)
axes[1].axhline(0, color="grey", lw=0.6)
axes[1].set_ylabel("Change in probability (pp)")
axes[1].set_title("(b) Longest tarmac period", fontsize=9)
axes[1].legend(frameon=False, loc="upper left")
for ax in axes[:2]:
    ax.set_xticks(x, labels)
    ax.set_xlabel("Diverted arrivals in previous 60 min")
rob = json.load(open(os.path.join(RES, "robustness", "estimates.json"), encoding="utf-8"))
cal = rob["oos_2024_to_2025"]["calibration"]
xc = np.arange(len(cal))
obs = np.array([c["observed"] for c in cal])
num = np.array([c["n"] for c in cal])
err = 196 * np.sqrt(obs * (1 - obs) / num)
axes[2].errorbar(xc, 100 * obs, yerr=err, fmt="o", color="black", capsize=3, ms=4, label="Observed")
axes[2].plot(xc, [100 * c["predicted"] for c in cal], "s-", color="black", mfc="white", ms=4, label="Predicted with load")
axes[2].plot(xc, [100 * c["predicted_without"] for c in cal], "^:", color="grey", ms=4, label="Predicted without load")
axes[2].set_xticks(xc, ["0"] + labels)
axes[2].set_xlabel("Diverted arrivals in previous 60 min")
axes[2].set_ylabel("Share with period ≥ 2 h (%)")
axes[2].set_title("(c) 2025 flights, 2024 estimates", fontsize=9)
axes[2].legend(frameon=False, loc="upper left", fontsize=7)
fig.tight_layout()
save(fig, "dose_response")
