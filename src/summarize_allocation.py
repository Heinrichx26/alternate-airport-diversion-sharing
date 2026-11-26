"""Event-bootstrap confidence intervals for allocation results across experiment settings."""
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = 2000


def ratios(table, policies):
    obs_total = table.observed_total.sum()
    obs_tarmac = table.observed_tarmac2h.sum()
    out = {"attributable_share": obs_tarmac / table.actual_tarmac2h.sum()}
    for name in policies:
        out[f"{name}_total_change"] = table[f"{name}_total"].sum() / obs_total - 1
        out[f"{name}_ground_change"] = table[f"{name}_ground"].sum() / table.observed_ground.sum() - 1
        out[f"{name}_fly_change"] = table[f"{name}_fly"].sum() / table.observed_fly.sum() - 1
        out[f"{name}_tarmac_change"] = table[f"{name}_tarmac2h"].sum() / obs_tarmac - 1
        out[f"{name}_moved_share"] = table[f"{name}_moved"].sum() / table.n.sum()
    return out


def main():
    rng = np.random.default_rng(20261126)
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "alloc_*", "events.csv"))):
        setting = os.path.basename(os.path.dirname(path))[6:]
        table = pd.read_csv(path)
        policies = [c[:-6] for c in table.columns if c.endswith("_total") and not c.startswith("observed")]
        point = ratios(table, policies)
        draws = [ratios(table.iloc[rng.integers(0, len(table), len(table))], policies) for _ in range(B)]
        draws = pd.DataFrame(draws)
        for key, value in point.items():
            rows.append({"setting": setting, "metric": key, "estimate": value,
                         "lo95": draws[key].quantile(0.025), "hi95": draws[key].quantile(0.975),
                         "events": len(table), "flights": int(table.n.sum())})
    result = pd.DataFrame(rows)
    out = os.path.join(ROOT, "results", "allocation_summary.csv")
    result.to_csv(out, index=False)
    wide = result.assign(cell=lambda d: d.estimate.map("{:+.3f}".format) + " [" + d.lo95.map("{:+.3f}".format) + ", " + d.hi95.map("{:+.3f}".format) + "]")
    print(wide.pivot(index="metric", columns="setting", values="cell").to_string())


if __name__ == "__main__":
    main()
