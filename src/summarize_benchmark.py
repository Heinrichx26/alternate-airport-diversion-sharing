"""Event-bootstrap summary of the benchmark run (reads results/benchmark/chunks; no solver is called)."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
RULES = ["informed", "static", "leastload", "central4", "priced1200", "priced3000", "opt0", "opt1200", "opt3000"]


def main(boot=2000):
    chunks = os.path.join(RES, "benchmark", "chunks")
    t = pd.DataFrame([json.load(open(os.path.join(chunks, f), encoding="utf-8")) for f in os.listdir(chunks)])
    t = t.sort_values("event").reset_index(drop=True)
    rng = np.random.default_rng(11)
    idx = [rng.integers(0, len(t), len(t)) for _ in range(boot)]
    rows = []
    for rule in RULES:
        for key, col in [("total", "total"), ("tarmac", "tarmac2h"), ("fly", "fly")]:
            num, den = t[f"{rule}_{col}"].to_numpy(), t[f"observed_{col}"].to_numpy()
            est = num.sum() / den.sum() - 1
            draws = [num[i].sum() / den[i].sum() - 1 for i in idx]
            rows.append({"rule": rule, "metric": key, "estimate": est, "lo95": np.percentile(draws, 2.5),
                         "hi95": np.percentile(draws, 97.5)})
        rows.append({"rule": rule, "metric": "moved", "estimate": t[f"{rule}_moved"].sum() / t.n.sum()})
        rows.append({"rule": rule, "metric": "peak_median", "estimate": t[f"{rule}_peak"].median()})
        rows.append({"rule": rule, "metric": "peak_p90", "estimate": t[f"{rule}_peak"].quantile(0.9)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "benchmark_summary.csv"), index=False)

    stats = {"events": len(t), "flights": int(t.n.sum())}
    for lam in [0, 1200, 3000]:
        name = f"opt{lam}"
        solved = t[f"{name}_status"] == "Optimal"
        obj = t[f"{name}_total"] + lam * t[f"{name}_tarmac2h"]
        heur = t["informed_total"] if lam == 0 else t[f"priced{lam}_total"] + lam * t[f"priced{lam}_tarmac2h"]
        bound = t[f"{name}_bound"].where(~solved, obj)
        stats[name] = {
            "optimal_events": int(solved.sum()), "optimal_flights": int(t.n[solved].sum()),
            "statuses": t[f"{name}_status"].value_counts().to_dict(),
            "rule_over_opt_solved": float(heur[solved].sum() / obj[solved].sum() - 1),
            "rule_over_opt_solved_max_event": float((heur[solved] / obj[solved] - 1).max()),
            "rule_over_opt_solved_share_exact": float(((heur[solved] / obj[solved] - 1) < 1e-6).mean()),
            "rule_over_best_all": float(heur.sum() / obj.sum() - 1),
            "rule_over_best_unsolved": float(heur[~solved].sum() / obj[~solved].sum() - 1) if (~solved).any() else 0.0,
            "rule_over_bound_all": float(heur.sum() / bound.sum() - 1),
            "max_n_solved": int(t.n[solved].max()), "min_n_unsolved": int(t.n[~solved].min()) if (~solved).any() else None,
        }
    for k in ["central4"]:
        stats[k] = {"statuses": t[f"{k}_status"].value_counts().to_dict()}
    size = pd.cut(t.n, [9, 14, 24, 39, 1000], labels=["10--14", "15--24", "25--39", "$\\ge$40"])
    groups = []
    for label, g in t.groupby(size, observed=True):
        row = {"size": label, "events": len(g), "flights": int(g.n.sum())}
        for lam in [0, 1200, 3000]:
            name = f"opt{lam}"
            obj = g[f"{name}_total"] + lam * g[f"{name}_tarmac2h"]
            heur = g["informed_total"] if lam == 0 else g[f"priced{lam}_total"] + lam * g[f"priced{lam}_tarmac2h"]
            row[f"{name}_solved"] = float((g[f"{name}_status"] == "Optimal").mean())
            row[f"{name}_gap"] = float(heur.sum() / obj.sum() - 1)
        groups.append(row)
    pd.DataFrame(groups).to_csv(os.path.join(RES, "benchmark_by_size.csv"), index=False)
    print(pd.DataFrame(groups).to_string(index=False))
    with open(os.path.join(RES, "benchmark_stats.json"), "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    print(out[out.metric.isin(["total", "tarmac"])].to_string(index=False))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
