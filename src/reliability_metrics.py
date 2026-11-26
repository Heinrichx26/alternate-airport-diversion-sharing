"""Event-level reliability of each allocation rule (reads saved event tables; no allocation is rerun).

For event e with congestion-related risk R_e (sum of load-induced probabilities of a tarmac delay of
at least two hours), 1 - exp(-R_e) is a lower bound on the probability of at least one such delay
when flights fail independently. The tail measure is the mean R_e over the worst 10% of events.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
RULES = ["observed", "static", "leastload", "central4", "informed", "opt0", "priced1200", "opt1200", "priced3000",
         "opt3000", "cap4"]


def metrics(r):
    tail = np.sort(r)[::-1][: max(1, int(np.ceil(0.1 * len(r))))]
    return {"p_any": float(np.mean(1 - np.exp(-r))), "cvar90": float(tail.mean()), "share_ge_half": float(np.mean(r >= 0.5))}


def main(boot=2000):
    bench = pd.read_csv(os.path.join(RES, "benchmark", "events.csv"))
    alloc = pd.read_csv(os.path.join(RES, "alloc_main", "events.csv"))[["event", "cap4_tarmac2h", "observed_tarmac2h"]]
    t = bench.merge(alloc.rename(columns={"observed_tarmac2h": "obs_check"}), on="event")
    assert np.allclose(t.obs_check, t.observed_tarmac2h)
    t = t.sort_values("event").reset_index(drop=True)
    rng = np.random.default_rng(13)
    idx = [rng.integers(0, len(t), len(t)) for _ in range(boot)]
    rows = []
    for rule in RULES:
        r = t[f"{rule}_tarmac2h"].to_numpy()
        est = metrics(r)
        draws = [metrics(r[i]) for i in idx]
        for key, val in est.items():
            vals = [d[key] for d in draws]
            rows.append({"rule": rule, "metric": key, "estimate": val, "lo95": float(np.percentile(vals, 2.5)),
                         "hi95": float(np.percentile(vals, 97.5))})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "reliability_metrics.csv"), index=False)
    wide = out.pivot(index="rule", columns="metric", values="estimate").loc[RULES]
    print(wide.round(4).to_string())
    with open(os.path.join(RES, "reliability_metrics.json"), "w", encoding="utf-8") as handle:
        json.dump({"events": len(t)}, handle)


if __name__ == "__main__":
    main()
