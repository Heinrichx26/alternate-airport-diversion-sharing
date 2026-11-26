"""Numerical check of the sequential-choice optimality propositions on random homogeneous instances."""
import itertools
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PI = [0.0063, 0.0172, 0.0172, 0.0449, 0.0449, 0.0449, 0.0449, 0.0960]


def pi(n):
    return 0.0 if n == 0 else PI[min(n, 8) - 1]


def cost(loads, f, g, beta, lam):
    total = 0.0
    for a, n in enumerate(loads):
        total += sum(f[a] + g[a] * (1 + k) ** beta + lam * pi(k) for k in range(n))
    return total


def greedy(N, f, g, beta, lam):
    loads = [0] * len(f)
    for _ in range(N):
        a = min(range(len(f)), key=lambda j: f[j] + g[j] * (1 + loads[j]) ** beta + lam * pi(loads[j]))
        loads[a] += 1
    return loads


def main():
    rng = np.random.default_rng(7)
    worst = 0.0
    trials = 0
    for _ in range(400):
        m = int(rng.integers(2, 5))
        N = int(rng.integers(3, 16))
        f = rng.uniform(10, 90, m)
        g = rng.uniform(15, 60, m)
        beta = rng.uniform(0.05, 0.4)
        lam = float(rng.choice([0, 60, 600, 3000]))
        best = min(cost(v, f, g, beta, lam) for v in itertools.product(range(N + 1), repeat=m) if sum(v) == N)
        gap = cost(greedy(N, f, g, beta, lam), f, g, beta, lam) / best - 1
        worst = max(worst, gap)
        trials += 1
    out = {"trials": trials, "max_relative_gap": worst}
    os.makedirs(os.path.join(ROOT, "results", "theory"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "theory", "greedy_check.json"), "w"), indent=2)
    print(out)


if __name__ == "__main__":
    main()
