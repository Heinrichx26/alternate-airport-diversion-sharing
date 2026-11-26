"""Benchmark allocation rules against exact optima and method families from the literature.

Families evaluated under the fitted congestion model of allocation.py:
  static      single-flight ranking on flying time and empty-airport tarmac time
  leastload   join the least-loaded candidate, ties broken by time
  central{K}  centralized assignment minimizing flying + empty-airport tarmac time with a rolling hourly cap K
  opt{lam}    exact minimum of T + lam * R (mixed-integer program, HiGHS)
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import highspy
import numpy as np
import pandas as pd

from allocation import KM_PER_MIN, PROC, ROOT, WINDOW, Event, build_inputs, fit_model, tarmac_increment


class Bench(Event):
    def own_window(self, i):
        return [j for j in range(i) if self.t[i] - self.t[j] <= WINDOW]

    def bg_count(self, i, alt):
        bg = self.background.get(alt)
        t = self.t[i]
        return 0 if bg is None else int(np.sum((bg < t) & (bg >= t - WINDOW)))

    def parts(self, i, alt, m):
        ground = float(np.exp(self.level + self.systematic(i, alt, m)) * self.model["smear"])
        fly = self.g.dist_map.iloc[i][alt] / KM_PER_MIN
        return ground, fly, tarmac_increment(m, self.model["tarmac"])

    def static(self):
        return [min(self.cand[i], key=lambda a: sum(self.parts(i, a, 0)[:2])) for i in range(len(self.g))]

    def leastload(self):
        assign = []
        for i in range(len(self.g)):
            assign.append(min(self.cand[i], key=lambda a: (self.load(i, a, assign), sum(self.parts(i, a, 0)[:2]))))
        return assign

    def _solve(self, build, time_limit, gap, start=None):
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("mip_rel_gap", float(gap))
        var, start_cols = build(h, start)
        if start_cols is not None:
            sol = highspy.HighsSolution()
            sol.col_value = start_cols
            sol.value_valid = True
            h.setSolution(sol)
        start = time.time()
        h.run()
        info = h.getInfo()
        status = h.modelStatusToString(h.getModelStatus())
        sol = h.getSolution().col_value
        assign = []
        for i in range(len(self.g)):
            vals = [(sol[var[(i, a)]], a) for a in self.cand[i]]
            assign.append(max(vals)[1])
        return assign, {"status": status, "gap": float(info.mip_gap), "obj": float(info.objective_function_value),
                        "bound": float(info.mip_dual_bound), "sec": time.time() - start}

    def exact(self, lam, time_limit=120, gap=1e-4, start=None):
        n = len(self.g)
        windows = [self.own_window(i) for i in range(n)]

        def build(h, start):
            inf = highspy.kHighsInf
            var, cols = {}, 0
            values = []
            start_load = {}
            if start is not None:
                for i in range(n):
                    start_load[i] = self.load(i, start[i], start[:i])
            for i in range(n):
                for a in self.cand[i]:
                    h.addVar(0, 1)
                    var[(i, a)] = cols
                    values.append(1.0 if start is not None and start[i] == a else 0.0)
                    cols += 1
            for i in range(n):
                for a in self.cand[i]:
                    bg = self.bg_count(i, a)
                    own = [j for j in windows[i] if a in self.cand[j]]
                    top = bg + len(own)
                    idx = []
                    for m in range(bg, top + 1):
                        ground, fly, risk = self.parts(i, a, m)
                        h.addVar(0, 1)
                        h.changeColCost(cols, ground + fly + lam * risk)
                        idx.append((cols, m))
                        values.append(1.0 if start is not None and start[i] == a and start_load[i] == m else 0.0)
                        cols += 1
                    h.addRow(0, 0, len(idx) + 1, [c for c, _ in idx] + [var[(i, a)]], [1.0] * len(idx) + [-1.0])
                    cidx = [c for c, _ in idx] + [var[(j, a)] for j in own] + [var[(i, a)]]
                    cval = [float(m) for _, m in idx] + [-1.0] * len(own) + [-float(top)]
                    h.addRow(float(bg - top), inf, len(cidx), cidx, cval)
                h.addRow(1, 1, len(self.cand[i]), [var[(i, a)] for a in self.cand[i]], [1.0] * len(self.cand[i]))
            for c in range(cols):
                h.changeColIntegrality(c, highspy.HighsVarType.kInteger)
            return var, (values if start is not None else None)

        return self._solve(build, time_limit, gap, start)

    def exact_tight(self, lam, time_limit=120, gap=1e-4, start=None):
        """Threshold formulation: cost = c(bg) x_ia + sum_{m>bg} [c(m)-c(m-1)] w_iam, with w_iam = 1 when flight i
        uses airport a and meets load >= m. Pairwise cuts w_ia,bg+1 >= x_ia + x_ja - 1 tighten the first threshold."""
        n = len(self.g)
        windows = [self.own_window(i) for i in range(n)]

        def build(h, start):
            inf = highspy.kHighsInf
            var, cols, values = {}, 0, []
            start_load = {i: self.load(i, start[i], start[:i]) for i in range(n)} if start is not None else {}
            for i in range(n):
                for a in self.cand[i]:
                    h.addVar(0, 1)
                    var[(i, a)] = cols
                    values.append(1.0 if start is not None and start[i] == a else 0.0)
                    cols += 1
            for i in range(n):
                for a in self.cand[i]:
                    bg = self.bg_count(i, a)
                    own = [j for j in windows[i] if a in self.cand[j]]
                    top = bg + len(own)
                    cost = [sum(self.parts(i, a, m)[:2]) + lam * self.parts(i, a, m)[2] for m in range(bg, top + 1)]
                    h.changeColCost(var[(i, a)], cost[0])
                    for m in range(bg + 1, top + 1):
                        delta = cost[m - bg] - cost[m - bg - 1]
                        h.addVar(0, 1)
                        w = cols
                        h.changeColCost(w, max(delta, 0.0))
                        values.append(1.0 if start is not None and start[i] == a and start_load[i] >= m else 0.0)
                        cols += 1
                        span = top - m + 1
                        cidx = [var[(j, a)] for j in own] + [w, var[(i, a)]]
                        cval = [1.0] * len(own) + [-float(span), float(top)]
                        h.addRow(-inf, float(m - 1 - bg + top), len(cidx), cidx, cval)
                        if m == bg + 1:
                            for j in own:
                                h.addRow(-1.0, inf, 3, [w, var[(i, a)], var[(j, a)]], [1.0, -1.0, -1.0])
                        h.addRow(-inf, 0.0, 2, [w, var[(i, a)]], [1.0, -1.0])
                h.addRow(1, 1, len(self.cand[i]), [var[(i, a)] for a in self.cand[i]], [1.0] * len(self.cand[i]))
            for c in range(cols):
                h.changeColIntegrality(c, highspy.HighsVarType.kInteger)
            return var, (values if start is not None else None)

        return self._solve(build, time_limit, gap, start)

    def central(self, cap, time_limit=120, gap=1e-4, start=None):
        n = len(self.g)
        windows = [self.own_window(i) for i in range(n)]
        penalty = 1e5

        def build(h, start):
            inf = highspy.kHighsInf
            var, cols = {}, 0
            values = []
            for i in range(n):
                for a in self.cand[i]:
                    ground, fly, _ = self.parts(i, a, 0)
                    h.addVar(0, 1)
                    h.changeColCost(cols, ground + fly)
                    h.changeColIntegrality(cols, highspy.HighsVarType.kInteger)
                    var[(i, a)] = cols
                    values.append(1.0 if start is not None and start[i] == a else 0.0)
                    cols += 1
            for i in range(n):
                h.addRow(1, 1, len(self.cand[i]), [var[(i, a)] for a in self.cand[i]], [1.0] * len(self.cand[i]))
                for a in self.cand[i]:
                    bg = self.bg_count(i, a)
                    own = [j for j in windows[i] if a in self.cand[j]]
                    big = bg + len(own)
                    h.addVar(0, inf)
                    h.changeColCost(cols, penalty)
                    slack = cols
                    if start is not None:
                        used = bg + sum(1 for j in own if start[j] == a)
                        rhs = cap - 1 + big * (0 if start[i] == a else 1)
                        values.append(float(max(0, used - rhs)))
                    cols += 1
                    cidx = [var[(j, a)] for j in own] + [var[(i, a)], slack]
                    cval = [1.0] * len(own) + [float(big), -1.0]
                    h.addRow(-inf, float(cap - 1 + big - bg), len(cidx), cidx, cval)
            return var, (values if start is not None else None)

        return self._solve(build, time_limit, gap, start)


def run_event(args):
    g, background, model, beta_load, lambdas, caps, time_limit = args
    ev = Bench(g, background, model, [], beta_load)
    ev.cand = [list(c) for c in ev.g.cand_list]
    observed = list(ev.g.Div1Airport)
    out = {"event": int(g.event.iloc[0]), "n": len(g)}
    informed = ev.informed()
    rules = [("observed", observed), ("informed", informed), ("static", ev.static()), ("leastload", ev.leastload())]
    priced = {l: ev.priced(l) for l in lambdas if l > 0}
    rules += [(f"priced{int(l)}", a) for l, a in priced.items()]
    for k in caps:
        start = ev.informed_capped(k)
        try:
            assign, info = ev.central(k, time_limit, start=start)
        except MemoryError:
            assign, info = start, {"status": "Memory"}
        rules.append((f"central{k}", assign))
        out[f"central{k}_status"] = info["status"]
    for lam in [0.0] + [l for l in lambdas if l > 0]:
        pool = [observed, informed] + list(priced.values())
        start = min(pool, key=lambda a: (lambda m: m["total"] + lam * m["tarmac2h"])(ev.evaluate(a)))
        try:
            assign, info = ev.exact(lam, time_limit, start=start)
        except MemoryError:
            metrics = ev.evaluate(start)
            value = metrics["total"] + lam * metrics["tarmac2h"]
            assign, info = start, {"status": "Memory", "gap": float("nan"), "bound": float("nan"), "obj": value,
                                   "sec": float("nan")}
        name = f"opt{int(lam)}"
        rules.append((name, assign))
        out.update({f"{name}_status": info["status"], f"{name}_gap": info["gap"], f"{name}_bound": info["bound"],
                    f"{name}_obj": info["obj"], f"{name}_sec": info["sec"]})
    for name, assign in rules:
        for key, val in ev.evaluate(assign).items():
            out[f"{name}_{key}"] = val
        out[f"{name}_moved"] = int(sum(a != b for a, b in zip(assign, observed)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-size", type=int, default=10)
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--lambdas", default="1200,3000")
    parser.add_argument("--caps", default="4")
    parser.add_argument("--time-limit", type=float, default=120)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", default="benchmark")
    parser.add_argument("--large", type=int, default=40)
    parser.add_argument("--large-workers", type=int, default=8)
    args = parser.parse_args()
    div = pd.read_csv(os.path.join(PROC, "diversions_prepared.csv.gz"), parse_dates=["on_utc"], low_memory=False)
    airports = pd.read_csv(os.path.join(PROC, "airports_used.csv"), index_col=0)
    model = fit_model(div)
    beta_load = model["beta"]["log_load"]
    tasks = build_inputs(div, airports, model, args.min_size, 0, 100, 1.25, "window")
    if args.max_events:
        sizes = div[div.event_size >= args.min_size].groupby("event").size().sort_values(ascending=False)
        half = args.max_events // 2
        keep = set(sizes.index[:half]) | set(sizes.iloc[half:].sample(args.max_events - half, random_state=1).index)
        tasks = [t for t in tasks if t[0].event.iloc[0] in keep]
    lambdas = [float(v) for v in args.lambdas.split(",") if v]
    caps = [int(v) for v in args.caps.split(",") if v]
    tasks = [(g, bg, m, beta_load, lambdas, caps, args.time_limit) for g, bg, m in tasks]
    out = os.path.join(ROOT, "results", args.out)
    chunks = os.path.join(out, "chunks")
    os.makedirs(chunks, exist_ok=True)
    done = {int(f[6:-5]) for f in os.listdir(chunks) if f.startswith("event_")}
    tasks = [t for t in tasks if int(t[0].event.iloc[0]) not in done]
    tasks.sort(key=lambda t: -len(t[0]))
    workers = args.workers or max(1, (os.cpu_count() or 2) - 4)
    phases = [([t for t in tasks if len(t[0]) >= args.large], min(workers, args.large_workers)),
              ([t for t in tasks if len(t[0]) < args.large], workers)]
    for batch, nworkers in phases:
        if not batch:
            continue
        with ProcessPoolExecutor(max_workers=nworkers) as pool:
            futures = [pool.submit(run_event, t) for t in batch]
            for count, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                with open(os.path.join(chunks, f"event_{row['event']}.json"), "w", encoding="utf-8") as handle:
                    json.dump(row, handle)
                print(f"{count}/{len(batch)} event {row['event']} n={row['n']}", flush=True)
    rows = [json.load(open(os.path.join(chunks, f), encoding="utf-8")) for f in os.listdir(chunks)]
    table = pd.DataFrame(rows).sort_values("n", ascending=False)
    table.to_csv(os.path.join(out, "events.csv"), index=False)
    print(table.filter(like="status").apply(pd.Series.value_counts).to_string())
    names = sorted({c.rsplit("_", 1)[0] for c in table.columns if c.endswith("_total")})
    summary = {"events": len(table), "flights": int(table.n.sum())}
    for name in names:
        summary[name] = {k: float(table[f"{name}_{k}"].sum()) for k in ["total", "fly", "ground", "tarmac2h", "moved"]}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    base = summary["observed"]
    for name in names:
        s = summary[name]
        print(f"{name:12s} time {100 * (s['total'] / base['total'] - 1):7.2f}%  "
              f"risk {100 * (s['tarmac2h'] / base['tarmac2h'] - 1):7.2f}%  moved {100 * s['moved'] / summary['flights']:5.1f}%")


if __name__ == "__main__":
    main()
