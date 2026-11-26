"""Counterfactual alternate assignment within diversion events.

Policies compared under one fitted ground-time model:
observed assignment, informed sequential choice (each flight sees current alternate loads), coordinated assignment
(local search on total cost, started from the informed solution).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm

from congestion import demean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
KM_PER_MIN = 800 / 60
WINDOW = 60
TARMAC_BINS = [(1, 1), (2, 3), (4, 7), (8, 10**6)]


def fit_model(div):
    data = div[(div.DivAirportLandings == 1) & (div.event_size >= 3)].copy()
    data = data[data.groupby("event").Div1Airport.transform("nunique") >= 2]
    data["y"] = np.log(data.Div1TotalGTime.clip(lower=5))
    data["log_load"] = np.log1p(data.prior60)
    data["present"] = data.carrier_present.astype(float)
    data["log_ops"] = np.log1p(data.alt_ops_hour)
    xs = ["log_load", "present", "log_ops"]
    dm = demean(data, ["y"] + xs, ["event", "Div1Airport"])
    fit = sm.OLS(dm.y, dm[xs]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(data.event)[0]})
    resid = data.y - data[xs].to_numpy() @ fit.params.to_numpy()
    alt_fe = pd.Series(0.0, index=data.Div1Airport.unique())
    ev_fe = pd.Series(0.0, index=data.event.unique())
    for _ in range(200):
        ev_fe = (resid - data.Div1Airport.map(alt_fe)).groupby(data.event).mean()
        alt_fe = (resid - data.event.map(ev_fe)).groupby(data.Div1Airport).mean()
    eps = resid - data.event.map(ev_fe) - data.Div1Airport.map(alt_fe)
    lpm_x = []
    for k, (lo, hi) in enumerate(TARMAC_BINS):
        data[f"b{k}"] = ((data.prior60 >= lo) & (data.prior60 <= hi)).astype(float)
        lpm_x.append(f"b{k}")
    data["t2"] = (data.Div1LongestGTime >= 120).astype(float)
    dm2 = demean(data, ["t2"] + lpm_x, ["event"])
    tarmac = sm.OLS(dm2.t2, dm2[lpm_x]).fit().params.to_numpy()
    return {"beta": fit.params.to_dict(), "se": fit.bse.to_dict(), "alt_fe": alt_fe.to_dict(),
            "smear": float(np.mean(np.exp(eps))), "tarmac": tarmac.tolist(), "tarmac_base": float(data.t2.mean())}


def tarmac_increment(load, coefs):
    for k, (lo, hi) in enumerate(TARMAC_BINS):
        if lo <= load <= hi:
            return coefs[k]
    return 0.0


class Event:
    def __init__(self, g, background, model, candidates, beta_load):
        self.g = g.sort_values("on_utc").reset_index(drop=True)
        self.t = self.g.on_utc.values.astype("datetime64[m]").astype("int64")
        self.model = model
        self.beta = model["beta"]
        self.beta_load = beta_load
        self.cand = candidates
        self.background = background
        resid_level = np.log(self.g.Div1TotalGTime.clip(lower=5)) - self.g.apply(self.systematic_observed, axis=1)
        self.level = float(np.mean(resid_level))

    def systematic(self, i, alt, load):
        row = self.g.iloc[i]
        present = float(alt in row.present_set)
        ops = row.ops_map.get(alt, 0.0)
        return (self.model["alt_fe"].get(alt, 0.0) + self.beta_load * np.log1p(load)
                + self.beta["present"] * present + self.beta["log_ops"] * np.log1p(ops))

    def systematic_observed(self, row):
        return (self.model["alt_fe"].get(row.Div1Airport, 0.0) + self.beta["log_load"] * np.log1p(row.prior60)
                + self.beta["present"] * float(row.carrier_present) + self.beta["log_ops"] * np.log1p(row.alt_ops_hour))

    def load(self, i, alt, assign):
        t = self.t[i]
        own = sum(1 for j in range(i) if assign[j] == alt and t - self.t[j] <= WINDOW)
        bg = self.background.get(alt)
        extra = 0 if bg is None else int(np.sum((bg < t) & (bg >= t - WINDOW)))
        return own + extra

    def cost_one(self, i, alt, assign):
        n = self.load(i, alt, assign)
        ground = np.exp(self.level + self.systematic(i, alt, n)) * self.model["smear"]
        fly = self.g.dist_map.iloc[i][alt] / KM_PER_MIN
        return ground, fly, tarmac_increment(n, self.model["tarmac"]), n

    def evaluate(self, assign):
        ground = fly = tarmac = 0.0
        peak = 0
        for i in range(len(self.g)):
            gr, fl, ta, n = self.cost_one(i, assign[i], assign)
            ground, fly, tarmac, peak = ground + gr, fly + fl, tarmac + ta, max(peak, n + 1)
        return {"ground": ground, "fly": fly, "total": ground + fly, "tarmac2h": tarmac, "peak": peak}

    def informed(self):
        assign = []
        for i in range(len(self.g)):
            best = min(self.cand[i], key=lambda a: sum(self.cost_one(i, a, assign + [a])[:2]))
            assign.append(best)
        return assign

    def coordinated(self, start, sweeps=4):
        assign = list(start)
        current = self.evaluate(assign)["total"]
        for _ in range(sweeps):
            improved = False
            for i in range(len(self.g)):
                for alt in self.cand[i]:
                    if alt == assign[i]:
                        continue
                    trial = assign.copy()
                    trial[i] = alt
                    value = self.evaluate(trial)["total"]
                    if value < current - 1e-9:
                        assign, current, improved = trial, value, True
            if not improved:
                break
        return assign

    def capped(self, cap):
        """Keep the observed alternate unless it already received cap flights in the last 60 min; then move to the
        cheapest feasible alternate below the cap. Flights with no alternate below the cap keep the observed one."""
        assign = []
        observed = list(self.g.Div1Airport)
        for i in range(len(self.g)):
            if self.load(i, observed[i], assign) < cap:
                assign.append(observed[i])
                continue
            open_alts = [a for a in self.cand[i] if self.load(i, a, assign) < cap]
            if not open_alts:
                assign.append(observed[i])
                continue
            assign.append(min(open_alts, key=lambda a: sum(self.cost_one(i, a, assign + [a])[:2])))
        return assign

    def priced(self, lam):
        """Sequential choice on flying time + ground time + lam * tarmac-risk increment."""
        assign = []
        for i in range(len(self.g)):
            def score(a):
                gr, fl, ta, _ = self.cost_one(i, a, assign + [a])
                return gr + fl + lam * ta
            assign.append(min(self.cand[i], key=score))
        return assign

    def informed_capped(self, cap):
        """Sequential time-based choice restricted to alternates below the cap; no open alternate -> cheapest."""
        assign = []
        for i in range(len(self.g)):
            open_alts = [a for a in self.cand[i] if self.load(i, a, assign) < cap] or self.cand[i]
            assign.append(min(open_alts, key=lambda a: sum(self.cost_one(i, a, assign + [a])[:2])))
        return assign


def run_event(args):
    g, background, model, beta_load, caps, lambdas = args
    cand = list(g.cand_list)
    event = Event(g, background, model, cand, beta_load)
    observed = list(event.g.Div1Airport)
    cand_sorted = [list(c) for c in event.g.cand_list]
    event.cand = cand_sorted
    informed = event.informed()
    coordinated = event.coordinated(informed)
    out = {"event": int(g.event.iloc[0]), "dest": g.Dest.iloc[0], "n": len(g), "n_cand_mean": float(np.mean([len(c) for c in cand_sorted]))}
    out["actual_tarmac2h"] = int((g.Div1LongestGTime >= 120).sum())
    policies = [("observed", observed), ("informed", informed), ("coordinated", coordinated)]
    policies += [(f"cap{k}", event.capped(k)) for k in caps]
    policies += [(f"infcap{k}", event.informed_capped(k)) for k in caps]
    policies += [(f"priced{int(lam)}", event.priced(lam)) for lam in lambdas]
    for name, assign in policies:
        for key, val in event.evaluate(assign).items():
            out[f"{name}_{key}"] = val
        out[f"{name}_alts"] = len(set(assign))
        out[f"{name}_moved"] = int(sum(a != b for a, b in zip(assign, observed)))
    return out


def build_inputs(div, airports, model, min_size, max_events, dist_slack_km, dist_ratio, cand_mode):
    coords = airports[["latitude_deg", "longitude_deg"]]
    pres = pd.read_csv(os.path.join(PROC, "carrier_presence.csv.gz"))
    pres = pres[pres.flights >= 30]
    present = pres.groupby(["airline", "month"]).airport.apply(set).to_dict()
    ops = pd.read_csv(os.path.join(PROC, "ops_hourly.csv.gz")).set_index(["airport", "date", "hour"]).ops
    history = div.groupby(["Dest", "Div1Airport"]).size()
    on_all = div.on_utc.values.astype("datetime64[m]").astype("int64")
    events = div[div.event_size >= min_size]
    ids = events.event.unique()[:max_events] if max_events else events.event.unique()
    tasks = []
    for ev in ids:
        g = div[div.event == ev].copy()
        dest = g.Dest.iloc[0]
        pool = set(g.Div1Airport) | set(history[dest][history[dest] >= 3].index)
        pool = [a for a in pool if a in coords.index and a in model["alt_fe"]] or list(set(g.Div1Airport))
        lat0, lon0 = coords.loc[dest]
        from prepare import haversine_km
        dist = {a: float(haversine_km(lat0, lon0, *coords.loc[a])) for a in set(pool) | set(g.Div1Airport)}
        cands, pmaps, omaps = [], [], []
        for _, row in g.iterrows():
            month = row.FlightDate[:7]
            pres_set = present.get((row.Reporting_Airline, month), set())
            limit = max(dist[row.Div1Airport] + dist_slack_km, dist[row.Div1Airport] * dist_ratio)
            if cand_mode == "window":
                near_t = (g.on_utc - row.on_utc).abs() <= pd.Timedelta(minutes=WINDOW)
                local_pool = set(g.Div1Airport[near_t])
            else:
                local_pool = pool
            c = sorted({a for a in local_pool if a in pres_set and dist[a] <= limit} | {row.Div1Airport})
            cands.append(c)
            pmaps.append(pres_set)
            omaps.append({a: float(ops.get((a, row.alt_date, row.alt_hour), 0.0)) for a in c})
        g["cand_list"] = cands
        g["present_set"] = pmaps
        g["ops_map"] = omaps
        g["dist_map"] = [dist] * len(g)
        t0, t1 = g.on_utc.min(), g.on_utc.max()
        near = div[(div.event != ev) & (div.on_utc >= t0 - pd.Timedelta(minutes=WINDOW)) & (div.on_utc <= t1)]
        background = {a: near.on_utc[near.Div1Airport == a].values.astype("datetime64[m]").astype("int64")
                      for a in near.Div1Airport.unique()}
        tasks.append((g, background, model))
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-size", type=int, default=10)
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--dist-slack-km", type=float, default=100)
    parser.add_argument("--dist-ratio", type=float, default=1.25)
    parser.add_argument("--beta-scale", type=float, default=1.0)
    parser.add_argument("--tarmac-coefs", default="")
    parser.add_argument("--cand-mode", choices=["window", "history"], default="window")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--caps", default="2,3,4,6,8")
    parser.add_argument("--lambdas", default="60,240,600,1200,3000,6000")
    parser.add_argument("--out", default="allocation")
    args = parser.parse_args()
    div = pd.read_csv(os.path.join(PROC, "diversions_prepared.csv.gz"), parse_dates=["on_utc"], low_memory=False)
    airports = pd.read_csv(os.path.join(PROC, "airports_used.csv"), index_col=0)
    model = fit_model(div)
    if args.tarmac_coefs:
        model["tarmac"] = [float(v) for v in args.tarmac_coefs.split(",")]
    beta_load = model["beta"]["log_load"] * args.beta_scale
    tasks = build_inputs(div, airports, model, args.min_size, args.max_events, args.dist_slack_km, args.dist_ratio,
                         args.cand_mode)
    caps = [int(k) for k in args.caps.split(",") if k]
    lambdas = [float(v) for v in args.lambdas.split(",") if v]
    tasks = [(g, bg, m, beta_load, caps, lambdas) for g, bg, m in tasks]
    workers = args.workers or max(1, min(len(tasks), (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_event, tasks, chunksize=4))
    table = pd.DataFrame(rows)
    out = os.path.join(ROOT, "results", args.out)
    os.makedirs(out, exist_ok=True)
    table.to_csv(os.path.join(out, "events.csv"), index=False)
    summary = {"events": len(table), "flights": int(table.n.sum()), "beta_load": beta_load,
               "model_se_load": model["se"]["log_load"], "tarmac_coefs": model["tarmac"]}
    summary["actual_tarmac2h"] = int(table.actual_tarmac2h.sum())
    names = ["observed", "informed", "coordinated"] + [f"cap{k}" for k in caps] + [f"infcap{k}" for k in caps]
    names += [f"priced{int(lam)}" for lam in lambdas]
    for name in names:
        for key in ["total", "ground", "fly", "tarmac2h", "moved"]:
            summary[f"{name}_{key}"] = float(table[f"{name}_{key}"].sum())
        summary[f"{name}_peak_median"] = float(table[f"{name}_peak"].median())
        summary[f"{name}_peak_p90"] = float(table[f"{name}_peak"].quantile(0.9))
    summary["saving_informed"] = 1 - summary["informed_total"] / summary["observed_total"]
    summary["saving_coordinated"] = 1 - summary["coordinated_total"] / summary["observed_total"]
    summary["share_of_gain_from_information"] = summary["saving_informed"] / summary["saving_coordinated"] if summary["saving_coordinated"] > 0 else None
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
