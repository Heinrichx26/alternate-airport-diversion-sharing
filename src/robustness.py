"""Identification checks and out-of-sample validation of the load response.

Specifications for log total tarmac time and the two-hour risk:
  - main: event and alternate effects (as in congestion.py)
  - timing: adds elapsed minutes since the first landing of the event and the landing rank
  - event_alt: event-by-alternate effects (only flights of one event at one alternate)
  - split: load split into arrivals of the same event and arrivals of other events
Out of sample: coefficients estimated on 2024 events predict 2025 flights, with the event
level taken from the other flights of the same event (leave-one-out).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from congestion import PROC, ROOT, fe_ols

BINS = [(1, 1), (2, 3), (4, 7), (8, 1000)]


def load_split(div):
    on = div.on_utc.values.astype("datetime64[m]").astype("int64")
    total = np.zeros(len(div), dtype=int)
    own = np.zeros(len(div), dtype=int)
    ev = div.event.to_numpy()
    for _, idx in div.groupby("Div1Airport").indices.items():
        order = idx[np.argsort(on[idx], kind="stable")]
        times = on[order]
        lo = np.searchsorted(times, times - 60, side="left")
        hi = np.searchsorted(times, times, side="left")
        events = ev[order]
        for j, pos in enumerate(order):
            total[pos] = hi[j] - lo[j]
            own[pos] = int((events[lo[j]:hi[j]] == events[j]).sum())
    return total, own


def add_features(div):
    div["log_ground"] = np.log(div.Div1TotalGTime.clip(lower=5))
    div["log_load"] = np.log1p(div.prior60)
    div["log_own"] = np.log1p(div.own60)
    div["log_other"] = np.log1p(div.other60)
    div["log_ops"] = np.log1p(div.alt_ops_hour)
    div["present"] = div.carrier_present.astype(float)
    first = div.groupby("event").on_utc.transform("min")
    div["log_elapsed"] = np.log1p((div.on_utc - first).dt.total_seconds() / 60)
    div["rank"] = div.groupby("event").on_utc.rank(method="first") / div.event_size
    div["event_alt"] = div.event.astype(str) + "_" + div.Div1Airport
    for k, (lo, hi) in enumerate(BINS):
        div[f"load_b{k}"] = ((div.prior60 >= lo) & (div.prior60 <= hi)).astype(float)
    div["y2"] = div.tarmac_2h.astype(float)
    return div


def loo_event_mean(values, groups):
    s = values.groupby(groups).transform("sum")
    c = values.groupby(groups).transform("count")
    return ((s - values) / (c - 1)).where(c > 1)


def oos(train, test, est_t, est_r):
    out = {}
    b = est_t["log_load"]["coef"]
    ctrl = {k: est_t[k]["coef"] for k in ("present", "log_ops")}
    resid_t = train.log_ground - b * train.log_load - sum(ctrl[k] * train[k] for k in ctrl)
    alpha = (resid_t - resid_t.groupby(train.event).transform("mean")).groupby(train.Div1Airport).mean()
    for name, beta in (("with_load", b), ("without_load", 0.0)):
        base = test.Div1Airport.map(alpha).fillna(0) + sum(ctrl[k] * test[k] for k in ctrl)
        part = test.log_ground - base - beta * test.log_load
        level = loo_event_mean(part, test.event)
        pred = level + base + beta * test.log_load
        ok = pred.notna()
        out[f"rmse_{name}"] = float(np.sqrt(((test.log_ground - pred)[ok] ** 2).mean()))
    out["rmse_reduction"] = 1 - out["rmse_with_load"] / out["rmse_without_load"]
    theta = np.array([est_r[f"load_b{k}"]["coef"] for k in range(4)])
    inc = test[[f"load_b{k}" for k in range(4)]].to_numpy() @ theta
    rctl = {k: est_r[k]["coef"] for k in ("present", "log_ops")}
    rbase = sum(rctl[k] * test[k] for k in rctl)
    for name, use in (("with_load", 1.0), ("without_load", 0.0)):
        part = test.y2 - rbase - use * inc
        level = loo_event_mean(part, test.event)
        p = (level + rbase + use * inc).clip(0, 1)
        ok = p.notna()
        out[f"brier_{name}"] = float(((test.y2 - p)[ok] ** 2).mean())
        test = test.assign(**{f"p_{name}": p})
    out["brier_reduction"] = 1 - out["brier_with_load"] / out["brier_without_load"]
    t = test[test.p_with_load.notna()]
    t = t.assign(bin=np.select([t.prior60 == 0] + [t[f"load_b{k}"] == 1 for k in range(4)], [0, 1, 2, 3, 4]))
    cal = t.groupby("bin").agg(n=("y2", "size"), observed=("y2", "mean"), predicted=("p_with_load", "mean"),
                               predicted_without=("p_without_load", "mean"))
    out["calibration"] = cal.reset_index().to_dict(orient="records")
    out["n_test"] = int(len(t))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", default="robustness")
    args = parser.parse_args()
    div = pd.read_csv(os.path.join(PROC, "diversions_prepared.csv.gz"), parse_dates=["on_utc"], low_memory=False)
    total, own = load_split(div)
    res = {"load_check_max_abs_diff": int(np.abs(total - div.prior60.to_numpy()).max())}
    div["own60"] = own
    div["other60"] = total - own
    div = div[(div.DivAirportLandings == 1) | div.second_diversion]
    div = div[div.event_size >= 3]
    div = div[div.groupby("event").Div1Airport.transform("nunique") >= 2].copy()
    div = add_features(div)
    one = div[div.DivAirportLandings == 1].copy()
    if args.smoke:
        keep = one.event.drop_duplicates().sample(frac=0.3, random_state=1)
        one = one[one.event.isin(keep)]
    bins = [f"load_b{k}" for k in range(4)]
    ctl = ["present", "log_ops"]
    specs = {
        "main": (["log_load"], ["event", "Div1Airport"]),
        "timing": (["log_load", "log_elapsed", "rank"], ["event", "Div1Airport"]),
        "event_alt": (["log_load"], ["event_alt"]),
        "split": (["log_own", "log_other"], ["event", "Div1Airport"]),
    }
    for name, (xs, fe) in specs.items():
        res[f"ground_{name}"] = fe_ols(one, "log_ground", xs + ctl, fe, "event")
    rspecs = {
        "main": (bins, ["event"]),
        "timing": (bins + ["log_elapsed", "rank"], ["event"]),
        "event_alt": (bins, ["event_alt"]),
    }
    for name, (xs, fe) in rspecs.items():
        res[f"risk_{name}"] = fe_ols(one, "y2", xs + ctl, fe, "event")
    res["other_load_share"] = {"mean_other": float(one.other60.mean()), "mean_total": float(one.prior60.mean()),
                               "share_other_positive": float((one.other60 > 0).mean())}
    year = one.on_utc.dt.year
    for y in (2024, 2025):
        part = one[year == y]
        res[f"ground_{y}"] = fe_ols(part, "log_ground", ["log_load"] + ctl, ["event", "Div1Airport"], "event")
        res[f"risk_{y}"] = fe_ols(part, "y2", bins + ctl, ["event"], "event")
    train, test = one[year == 2024], one[year == 2025]
    res["oos_2024_to_2025"] = oos(train, test.copy(), res["ground_2024"], res["risk_2024"])
    out = os.path.join(ROOT, "results", args.out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "estimates.json"), "w", encoding="utf-8") as handle:
        json.dump(res, handle, indent=2)
    for key, val in res.items():
        if isinstance(val, dict) and "n" in val:
            terms = {k: f"{v['coef']:.4f} ({v['se']:.4f})" for k, v in val.items() if isinstance(v, dict)}
            print(key, val["n"], terms)
        else:
            print(key, json.dumps(val)[:700])


if __name__ == "__main__":
    main()
