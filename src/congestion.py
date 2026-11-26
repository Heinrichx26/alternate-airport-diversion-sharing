"""Within-event estimates of how alternate-airport load changes ground time and adverse outcomes."""
import argparse
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")


def demean(frame, columns, groups, tol=1e-8, max_iter=500):
    values = frame[columns].to_numpy(dtype=float).copy()
    codes = [pd.factorize(frame[g])[0] for g in groups]
    for _ in range(max_iter):
        delta = 0.0
        for code in codes:
            counts = np.bincount(code)
            for j in range(values.shape[1]):
                means = np.bincount(code, weights=values[:, j]) / counts
                values[:, j] -= means[code]
                delta = max(delta, np.abs(means).max())
        if delta < tol:
            break
    return pd.DataFrame(values, columns=columns, index=frame.index)


def fe_ols(frame, y, xs, groups, cluster):
    data = frame.dropna(subset=[y] + xs)
    dm = demean(data, [y] + xs, groups)
    model = sm.OLS(dm[y], dm[xs]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(data[cluster])[0]})
    return {x: {"coef": float(model.params[x]), "se": float(model.bse[x]), "p": float(model.pvalues[x])} for x in xs} | {"n": int(len(data))}


def placebo_load(div, lag_min):
    on = div.on_utc.values.astype("datetime64[m]").astype("int64")
    out = np.zeros(len(div), dtype=int)
    for _, idx in div.groupby("Div1Airport").indices.items():
        times = np.sort(on[idx])
        ref = on[idx] - lag_min
        out[idx] = np.searchsorted(times, ref, side="left") - np.searchsorted(times, ref - 60, side="left")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-event", type=int, default=3)
    parser.add_argument("--out", default="congestion")
    args = parser.parse_args()
    div = pd.read_csv(os.path.join(PROC, "diversions_prepared.csv.gz"), parse_dates=["on_utc"], low_memory=False)
    div["placebo60"] = placebo_load(div, 1440)
    div = div[(div.DivAirportLandings == 1) | div.second_diversion]
    div = div[div.event_size >= args.min_event]
    div = div[div.groupby("event").Div1Airport.transform("nunique") >= 2].copy()
    div["log_ground"] = np.log(div.Div1TotalGTime.clip(lower=5))
    div["log_load"] = np.log1p(div.prior60)
    div["log_placebo"] = np.log1p(div.placebo60)
    div["log_ops"] = np.log1p(div.alt_ops_hour)
    div["load_x_small"] = div.log_load * (div.alt_ops_hour < div.alt_ops_hour.median())
    div["present"] = div.carrier_present.astype(float)
    for k, (lo, hi) in enumerate([(1, 1), (2, 3), (4, 7), (8, 1000)]):
        div[f"load_b{k}"] = ((div.prior60 >= lo) & (div.prior60 <= hi)).astype(float)
    bins = [f"load_b{k}" for k in range(4)]
    one = div[div.DivAirportLandings == 1]
    res = {"sample": {"flights": int(len(div)), "events": int(div.event.nunique()), "alternates": int(div.Div1Airport.nunique())}}
    res["event_fe"] = fe_ols(one, "log_ground", ["log_load", "present", "log_ops"], ["event"], "event")
    res["event_alt_fe"] = fe_ols(one, "log_ground", ["log_load", "present", "log_ops"], ["event", "Div1Airport"], "event")
    res["bins"] = fe_ols(one, "log_ground", bins + ["present", "log_ops"], ["event", "Div1Airport"], "event")
    res["small_alternates"] = fe_ols(one, "log_ground", ["log_load", "load_x_small", "present", "log_ops"], ["event", "Div1Airport"], "event")
    res["placebo"] = fe_ols(one, "log_ground", ["log_load", "log_placebo", "present", "log_ops"], ["event", "Div1Airport"], "event")
    for outcome in ["tarmac_2h", "tarmac_3h", "not_reached"]:
        one_o = one.assign(y=one[outcome].astype(float))
        res[f"risk_{outcome}"] = fe_ols(one_o, "y", bins + ["present", "log_ops"], ["event"], "event")
        res[f"risk_{outcome}"]["base_rate"] = float(one_o.y.mean())
    div_o = div.assign(y=div.second_diversion.astype(float))
    res["risk_second_diversion"] = fe_ols(div_o, "y", bins + ["present", "log_ops"], ["event"], "event")
    res["risk_second_diversion"]["base_rate"] = float(div_o.y.mean())
    out = os.path.join(ROOT, "results", args.out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "estimates.json"), "w", encoding="utf-8") as handle:
        json.dump(res, handle, indent=2)
    for key, val in res.items():
        if key == "sample":
            print(key, val)
            continue
        terms = {k: f"{v['coef']:.3f} ({v['se']:.3f})" for k, v in val.items() if isinstance(v, dict)}
        print(key, val.get("n"), terms, f"base={val['base_rate']:.4f}" if "base_rate" in val else "")


if __name__ == "__main__":
    main()
