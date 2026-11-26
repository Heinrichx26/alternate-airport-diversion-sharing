"""Descriptive statistics and empirical inputs for the concentration-threshold analysis."""
import itertools
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
KM_PER_MIN = 800 / 60


def main():
    cols = ["FlightDate", "Dest", "Div1Airport", "Div1TotalGTime", "Div1LongestGTime", "DivAirportLandings", "prior60",
            "event", "event_size", "dist_dest_alt_km", "carrier_present", "alt_ops_hour", "Reporting_Airline"]
    div = pd.read_csv(os.path.join(PROC, "diversions_prepared.csv.gz"), usecols=cols, low_memory=False)
    one = div[div.DivAirportLandings == 1]
    est = json.load(open(os.path.join(ROOT, "results", "congestion", "estimates.json"), encoding="utf-8"))
    beta = est["event_alt_fe"]["log_load"]["coef"]
    out = {"rows": len(div), "events": int(div.event.nunique()), "dest_airports": int(div.Dest.nunique()),
           "alt_airports": int(div.Div1Airport.nunique()), "carriers": int(div.Reporting_Airline.nunique()),
           "first_date": div.FlightDate.min(), "last_date": div.FlightDate.max(),
           "share_flights_events_ge10": float((div.event_size >= 10).mean()),
           "events_ge10": int(div.loc[div.event_size >= 10, "event"].nunique()),
           "events_ge3": int(div.loc[div.event_size >= 3, "event"].nunique()),
           "max_event": int(div.event_size.max())}
    for name, ser in {"ground": one.Div1TotalGTime, "tarmac": one.Div1LongestGTime, "load": one.prior60,
                      "dist": one.dist_dest_alt_km, "event_size": div.drop_duplicates("event").event_size}.items():
        out[name] = {"mean": float(ser.mean()), "median": float(ser.median()), "p90": float(ser.quantile(0.9)),
                     "max": float(ser.max())}
    out["share_tarmac2h"] = float((one.Div1LongestGTime >= 120).mean())
    out["share_tarmac3h"] = float((one.Div1LongestGTime >= 180).mean())
    out["share_load_ge4"] = float((one.prior60 >= 4).mean())
    out["share_present"] = float(one.carrier_present.mean())
    g0 = float(one.loc[one.prior60 == 0, "Div1TotalGTime"].median())
    out["g0_median"] = g0
    out["beta"] = beta
    rows = []
    for _, g in div[div.event_size >= 10].groupby("event"):
        dist = g.groupby("Div1Airport").dist_dest_alt_km.first()
        for a, b in itertools.combinations(dist.index, 2):
            rows.append(abs(dist[a] - dist[b]) / KM_PER_MIN)
    gap = pd.Series(rows, dtype=float)
    rho = gap / g0
    nbar = (1 + rho) ** (1 / beta) - 1
    out["pairs"] = len(gap)
    out["gap_median_min"] = float(gap.median())
    out["nbar_median"] = float(nbar.median())
    out["share_nbar_ge4"] = float((nbar >= 4).mean())
    out["share_nbar_ge8"] = float((nbar >= 8).mean())
    res = os.path.join(ROOT, "results", "describe")
    os.makedirs(res, exist_ok=True)
    pd.DataFrame({"gap_min": gap, "rho": rho, "nbar": nbar}).to_csv(os.path.join(res, "pair_gaps.csv"), index=False)
    with open(os.path.join(res, "describe.json"), "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
