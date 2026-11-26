"""Extract from BTS On-Time monthly files (CSV or ZIP):
diverted flights, hourly scheduled operations per airport, and monthly carrier presence per airport.
"""
import argparse
import glob
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = ["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Tail_Number", "Origin", "Dest",
        "CRSDepTime", "DepTime", "CRSArrTime", "Distance", "Diverted", "DivAirportLandings", "DivReachedDest",
        "DivActualElapsedTime", "DivArrDelay", "DivDistance"]
LEG = ["Airport", "WheelsOn", "TotalGTime", "LongestGTime", "WheelsOff"]
WANTED = BASE + [f"Div{k}{x}" for k in (1, 2, 3) for x in LEG]
RENAME = {"Operating_Airline": "Reporting_Airline", "Flight_Number_Operating_Airline": "Flight_Number_Reporting_Airline"}


def read(path):
    if path.lower().endswith(".zip"):
        archive = zipfile.ZipFile(path)
        handle = archive.open([n for n in archive.namelist() if n.lower().endswith(".csv")][0])
    else:
        handle = path
    frame = pd.read_csv(handle, low_memory=False, usecols=lambda c: c.strip() in WANTED or c.strip() in RENAME)
    frame.columns = [RENAME.get(c.strip(), c.strip()) for c in frame.columns]
    div = frame[frame.Diverted == 1][WANTED]
    dep = pd.DataFrame({"airport": frame.Origin, "date": frame.FlightDate, "hour": frame.CRSDepTime // 100 % 24})
    arr = pd.DataFrame({"airport": frame.Dest, "date": frame.FlightDate, "hour": frame.CRSArrTime // 100 % 24})
    ops = pd.concat([dep, arr]).groupby(["airport", "date", "hour"]).size().rename("ops").reset_index()
    month = frame.FlightDate.str[:7]
    pres = pd.concat([pd.DataFrame({"airline": frame.Reporting_Airline, "airport": frame.Origin, "month": month}),
                      pd.DataFrame({"airline": frame.Reporting_Airline, "airport": frame.Dest, "month": month})])
    pres = pres.groupby(["airline", "airport", "month"]).size().rename("flights").reset_index()
    return div, ops, pres, len(frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True)
    args = parser.parse_args()
    paths = sorted(p for pattern in args.sources for p in glob.glob(pattern))
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        results = list(pool.map(read, paths))
    out = os.path.join(ROOT, "data", "processed")
    pd.concat([r[0] for r in results]).to_csv(os.path.join(out, "diversions.csv.gz"), index=False)
    pd.concat([r[1] for r in results]).to_csv(os.path.join(out, "ops_hourly.csv.gz"), index=False)
    pd.concat([r[2] for r in results]).to_csv(os.path.join(out, "carrier_presence.csv.gz"), index=False)
    print(len(paths), "files", sum(r[3] for r in results), "flights", sum(len(r[0]) for r in results), "diversions")


if __name__ == "__main__":
    main()
