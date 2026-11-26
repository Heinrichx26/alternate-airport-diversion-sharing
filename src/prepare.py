"""Build the analysis table of diverted flights: UTC times, diversion events, alternate loads, carrier presence, outcomes."""
import os

import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
EVENT_GAP_MIN = 60
PRESENCE_MIN_FLIGHTS = 30


def airport_table(codes):
    table = pd.read_csv(os.path.join(ROOT, "data", "raw", "airports", "airports.csv"),
                        usecols=["iata_code", "latitude_deg", "longitude_deg", "type"])
    table = table[table.iata_code.isin(codes)].drop_duplicates("iata_code").set_index("iata_code")
    finder = TimezoneFinder()
    table["tz"] = [finder.timezone_at(lng=lon, lat=lat) for lat, lon in zip(table.latitude_deg, table.longitude_deg)]
    return table


def to_utc(dates, hhmm, zones):
    value = hhmm.fillna(0).astype(int) % 2400
    local = pd.to_datetime(dates) + pd.to_timedelta(value // 100 * 60 + value % 100, unit="m")
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns, UTC]")
    for zone in zones.dropna().unique():
        sel = zones == zone
        out[sel] = local[sel].dt.tz_localize(zone, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    return out.where(hhmm.notna())


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlam = p2 - p1, np.radians(lon2 - lon1)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(h))


def main():
    div = pd.read_csv(os.path.join(PROC, "diversions.csv.gz"), low_memory=False)
    div = div.dropna(subset=["Div1Airport", "Div1WheelsOn", "Div1TotalGTime", "DepTime"]).reset_index(drop=True)
    airports = airport_table(set(div.Origin) | set(div.Dest) | set(div.Div1Airport))
    div = div[div.Origin.isin(airports.index) & div.Dest.isin(airports.index) & div.Div1Airport.isin(airports.index)].copy()
    div["dep_utc"] = to_utc(div.FlightDate, div.DepTime, div.Origin.map(airports.tz))
    div["on_utc"] = to_utc(div.FlightDate, div.Div1WheelsOn, div.Div1Airport.map(airports.tz))
    early = div.on_utc < div.dep_utc - pd.Timedelta(hours=1)
    div.loc[early, "on_utc"] += pd.Timedelta(days=1)
    div = div[(div.on_utc - div.dep_utc) < pd.Timedelta(hours=16)].copy()
    div["off_utc"] = div.on_utc + pd.to_timedelta(div.Div1TotalGTime, unit="m")
    div["alt_local"] = [t.tz_convert(z) for t, z in zip(div.on_utc, div.Div1Airport.map(airports.tz))]
    div["alt_date"] = [t.strftime("%Y-%m-%d") for t in div.alt_local]
    div["alt_hour"] = [t.hour for t in div.alt_local]
    div = div.drop(columns="alt_local")
    div["dist_dest_alt_km"] = haversine_km(div.Dest.map(airports.latitude_deg), div.Dest.map(airports.longitude_deg),
                                           div.Div1Airport.map(airports.latitude_deg), div.Div1Airport.map(airports.longitude_deg))
    div = div.sort_values(["Dest", "on_utc"])
    gap = div.groupby("Dest").on_utc.diff() > pd.Timedelta(minutes=EVENT_GAP_MIN)
    first = div.Dest.ne(div.Dest.shift())
    div["event"] = (gap | first).cumsum()
    div["event_size"] = div.event.map(div.event.value_counts())
    on = div.on_utc.values.astype("datetime64[m]").astype("int64")
    off = div.off_utc.values.astype("datetime64[m]").astype("int64")
    prior60 = np.zeros(len(div), dtype=int)
    on_ground = np.zeros(len(div), dtype=int)
    for alt, idx in div.groupby("Div1Airport").indices.items():
        a_on, a_off = on[idx], off[idx]
        order = np.argsort(a_on)
        sorted_on = a_on[order]
        prior60[idx] = np.searchsorted(sorted_on, a_on, side="left") - np.searchsorted(sorted_on, a_on - 60, side="left")
        on_ground[idx] = [int(((a_on < t) & (a_off > t)).sum()) for t in a_on]
    div["prior60"], div["on_ground"] = prior60, on_ground
    ops = pd.read_csv(os.path.join(PROC, "ops_hourly.csv.gz"))
    ops_key = ops.set_index(["airport", "date", "hour"]).ops
    keys = pd.MultiIndex.from_arrays([div.Div1Airport, div.alt_date, div.alt_hour])
    div["alt_ops_hour"] = ops_key.reindex(keys).fillna(0).values
    daily = ops.groupby(["airport", "date"]).ops.sum()
    div["alt_ops_day"] = daily.reindex(pd.MultiIndex.from_arrays([div.Div1Airport, div.alt_date])).fillna(0).values
    pres = pd.read_csv(os.path.join(PROC, "carrier_presence.csv.gz"))
    pres = pres[pres.flights >= PRESENCE_MIN_FLIGHTS].set_index(["airline", "airport", "month"]).flights
    month = div.FlightDate.str[:7]
    div["carrier_present"] = pres.reindex(pd.MultiIndex.from_arrays([div.Reporting_Airline, div.Div1Airport, month])).notna().values
    div["tarmac_3h"] = div.Div1LongestGTime >= 180
    div["tarmac_2h"] = div.Div1LongestGTime >= 120
    div["second_diversion"] = div.DivAirportLandings >= 2
    div["not_reached"] = div.DivReachedDest.fillna(0) == 0
    div.to_csv(os.path.join(PROC, "diversions_prepared.csv.gz"), index=False)
    airports.to_csv(os.path.join(PROC, "airports_used.csv"))
    summary = {
        "rows": len(div), "events": int(div.event.nunique()),
        "share_in_events_ge10": round(float((div.event_size >= 10).mean()), 3),
        "carrier_present_share": round(float(div.carrier_present.mean()), 3),
        "tarmac_3h_share": round(float(div.tarmac_3h.mean()), 4),
        "second_diversion_share": round(float(div.second_diversion.mean()), 4),
        "not_reached_share": round(float(div.not_reached.mean()), 4),
        "ground_time_median": float(div.Div1TotalGTime.median()),
        "missing_tz": int(airports.tz.isna().sum())}
    print(summary)


if __name__ == "__main__":
    main()
