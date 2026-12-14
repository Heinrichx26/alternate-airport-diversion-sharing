"""Link diversions to routine arrivals and completed taxi-in observations."""
import argparse
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from prepare_panel import DATA, as_utc, prepare
from routing.context import FOLDER


FIELDS = 'FlightDate Origin Dest CRSDepTime DepDelay ActualElapsedTime WheelsOn TaxiIn Cancelled Diverted'.split()


def arrivals(archive, locations, expected):
    with archive.open('rb') as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1048576), b''):
            checksum.update(block)
    assert checksum.hexdigest() == expected['sha256']
    with ZipFile(archive) as files:
        name = next(item for item in files.namelist() if item.endswith('.csv'))
        with files.open(name) as stream:
            observed = pd.read_csv(stream, usecols=FIELDS, low_memory=False)
    assert len(observed) == expected['rows']
    valid = observed.query('Diverted == 0 and Cancelled == 0 and TaxiIn >= 0 and ActualElapsedTime > TaxiIn')
    valid = valid.dropna().loc[lambda rows: rows.Origin.isin(locations.index) & rows.Dest.isin(locations.index)].reset_index(drop=True)
    origin = as_utc(valid.FlightDate, valid.CRSDepTime, valid.Origin.map(locations.tz))
    gate = origin + pd.to_timedelta(valid.DepDelay + valid.ActualElapsedTime, unit='m')
    touchdown = gate - pd.to_timedelta(valid.TaxiIn, unit='m')
    clock = pd.Series(-1, index=valid.index, dtype=float)
    for zone, rows in valid.Dest.map(locations.tz).groupby(valid.Dest.map(locations.tz)).groups.items():
        local = touchdown.loc[rows].dt.tz_convert(zone)
        clock.loc[rows] = local.dt.hour * 60 + local.dt.minute
    match = clock.eq((valid.WheelsOn // 100 * 60 + valid.WheelsOn % 100) % 1440) & gate.notna()
    assert match.mean() > .98
    print(archive.name, 'routine records', len(valid), 'clock match', int(match.sum()), flush=True)
    return pd.DataFrame({'site': valid.Dest, 'landing': touchdown.astype('int64') // 60_000_000_000,
                         'gate': gate.astype('int64') // 60_000_000_000}).loc[match]


def station_counts(routine, sample, smoke):
    result = sample[['event', 'Div1Airport', 'minute']].copy()
    for field in ['landings', 'completed', 'taxi_minutes']:
        result[field] = 0
    routines = routine.groupby('site').indices
    for station, rows in sample.groupby('Div1Airport').indices.items():
        if station not in routines:
            continue
        local = routine.iloc[routines[station]].sort_values('gate')
        dates = sample.minute.to_numpy()[rows]
        landed = np.sort(local.landing.to_numpy())
        gates = local.gate.to_numpy()
        totals = np.r_[0, np.cumsum(gates - local.landing.to_numpy())]
        left, right = np.searchsorted(gates, [dates - 60, dates])
        frequency = np.searchsorted(landed, dates) - np.searchsorted(landed, dates - 60)
        result.loc[rows, 'landings'] = frequency
        result.loc[rows, 'completed'] = right - left
        result.loc[rows, 'taxi_minutes'] = totals[right] - totals[left]
        if smoke:
            for position, minute in enumerate(dates[:3]):
                boarded = local[(local.gate >= minute - 60) & (local.gate < minute)]
                assert frequency[position] == ((landed >= minute - 60) & (landed < minute)).sum()
                assert len(boarded) == right[position] - left[position]
                assert (boarded.gate - boarded.landing).sum() == totals[right[position]] - totals[left[position]]
    assert (result[['landings', 'completed', 'taxi_minutes']] >= 0).all().all()
    return result


def extract(smoke):
    if not smoke:
        assert (FOLDER / 'mini/traffic.csv').exists()
    frame, locations, _ = prepare()
    sample = frame[frame.year.eq(2026)].reset_index(drop=True)
    manifest = json.loads((DATA / 'manifest.json').read_text())
    if smoke:
        sample = sample.loc[sample.month.eq(1)].reset_index(drop=True)
        manifest = manifest[:1]
    routine = pd.concat([arrivals(DATA / 'monthly' / record['url'].split('_present_')[-1], locations, record)
                         for record in manifest], ignore_index=True)
    measures = station_counts(routine, sample, smoke)
    assert measures.landings.max() > 5 and measures.completed.gt(0).mean() > .5
    measures.to_csv(FOLDER / 'mini/traffic.csv' if smoke else DATA / 'routine_traffic.csv', index=False)
    print('Routine arrivals', len(routine), 'matched diversion rows', len(measures), flush=True)
    print(measures[['landings', 'completed', 'taxi_minutes']].describe().round(2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    (FOLDER / 'mini').mkdir(parents=True, exist_ok=True)
    extract(parser.parse_args().smoke)
