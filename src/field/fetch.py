"""Download the BTS reporting-carrier archive and retain only diversion records."""
import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data/field'
RAW = DATA/'monthly'
BASE = 'https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_'
NAMES = {'Operating_Airline':'Reporting_Airline','Flight_Number_Operating_Airline':'Flight_Number_Reporting_Airline'}
FIELDS = 'FlightDate Reporting_Airline Flight_Number_Reporting_Airline Origin Dest DepTime Diverted DivAirportLandings Div1Airport Div1WheelsOn Div1WheelsOff Div1TotalGTime Div1LongestGTime'.split()


def retrieve(month):
    path = RAW/f'2026_{month}.zip'
    url = BASE+path.name
    if not path.exists():
        for attempt in range(3):
            try:
                with requests.get(url,stream=True,timeout=(15,65)) as response:
                    response.raise_for_status()
                    temp = path.with_suffix('.part')
                    with temp.open('wb') as handle:
                        for block in response.iter_content(262144):
                            handle.write(block)
                    if not zipfile.is_zipfile(temp):
                        raise ValueError('No ZIP archive at '+url)
                    temp.replace(path)
                break
            except (requests.RequestException,ValueError) as error:
                if attempt == 2:
                    print('Stopped at month',month,str(error)[:200],flush=True)
                    return None
                time.sleep(2)
    with zipfile.ZipFile(path) as archive:
        name = next(entry for entry in archive.namelist() if entry.lower().endswith('.csv'))
        with archive.open(name) as handle:
            table = pd.read_csv(handle,usecols=lambda text:NAMES.get(text.strip(),text.strip()) in FIELDS,low_memory=False)
    table.columns = [NAMES.get(text.strip(),text.strip()) for text in table.columns]
    assert set(FIELDS)==set(table.columns) and table.FlightDate.str.startswith(f'2026-{month:02d}').all()
    table.loc[table.Diverted.eq(1),FIELDS].to_csv(DATA/f'flights_{month}.csv.gz',index=False)
    record = dict(url=url,rows=len(table),days=table.FlightDate.nunique(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(month,record['rows'],record['days'],record['sha256'][:12],flush=True)
    return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    full=parser.parse_args().full
    RAW.mkdir(parents=True,exist_ok=True)
    sample=DATA/'fetch_check.json'
    if not full:
        record=retrieve(1)
        assert record and record['days']==31 and record['rows']>100000
        sample.write_text(json.dumps(record,indent=2))
        return
    records=[json.loads(sample.read_text())]
    for month in range(2,10):
        record=retrieve(month)
        if not record:
            break
        records.append(record)
        (DATA/'manifest.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    main()
