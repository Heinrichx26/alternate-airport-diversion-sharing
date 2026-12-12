"""Build a common US diversion cohort; timestamps are integer UTC minutes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data/field'
OUT = ROOT/'results/field'
FIELDS = 'FlightDate Reporting_Airline Flight_Number_Reporting_Airline Origin Dest DepTime DivAirportLandings Div1Airport Div1WheelsOn Div1WheelsOff Div1TotalGTime Div1LongestGTime'.split()


def as_utc(date, clock, zone):
    hour = clock.fillna(0).astype(int)
    stamp = pd.to_datetime(date)+pd.to_timedelta(hour//100*60+hour%100,unit='m')
    aligned = pd.Series(pd.NaT,index=date.index,dtype='datetime64[ns, UTC]')
    for name,rows in zone.groupby(zone).groups.items():
        aligned.loc[rows]=stamp.loc[rows].dt.tz_localize(name,ambiguous='NaT',nonexistent='NaT').dt.tz_convert('UTC')
    return aligned.where(clock.notna() & hour.between(0,2400) & (hour%100<60))


def distance(airports, origin, dest):
    first = airports.loc[origin,['latitude_deg','longitude_deg']].to_numpy(dtype=float)
    second = airports.loc[dest,['latitude_deg','longitude_deg']].to_numpy(dtype=float)
    latitude, longitude = np.radians((second-first)/2).T
    square = np.sin(latitude)**2+np.cos(np.radians(first[:,0]))*np.cos(np.radians(second[:,0]))*np.sin(longitude)**2
    return 12742.0176*np.arcsin(np.sqrt(np.clip(square,0,1)))


def history(stations, minutes, width=60):
    counts=np.zeros(len(minutes),dtype=int)
    for positions in pd.Series(stations).reset_index(drop=True).groupby(pd.Series(stations).reset_index(drop=True)).indices.values():
        times=minutes[positions]
        ordered=np.sort(times)
        counts[positions]=np.searchsorted(ordered,times)-np.searchsorted(ordered,times-width)
    return counts


def stage(months):
    from timezonefinder import TimezoneFinder
    sources=[ROOT/'data/processed/diversions.csv.gz']+[DATA/f'flights_{month}.csv.gz' for month in range(1,months+1)]
    combined=pd.concat([pd.read_csv(path,usecols=FIELDS,low_memory=False) for path in sources],ignore_index=True)
    combined=combined[FIELDS].sort_values(['FlightDate','Reporting_Airline','Flight_Number_Reporting_Airline','Origin','Dest'],kind='stable')
    combined.to_csv(DATA/'inputs.csv.gz',index=False)
    universe=set(combined.Origin)|set(combined.Dest)|set(combined.Div1Airport.dropna())
    table=pd.read_csv(ROOT/'data/raw/airports/airports.csv',low_memory=False)
    table=table[table.iata_code.isin(universe)&table.iso_country.isin(['US','PR','VI','GU','MP','AS'])].copy()
    table=table.drop_duplicates('iata_code').set_index('iata_code')[['latitude_deg','longitude_deg']]
    finder=TimezoneFinder()
    table['tz']=[finder.timezone_at(lat=lat,lng=lon) for lat,lon in zip(table.latitude_deg,table.longitude_deg)]
    table.dropna().sort_index().to_csv(DATA/'stations.csv')


def prepare():
    airports=pd.read_csv(DATA/'stations.csv',index_col=0)
    table=pd.read_csv(DATA/'inputs.csv.gz',low_memory=False)
    table['year']=table.FlightDate.str[:4].astype(int)
    counts={}
    def keep(name,mask):
        nonlocal table
        table=table.loc[mask].copy()
        counts[name]=table.groupby('year').size().to_dict()
    keep('reported',table.year.ge(2024))
    keep('single',table.DivAirportLandings.eq(1))
    keep('third',table.Div1Airport.notna() & table.Div1Airport.ne(table.Origin)&table.Div1Airport.ne(table.Dest))
    keep('location',table[['Origin','Dest','Div1Airport']].isin(airports.index).all(axis=1))
    keep('duration',table.Div1TotalGTime.ge(table.Div1LongestGTime)&table.Div1LongestGTime.ge(0)&table.Div1TotalGTime.gt(0))
    departure=as_utc(table.FlightDate,table.DepTime,table.Origin.map(airports.tz))
    landing=as_utc(table.FlightDate,table.Div1WheelsOn,table.Div1Airport.map(airports.tz))
    landing=landing+pd.to_timedelta((landing<departure).astype(int),unit='D')
    elapsed=(landing-departure).dt.total_seconds()/60
    table['utc']=landing
    keep('time',elapsed.gt(0)&elapsed.lt(960))
    keep('unique',~table.duplicated(['FlightDate','Reporting_Airline','Flight_Number_Reporting_Airline','Origin','Dest','DepTime']))
    table['minute']=(table.utc.astype('int64')//60_000_000_000).astype('int64')
    table['day']=table.utc.dt.strftime('%Y-%m-%d')
    table['month']=table.FlightDate.str[5:7].astype(int)
    table['hour']=table.Div1WheelsOn.astype(int)//100%24
    table['wait']=table.Div1LongestGTime.ge(120).astype(int)
    table['distance']=distance(airports,table.Dest,table.Div1Airport)
    table=table.sort_values(['year','Dest','minute'],kind='stable').reset_index(drop=True)
    table['event']=(table.groupby(['year','Dest']).minute.diff().fillna(61)>60).cumsum()
    table['size']=table.groupby('event').minute.transform('size')
    table['unique_sites']=table.groupby('event').Div1Airport.transform('nunique')
    table['eligible']=table['size'].ge(3)&table.unique_sites.ge(2)
    table['start']=table.groupby('event').day.transform('first')
    table=table.sort_values(['year','minute'],kind='stable').reset_index(drop=True)
    for year,part in table.groupby('year'):
        for width in [15,30,60,90]:
            table.loc[part.index,'prior'+str(width)]=history(part.Div1Airport,part.minute.to_numpy(),width)
        stops=part.Div1WheelsOff
        recorded=(stops//100*60+stops%100-part.Div1WheelsOn//100*60-part.Div1WheelsOn%100)%1440
        valid=recorded.between(1,720)
        table.loc[part.index,'reported_release']=valid.astype(int)
        end=part.minute+recorded.where(valid,part.Div1TotalGTime.clip(1,720))
        for station,indices in part.groupby('Div1Airport').groups.items():
            arrivals=part.loc[indices,'minute'].to_numpy()
            table.loc[indices,'active']=np.searchsorted(arrivals,arrivals)-np.searchsorted(np.sort(end.loc[indices]),arrivals,side='right')
    assert table.active.min()>=0 and table.minute.gt(0).all() and table.utc.notna().all()
    counts['eligible']=table[table.eligible].groupby('year').size().to_dict()
    counts['large']=table[table['size']>=10].groupby('year').size().to_dict()
    return table,airports,counts


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',action='store_true')
    parser.add_argument('--dev',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.stage:
        stage(0 if args.dev else len(json.loads((DATA/'manifest.json').read_text())))
    frame,stations,flow=prepare()
    print(flow)
    print('period and operating coverage:',frame.groupby('year').agg(start_date=('day','min'),end_date=('day','max'),release=('reported_release','mean'),events=('event','nunique')))
