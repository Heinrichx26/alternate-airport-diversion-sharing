"""Exploratory benchmarks: simultaneous station slots, eligibility and the event tail."""
import argparse
from collections import defaultdict
from itertools import groupby
import json

from replay import Forecast, make_options, run, weights, evaluate, select, threadpool_limits
from prepare_panel import OUT, prepare, as_utc
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def allocate(plan, decision, method):
    selection=plan['original'].copy()
    records=defaultdict(list)
    counts={'together':0,'overflow':0,'batch':0}
    for stamp,group in groupby(enumerate(plan['stamps']),key=lambda item:item[1]//10):
        close=stamp*10+9-plan['lead']
        cohort=[index for index,_ in group]
        counts['batch']+=1
        counts['together']+=len(cohort) if len(cohort)>1 else 0
        current={}
        limit={}
        for index in cohort:
            candidates=[]
            for position,site,minute,keep in plan['groups'][index]:
                if minute<=close:
                    continue
                records[site]=[landing for landing in records[site] if landing>=close-60]
                load=sum(minute-60<=landing<minute for landing in records[site])
                total=sum(abs(minute-landing)<=60 for landing in records[site])
                duration=plan['base'][position]+decision.ground.coef_[-1]*np.log1p(load)
                candidates.append((position,site,minute,keep,duration,load,total))
                limit[site]=min(limit.get(site,4),max(0,4-load))
            assert any(item[3] for item in candidates)
            current[index]=candidates
        if method=='slots':
            slots=[site for site,free in limit.items() for _ in range(min(free,len(cohort)))]
            matrix=np.full((len(cohort),len(slots)+len(cohort)),np.inf)
            option=np.full(matrix.shape,-1,dtype=int)
            for row,index in enumerate(cohort):
                for position,site,minute,keep,duration,load,total in current[index]:
                    for col,station in enumerate(slots):
                        if station==site:
                            matrix[row,col]=duration+(0 if keep else 1e-8)
                            option[row,col]=position
                    if keep:
                        matrix[row,len(slots)+row]=1e7+duration
                        option[row,len(slots)+row]=position
            rows,cols=linear_sum_assignment(matrix)
            assert (option[rows,cols]>=0).all()
            counts['overflow']+=int((cols>=len(slots)).sum())
            selection[cohort]=option[rows,cols]
        else:
            for index in cohort:
                selection[index]=min(current[index],key=lambda item:(item[4]+10*item[5 if method=='linear10' else 6],not item[3],item[0]))[0]
        for index in cohort:
            position=selection[index]
            records[plan['sites'][position]].append(plan['times'][position])
    return selection,counts


def restrict(plan,train,test,locations):
    departure=as_utc(test.FlightDate,test.DepTime,test.Origin.map(locations.tz)).astype('int64')//60_000_000_000
    support=train.groupby(['Reporting_Airline','Div1Airport']).size().to_dict()
    for index,choices in enumerate(plan['groups']):
        flight=test.iloc[index]
        kept=[]
        for position,site,minute,keep in choices:
            if keep or (departure.iloc[index]<flight.minute-30 and support.get((flight.Reporting_Airline,site),0)>=5 and abs(minute-flight.minute)<=10):
                kept.append((position,site,minute,keep))
        plan['groups'][index]=kept
    return sum(len(choices)>1 for index,choices in enumerate(plan['groups']) if test['size'].iat[index]>=10)


def tail_mean(values):
    series=np.sort(values)[::-1]
    mass=len(series)*.05
    entire=int(mass)
    return (series[:entire].sum()+(mass-entire)*series[entire])/mass


def alternative(small):
    folder=OUT/('alternative_check' if small else 'alternatives')
    folder.mkdir(exist_ok=True,parents=True)
    if not small:
        assert (OUT/'alternative_check/complete.json').exists()
    frame,locations,_=prepare()
    train=frame.loc[frame.year==2024].reset_index(drop=True)
    later=frame.loc[frame.year==2025].reset_index(drop=True)
    test=later.head(1800).copy() if small else frame.loc[frame.year==2026].reset_index(drop=True)
    decision=Forecast(train,weights(train,None),True)
    model=Forecast(later,weights(later,None))
    plan=make_options(train,test,locations)
    base=run(plan,decision,model)
    large=test['size'].ge(10).to_numpy()
    rows=[]
    def measure(setting,name,values):
        row={'setting':setting,'rule':name}
        for key,factor in [('time',1),('pairs',1),('high',100),('log',1000),('bins',1000),('moved',100)]:
            row[key]=factor*np.mean((values[key]-base['record'][key])[large])
        tail=pd.DataFrame({key:values[key][large] for key in ['log','pairs','high']}).groupby(test.event[large].to_numpy()).mean()
        for key,factor in [('log',1000),('pairs',1),('high',100)]:
            row['tail_'+key]=factor*tail_mean(tail[key].values)
        rows.append(row)
    for name,values in base.items():
        measure('original',name,values)
    for name in ['slots','linear10','pairs']:
        selection,details=allocate(plan,decision,name)
        if name=='slots':
            info=details.copy()
        measure('batch',name,evaluate(plan,selection,model))
    info['strict_choices']=restrict(plan,train,test,locations)
    for name in ['linear10','pairs','cap','fast','price','linear15']:
        measure('strict',name,evaluate(plan,select(plan,decision,name),model))
    results=pd.DataFrame(rows)
    assert np.isfinite(results.select_dtypes('number')).all().all()
    assert results.loc[results.rule.eq('record'),'time'].iloc[0]==0
    assert info['strict_choices']>0
    results.to_csv(folder/'comparisons.csv',index=False)
    (folder/'complete.json').write_text(json.dumps(info,indent=2))
    print(info,results.round(4).to_string(index=False),sep='\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):
        alternative(parser.parse_args().smoke)
