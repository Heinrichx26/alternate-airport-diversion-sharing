"""Exploratory timing stress test: rank plans without the observed landing clock."""
import argparse
import json
from replay import Forecast, make_options, select, evaluate, weights, threadpool_limits
from prepare_panel import OUT, prepare, distance, as_utc
import numpy as np
import pandas as pd


def departures(frame, airports):
    dates=as_utc(frame.FlightDate,frame.DepTime,frame.Origin.map(airports.tz))
    return (dates.astype('int64')//60_000_000_000).to_numpy()


def forecast(train, requests, airports):
    duration=train.minute.to_numpy()-departures(train,airports)
    residual=duration-.075*distance(airports,train.Origin,train.Dest)
    reference=train.assign(residual=residual).groupby(['Origin','Dest']).residual.agg(['size','median'])
    registry=requests[['Origin','Dest']].join(reference,on=['Origin','Dest'])
    shrink=registry['size'].fillna(0).to_numpy()
    pooled=(shrink*registry['median'].fillna(0).to_numpy()+10*np.median(residual))/(shrink+10)
    estimate=.075*distance(airports,requests.Origin,requests.Dest)+pooled
    return departures(requests,airports)+np.maximum(31,np.rint(estimate).astype(int))


def order_stats(test):
    combined=np.zeros(5,dtype=int)
    for positions in test.groupby('Div1Airport').indices.values():
        order=positions[np.argsort(test.minute.to_numpy()[positions],kind='stable')]
        actual=test.minute.to_numpy()[order]
        planned=test.projected.to_numpy()[order]
        start=test.departed.to_numpy()[order]
        large=test['size'].to_numpy()[order]>=10
        for index,upper in enumerate(np.searchsorted(actual,actual+60,side='right')):
            other=np.arange(index+1,upper)
            other=other[(actual[other]>actual[index])&large[index]&large[other]]
            combined+=[len(other),np.sum(start[other]<start[index]),np.sum(planned[other]<planned[index]),np.sum(start[other]==start[index]),np.sum(planned[other]==planned[index])]
    return dict(zip(['strict_pairs','departure_reversed','forecast_reversed','same_departure','same_forecast'],combined.tolist()))


def analyse(smoke):
    target=OUT/('clock_check' if smoke else 'clock')
    target.mkdir(parents=True,exist_ok=True)
    if not smoke:
        assert (OUT/'clock_check/complete.json').exists()
    frame,airports,_=prepare()
    train=frame.loc[frame.year.eq(2024)].reset_index(drop=True)
    later=frame.loc[frame.year.eq(2025)].reset_index(drop=True)
    original=later.head(1800).copy() if smoke else frame.loc[frame.year.eq(2026)].reset_index(drop=True)
    project=forecast(train,original[['FlightDate','Origin','Dest','DepTime']],airports)
    departure=departures(original,airports)
    assert np.all(project-30>departure)
    original=original.assign(projected=project,departed=departure)
    evidence=order_stats(original)
    test=original.sort_values(['projected','FlightDate','Reporting_Airline','Flight_Number_Reporting_Airline','Origin','Dest'],kind='stable').reset_index(drop=True)
    large=test['size'].ge(10).to_numpy()
    actual=test.minute.to_numpy()
    expected=test.projected.to_numpy()
    errors=expected[large]-actual[large]
    evidence.update(n=int(large.sum()),median_error=float(np.median(errors)),median_absolute=float(np.median(np.abs(errors))),mean_absolute=float(np.abs(errors).mean()),late=int((errors>=30).sum()))
    policy=Forecast(train,weights(train,None),True)
    evaluator=Forecast(later,weights(later,None))
    requests=test[['Dest','Div1Airport','Reporting_Airline','month','distance','projected']].rename(columns={'projected':'minute'})
    plan=make_options(train,requests,airports)
    plan['base']=plan['flights']+policy.offsets(plan['meta'])['ground']
    recommendations={name:select(plan,policy,name) for name in ['record','linear10','pairs','fast','cap']}
    options=plan['options']
    shifted=actual[options['index'].to_numpy()]+plan['times']-options.stamp.to_numpy()
    assert np.array_equal(shifted[plan['original']],actual)
    invalid=shifted<=expected[options['index'].to_numpy()]-30
    for zone,rows in options.groupby('zone').groups.items():
        options.loc[rows,'hour']=pd.to_datetime(shifted[rows],unit='m',utc=True).tz_convert(zone).hour
    meta=list(zip(options.dest,options.carrier,options.month,options.hour,options.airport))
    plan['eval']=evaluator.offsets(meta)
    plan['times']=shifted
    stats=[]
    outcomes={}
    for rule,positions in recommendations.items():
        attempted=positions!=plan['original']
        missed=attempted&((actual<=expected-30)|invalid[positions])
        revised=np.where(missed,plan['original'],positions)
        assert np.all((revised==plan['original'])|(plan['times'][revised]>expected-30))
        result=evaluate(plan,revised,evaluator)
        outcomes[rule]=result
        if rule=='record':
            np.testing.assert_array_equal(result['prior'],test.prior60.to_numpy())
            observed=test.Div1TotalGTime.to_numpy()[large]
            evidence.update(ground_mean=float(observed.mean()),ground_predicted=float(result['ground'][large].mean()),ground_mae=float(np.abs(result['ground'][large]-observed).mean()))
        row=dict(rule=rule,attempts=int(attempted[large].sum()),missed=int(missed[large].sum()),changes=int(result['moved'][large].sum()))
        for key,scale in [('time',1),('pairs',1),('high',100),('log',1000),('bins',1000)]:
            row[key]=scale*np.mean((result[key]-outcomes['record'][key])[large])
        stats.append(row)
    assert stats[1]['changes']>0 and stats[2]['changes']>0
    data=pd.DataFrame(stats)
    assert np.isfinite(data.select_dtypes('number')).all().all()
    data.to_csv(target/'comparison.csv',index=False)
    start=test.start[large].to_numpy()
    rows=[]
    for key,scale in [('time',1),('pairs',1),('log',1000),('high',100)]:
        diff=(outcomes['pairs'][key]-outcomes['linear10'][key])[large]*scale
        blocks=pd.Series(diff).groupby(start).agg(['sum','size'])
        indices=np.random.default_rng(6821).integers(len(blocks),size=(4000,len(blocks)))
        values=blocks['sum'].to_numpy()[indices].sum(axis=1)/blocks['size'].to_numpy()[indices].sum(axis=1)
        rows.append([key,diff.mean(),*np.quantile(values,[.025,.975])])
    intervals=pd.DataFrame(rows,columns=['metric','point','lower','upper'])
    intervals.to_csv(target/'contrast.csv',index=False)
    (target/'complete.json').write_text(json.dumps(evidence,indent=2))
    print(evidence,data.round(4).to_string(index=False),intervals.round(4).to_string(index=False),sep='\n',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):
        analyse(parser.parse_args().smoke)
