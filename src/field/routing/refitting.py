"""Day-weighted refits with fixed 2025 choices and complete sequential reassignment."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from replay import Forecast, evaluate, make_options, weights
from routing.context import FOLDER, METRICS, panel
from routing.insertion import route
import numpy as np
import pandas as pd


def repeat(job):
    smoke,seeds=job
    train,later,test,airports=panel('smoke' if smoke else 'evaluate')
    settings=json.loads((FOLDER/('smoke' if smoke else 'tune')/'settings.json').read_text())['settings']
    rules={name:settings[name] for name in ['insertion','direct_tuned','pair_tuned','linear_tuned']}
    rules['no_spill']=settings['insertion'][:3]+['direct']
    rules['pairs']=[10,0,0,'full']
    if not smoke:
        extended=json.loads((FOLDER/'tune/extra.json').read_text())['settings']
        rules.update({key:extended[key] for key in ['limited_direct','limited_full']})
    else:
        rules.update(limited_direct=[15,300,15,'direct'],limited_full=[15,600,15,'full'])
    plan=make_options(train,test,airports)
    large=test['size'].ge(10).to_numpy()
    day,dates=pd.factorize(test.start[large])
    rows=[]
    for seed in seeds:
        generator=np.random.default_rng(150007+seed)
        decision=Forecast(train,weights(train,generator))
        judge=Forecast(later,weights(later,generator))
        offsets=decision.offsets(plan['meta'])
        plan.update(base=plan['flights']+offsets['ground'],risk=offsets['log'],
                    time_slope=decision.ground.coef_[-1],risk_slope=decision.models['log'].coef_.ravel()[-1],
                    eval=judge.offsets(plan['meta']))
        record=evaluate(plan,plan['original'],judge)
        frequency=generator.multinomial(len(dates),np.full(len(dates),1/len(dates)))[day]
        for name,setting in rules.items():
            outcome=evaluate(plan,route(plan,setting),judge)
            estimates={key:scale*np.average((outcome[key]-record[key])[large],weights=frequency) for key,scale in METRICS.items()}
            rows.append(dict(seed=seed,rule=name,**estimates))
    return rows


def refit(smoke):
    folder=FOLDER/('mini' if smoke else 'evaluation')
    if smoke:
        records=repeat((True,range(2)))
    else:
        assert (FOLDER/'mini/refits.csv').exists()
        workers=max(1,min(3,(os.cpu_count() or 2)//2))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records=[row for group in pool.map(repeat,[(False,range(index,200,workers)) for index in range(workers)]) for row in group]
    results=pd.DataFrame(records).sort_values(['seed','rule'])
    assert np.isfinite(results[list(METRICS)]).all().all() and results.seed.nunique()==(2 if smoke else 200)
    results.to_csv(folder/'refits.csv',index=False)
    projected=results.pivot(index='seed',columns='rule',values='log')
    projected['record']=0
    print(projected.rsub(projected.insertion,axis='index').quantile([.025,.5,.975]).round(4).to_string())
    print('Common development ceiling:',(projected.limited_full-projected.limited_direct).quantile([.025,.5,.975]).round(4).to_dict())
