"""Stress-test the published policy with the largest main reduction in predicted waits."""
import argparse
import json
from replay import threadpool_limits,weights,Forecast
from routing.context import Context,FOLDER,panel
from routing.evaluation import aggregate,confidence
from routing import stations
import numpy as np
import pandas as pd
from scipy.special import expit


def simulated_evaluation(data,context,parameter,repeats,iterations):
    train,later,test,airports=data
    plan=context.plan
    choices=[]
    for seed in range(repeats):
        chosen=stations.dispatch(plan,'sparse',parameter,seed)[0]
        scores=context.score(chosen)
        choices.append(pd.DataFrame(dict(position=chosen[context.large],prior=scores['prior'][context.large])))
    draws=pd.concat(choices).groupby(['position','prior']).size().reset_index(name='occurrences')
    positions=draws.position.to_numpy()
    flights=plan['options']['index'].to_numpy()[positions]
    assert len(draws) and draws.occurrences.sum()==repeats*context.large.sum()
    dates,unique=pd.factorize(test.start[context.large])
    labels=np.full(len(test),-1,dtype=int)
    labels[context.large]=dates
    assert min(labels[flights])>=0
    original=plan['original'][context.large]
    def difference(model,frequency):
        offsets=model.offsets(plan['meta'])['log']
        slope=model.models['log'].coef_.ravel()[-1]
        predicted=expit(offsets[positions]+slope*np.log1p(draws.prior.to_numpy()))
        base=expit(offsets[original]+slope*np.log1p(context.original['prior'][context.large]))
        chosen=np.average(predicted,weights=draws.occurrences.to_numpy()*frequency[labels[flights]])
        return 1000*(chosen-np.average(base,weights=frequency[dates]))
    reference=context.assess('sparse',parameter,repeats)[0]['log']
    np.testing.assert_allclose(difference(context.judge,np.ones(len(unique))),reference,atol=1e-10)
    values=[]
    for seed in range(iterations):
        generator=np.random.default_rng(150007+seed)
        weights(train,generator)
        judge=Forecast(later,weights(later,generator))
        frequency=generator.multinomial(len(unique),np.full(len(unique),1/len(unique)))
        values.append(difference(judge,frequency))
    return values


def run(smoke):
    stage='smoke' if smoke else 'tune'
    folder=FOLDER/('mini' if smoke else 'evaluation')
    if not smoke:
        assert (FOLDER/'mini/sparse_refits.csv').exists()
    settings=json.loads((FOLDER/stage/'settings.json').read_text())['settings']
    data=panel('smoke' if smoke else 'evaluate')
    repeats=2 if smoke else 50
    waves=[]
    samples=[]
    for scenario in ['strict','forecast','main']:
        context=Context(data,scenario)
        policies={}
        for rule in ['sparse','insertion']:
            row,values=context.assess(rule,settings[rule],repeats if rule=='sparse' else 1)
            policies[rule]=values
            samples.append(row)
        waves.append(aggregate(context,policies))
    paired=confidence(pd.concat(waves),300 if smoke else 12000,1)
    estimates=pd.DataFrame(samples).set_index(['scenario','rule'])
    for row in paired.itertuples():
        np.testing.assert_allclose(row.delta,estimates.at[(row.scenario,'insertion'),row.metric]-estimates.at[(row.scenario,'sparse'),row.metric],atol=1e-10)
    paired.to_csv(folder/'sparse_scenarios.csv',index=False)
    estimates.to_csv(folder/'sparse_policies.csv')
    print(paired.query("group=='start' and metric in ['log','pairs','time','moved']").round(4).to_string(index=False),flush=True)
    differences=simulated_evaluation(data,context,settings['sparse'],repeats,2 if smoke else 200)
    refits=pd.read_csv(folder/'refits.csv').query("rule=='insertion'").set_index('seed').sort_index()[['log']]
    refits['sparse']=differences
    refits['difference']=refits['log']-refits['sparse']
    assert np.isfinite(refits.difference).all()
    refits.to_csv(folder/'sparse_refits.csv')
    print(refits.quantile([.025,.5,.975]).round(4).to_string(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):
        run(parser.parse_args().smoke)
