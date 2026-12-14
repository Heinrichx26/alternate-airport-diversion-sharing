"""Inventory policies, a common development budget and alternative scoring."""
import argparse
import ast
import json
from itertools import product
from replay import threadpool_limits,select
from routing import greedy,protection,reservations,stations,insertion
from routing.context import Context,FAMILIES,FOLDER,panel
from routing.evaluation import aggregate,confidence,variants
from routing.trees import Trees
import pandas as pd
import numpy as np


def check_protection():
    capacity=4
    bounds=(2,1)
    curve,optimum,robust=protection.protection(capacity,bounds)
    pairs=[]
    for candidate in product(range(5),repeat=5):
        if not all(0<=left-right<=1 for left,right in zip(candidate,candidate[1:])):
            continue
        ratios=np.array([[protection.ratio(capacity,low,high,reserve) for high in range(5)] for low,reserve in enumerate(candidate)])
        pairs.append((ratios[:3,:2].min(),ratios.min()))
    assert max(item[0] for item in pairs)==optimum
    assert max(item[1] for item in pairs if item[0]>=.95*optimum)==robust
    assert all(0<=left-right<=1 for left,right in zip(curve,curve[1:]))


def run(smoke):
    check_protection()
    reservations.check()
    phase='smoke' if smoke else 'tune'
    target=FOLDER/('mini' if smoke else 'evaluation')
    if not smoke:
        assert (FOLDER/'mini/expanded.csv').exists()
    data=panel(phase)
    train,later,test,airports=data
    development=Context(data)
    bounds=protection.advice(train,airports)
    def dispatch(plan,name,capacity,seed):
        if name=='greedy':
            return greedy.dispatch(plan,capacity,seed)
        if name=='protection':
            return protection.dispatch(plan,capacity,bounds)
        if name=='reservations':
            return reservations.dispatch(plan,capacity)
        return stations.dispatch(plan,name,capacity,seed)
    if smoke:
        short=Context((train,later,test.head(900),airports))
        for name in ['protection','greedy','reservations']:
            np.testing.assert_array_equal(dispatch(short.plan,name,4,0)[0],dispatch(development.plan,name,4,0)[0][:900])
    tuning=json.loads((FOLDER/phase/'settings.json').read_text())
    settings=tuning['settings']
    limits=tuning['limits']
    grid=pd.read_csv(FOLDER/phase/'grid.csv')
    candidates=[]
    for name in ['greedy','protection','reservations']:
        options=[]
        for capacity in ([2,4,5,8] if name=='reservations' else [2,4,8]):
            summary,_=development.assess(name,capacity,1 if name!='greedy' else 2 if smoke else 10,dispatch)
            violation=sum(max(0.,summary[key]-limit)/abs(limit) for key,limit in limits.items())
            candidates.append(dict(**summary,shortfall=violation,eligible=violation<1e-10))
            options.append((violation,summary['log'],capacity))
        settings[name]=min(options)[2]
    for name,original in [('limited_direct','direct_tuned'),('limited_full','insertion')]:
        eligible=grid[(grid.rule==original)&(grid.eligible==True)&(grid.moved<=25)]
        settings[name]=list(ast.literal_eval(eligible.loc[eligible.log.idxmin(),'setting'])) if len(eligible) else settings[original]
        assert smoke or len(eligible)>0
    configurations={capacity:protection.protection(capacity,bounds) for capacity in [2,4,8]}
    (FOLDER/phase/'extra.json').write_text(json.dumps(dict(settings=settings,advice=bounds,curves=configurations),indent=2))
    pd.DataFrame(candidates).to_csv(FOLDER/phase/'extra_grid.csv',index=False)
    check=Context(data if smoke else panel('evaluate'))
    evaluator=Trees(later,check)
    outcomes={}
    records=[]
    predictions=[]
    for name,setting in {**settings,**variants(settings),'pairs':None,'cap':None,'record':None,'distinct':settings['power']}.items():
        repeats=(2 if smoke else 50) if name in [*FAMILIES,'greedy','distinct'] else 1
        actual=np.zeros(len(check.test))
        totals={}
        messages=[]
        fallbacks=[]
        variation=[]
        for seed in range(repeats):
            if name in [*FAMILIES,'greedy','protection','reservations','distinct']:
                chosen,reports,rejected=dispatch(check.plan,name,setting,seed)
                messages.append(reports)
                fallbacks.append(rejected)
            elif setting is None:
                chosen=select(check.plan,check.policy,name)
            else:
                chosen=insertion.route(check.plan,setting)
            outcome=check.score(chosen)
            variation.append(check.summarize(outcome)['log'])
            actual+=evaluator.predict(chosen,outcome)/repeats
            for key in check.summarize(outcome):
                totals[key]=totals.get(key,0.)+outcome[key]/repeats
        outcomes[name]=totals
        records.append(dict(rule=name,**check.summarize(totals),tree=1000*np.mean((actual-evaluator.reference)[check.large]),
                        mc_se=np.std(variation,ddof=1)/np.sqrt(repeats) if repeats>1 else 0.,messages=np.mean(messages or [0]),fallbacks=np.mean(fallbacks or [0])))
        grouping=check.test.loc[check.large,['event','start','Dest']].copy()
        grouping['tree']=actual[check.large]
        predictions.append(grouping.groupby(['event','start','Dest']).tree.sum().reset_index().assign(rule=name))
    events=aggregate(check,outcomes).merge(pd.concat(predictions),on=['event','start','Dest','rule'],validate='one_to_one')
    expanded=pd.DataFrame(records).set_index('rule')
    reference=pd.read_csv(target/'outcomes.csv').query("scenario=='main'").set_index('rule')
    common=expanded.index.intersection(reference.index)
    np.testing.assert_allclose(expanded.loc[common,'log'],reference.loc[common,'log'],atol=1e-10)
    contrasts=confidence(events,300 if smoke else 12000,11,{'log':1000,'tree':1000,'moved':100,'time':1,'pairs':1})
    expected=[expanded.at['insertion',row.metric]-expanded.at[row.reference,row.metric] for row in contrasts.itertuples()]
    np.testing.assert_allclose(contrasts.delta,expected,atol=1e-10)
    expanded.to_csv(target/'expanded.csv')
    checks=events[events.rule.isin(['limited_direct','limited_full'])].replace({'limited_full':'insertion'})
    budget=confidence(checks,300 if smoke else 12000,1)
    budget['comparison']='limited_full'
    budget.to_csv(target/'budget.csv',index=False)
    events.to_csv(target/'expanded_events.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    contrasts.to_csv(target/'expanded_contrasts.csv',index=False)
    (target/'tree.json').write_text(json.dumps(evaluator.stats,indent=2))
    print('Development advice',bounds,configurations,'Scoring',evaluator.stats)
    print(expanded.round(3).to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):
        run(parser.parse_args().smoke)
