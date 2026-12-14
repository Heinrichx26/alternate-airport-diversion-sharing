"""Choose each policy on the development period using identical eligibility conditions."""
from itertools import product
import json
from routing.context import FAMILIES,FOLDER
import pandas as pd


def settings(smoke):
    for name,parameters in FAMILIES.items():
        yield name,parameters[:1] if smoke else parameters
    switches=[0,5,10,15]
    for name,mode in [('linear_tuned','prior_only'),('pair_tuned','full')]:
        grid=list(product([5,10,15,20,30,50],[0],switches,[mode]))
        yield name,grid[:2] if smoke else grid
    for name,mode in [('direct_tuned','direct'),('insertion','full')]:
        grid=list(product([0,5,10,15],[300,600,1200,1800,2400],switches,[mode]))
        yield name,[(10,600,5,mode),(5,1200,10,mode)] if smoke else grid


def fit(context,smoke=False):
    folder=FOLDER/('smoke' if smoke else 'tune')
    folder.mkdir(parents=True,exist_ok=True)
    baseline,_=context.assess('pairs')
    assert baseline['time']<0 and baseline['pairs']<0 and baseline['moved']>0
    limits={key:baseline[key]*factor for key,factor in [('time',.75),('pairs',.75),('moved',1.)]}
    chosen={}
    records=[baseline]
    for name,grid in settings(smoke):
        candidates=[]
        for setting in grid:
            summary,_=context.assess(name,setting,(2 if smoke else 10) if name in FAMILIES else 1)
            violation=sum(max(0.,summary[key]-limit)/abs(limit) for key,limit in limits.items())
            summary.update(shortfall=violation,eligible=violation<1e-10)
            records.append(summary)
            candidates.append((violation if violation>1e-10 else 0.,summary['log'],setting,summary))
        violation,score,winner,summary=min(candidates)
        chosen[name]=winner
        print(name,winner,'shortfall',round(violation,3),'log',round(score,3),'pairs',round(summary['pairs'],3),'time',round(summary['time'],2),'changed',round(summary['moved'],2),flush=True)
    pd.DataFrame(records).to_csv(folder/'grid.csv',index=False)
    (folder/'settings.json').write_text(json.dumps({'limits':limits,'settings':chosen},indent=2))
    return chosen
