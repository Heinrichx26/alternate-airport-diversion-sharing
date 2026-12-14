"""Paired, calendar-block and destination-block comparisons for the frozen extension."""
import json
from routing.context import FAMILIES,FOLDER,METRICS,Context
from routing import insertion
import numpy as np
import pandas as pd


def variants(settings):
    unit,price,switch,_=settings['insertion']
    return {'no_spill':[unit,price,switch,'direct'],'no_own':[unit,price,switch,'no_own'],
            'no_pairs':[0,price,switch,'full'],'prior_count':[unit,price,switch,'prior_count'],
            'no_risk':[unit,0,switch,'full'],'own_alone':[0,price,switch,'direct'],
            'no_switch':[unit,price,0,'full']}


def aggregate(context,results):
    parts=[]
    for name,outcome in results.items():
        group=context.test.loc[context.large,['event','start','Dest']].copy()
        group['size']=1
        for key in METRICS:
            group[key]=outcome[key][context.large]
        events=group.groupby(['event','start','Dest'],sort=True).sum().reset_index()
        assert events['size'].sum()==context.large.sum()
        events['rule']=name
        events['scenario']=context.scenario
        parts.append(events)
    return pd.concat(parts,ignore_index=True)


def confidence(events,draws,family=7,metrics=METRICS):
    rows=[]
    for scenario,section in events.groupby('scenario'):
        for group in ['start','Dest']:
            blocks=section.groupby(['rule',group])[list(metrics)+['size']].sum()
            base=blocks.loc['insertion']
            generator=np.random.default_rng(104729)
            multiplicity=generator.multinomial(len(base),np.full(len(base),1/len(base)),size=draws)
            denominator=multiplicity@base['size'].to_numpy()
            for name in section.rule.unique():
                if name=='insertion':
                    continue
                pd.testing.assert_series_equal(base['size'],blocks.loc[name,'size'])
                difference=base-blocks.loc[name]
                for key,factor in metrics.items():
                    contrast=factor*difference[key].to_numpy()
                    point=contrast.sum()/base['size'].sum()
                    samples=(multiplicity@contrast)/denominator
                    low,high=np.quantile(samples,[.025,.975])
                    adjusted_low,adjusted_high=np.quantile(samples,[.025/family,1-.025/family])
                    rows.append([scenario,group,name,key,point,low,high,adjusted_low,adjusted_high])
    return pd.DataFrame(rows,columns=['scenario','group','reference','metric','delta','lower','upper','joint_lower','joint_upper'])


def compare(data,smoke=False):
    phase='smoke' if smoke else 'tune'
    settings=json.loads((FOLDER/phase/'settings.json').read_text())['settings']
    directory=FOLDER/('mini' if smoke else 'evaluation')
    directory.mkdir(parents=True,exist_ok=True)
    if not smoke:
        assert (FOLDER/'mini/contrasts.csv').exists()
    tables=[]
    rows=[]
    for scenario in ('main','strict','forecast','limited','fixed'):
        context=Context(data,scenario)
        methods={'record':None,'pairs':None,'linear10':None,'least':None,'cap':None}
        methods.update({name:value for name,value in settings.items() if scenario=='main' or name not in FAMILIES})
        methods.update(variants(settings))
        results={}
        for name,setting in methods.items():
            repeats=(2 if smoke else 50) if name in FAMILIES else 1
            summary,outcome=context.assess(name,setting,repeats)
            rows.append(summary)
            results[name]=outcome
        if scenario=='fixed':
            for key in METRICS:
                np.testing.assert_array_equal(results['insertion'][key],results['no_spill'][key])
        if scenario=='main':
            assert np.isfinite([row['log'] for row in rows]).all()
            if not smoke:
                expected=pd.read_csv(FOLDER.parent/'test_run/changes.csv').query("scenario=='dynamic'").set_index('rule')
                for row in rows:
                    if row['rule'] in ('pairs','linear10','least','cap'):
                        np.testing.assert_allclose(row['log'],expected.loc[row['rule'],'log'],atol=1e-8)
        print('Finished',scenario,len(methods),'rules',flush=True)
        tables.append(aggregate(context,results))
    event=pd.concat(tables,ignore_index=True)
    contrasts=confidence(event,300 if smoke else 12000)
    samples=pd.DataFrame(rows)
    estimates=samples.set_index(['scenario','rule'])
    expected=[estimates.at[(row.scenario,'insertion'),row.metric]-estimates.at[(row.scenario,row.reference),row.metric] for row in contrasts.itertuples()]
    np.testing.assert_allclose(contrasts.delta,expected,atol=1e-10)
    event.to_csv(directory/'events.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    samples.to_csv(directory/'outcomes.csv',index=False)
    contrasts.to_csv(directory/'contrasts.csv',index=False)
    print(samples.query("scenario=='main'")[['rule','time','pairs','log','high','moved','bins','pulse','none','mc_se']].round(3).to_string(index=False))
    print(contrasts.query("scenario=='main' and group=='start' and metric=='log'")[['reference','delta','lower','upper','joint_upper']].round(3).to_string(index=False))
