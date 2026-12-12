"""Execute the fixed comparison. All plots read the resulting tables separately."""
import argparse
import json
import random
import time
from replay import Forecast, RULES, make_options, predict, run, weights
from prepare_panel import DATA, OUT, ROOT, prepare
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

ENDPOINTS=['time','ground','flight','pairs','high','log','bins','pulse','none','moved']
CONTRASTS=[('price','linear10'),('pairs','linear10'),('cap','price'),('pairs','fast'),('pairs','price')]


def gradient(frame):
    rows=[]
    sample=frame[frame.eligible].copy()
    sample['pair']=sample.event.astype(str)+'_'+sample.Div1Airport
    sample['elapsed']=np.log1p(sample.minute-sample.groupby('event').minute.transform('min'))
    sample['rank']=sample.groupby('event').minute.rank(method='average')/sample['size']
    sample['logtime']=np.log(sample.Div1TotalGTime.clip(lower=5))
    sample['burst']=np.log1p(sample.prior15)
    sample['open']=np.log1p(sample.active)
    for width,effect,extra in [(30,'event',[]),(60,'event',[]),(90,'event',[]),(60,'pair',[]),(60,'pair',['open','burst'])]:
        counts=sample['prior'+str(width)]
        sample['load']=np.log1p(counts)
        names=[]
        for lower,upper in [(1,1),(2,3),(4,7),(8,9999)]:
            name='at'+str(lower)
            names.append(name)
            sample[name]=counts.between(lower,upper).astype(float)
        for target,inputs in [('wait',names),('logtime',['load'])]:
            controls=inputs+extra+['rank','elapsed']
            matrix=sample[[target]+controls]
            matrix=matrix-matrix.groupby(sample[effect]).transform('mean')
            fitted=OLS(matrix[target],matrix[controls]).fit()
            covariance=cov_cluster_2groups(fitted,pd.factorize(sample.start)[0],pd.factorize(sample.Div1Airport)[0])[0]
            for index,key in enumerate(controls):
                rows.append([width,effect,'+'.join(extra) or 'base',target,key,float(fitted.params[key]),float(np.sqrt(max(0,covariance[index,index])))])
    return pd.DataFrame(rows,columns=['window','effect','extra','outcome','term','estimate','se'])


def distribution(frame,model):
    predictions=predict(model,frame)
    values=frame[['event','day','Dest','prior60','active','wait','size']].copy()
    values['bin']=pd.cut(values.prior60,[-1,0,1,3,7,np.inf],labels=['0','1','2-3','4-7','8+'])
    for key,prob in predictions.items():
        values[key]=prob
    calibration=values.groupby('bin',observed=True).agg(n=('wait','size'),cases=('wait','sum'),days=('day','nunique'),events=('event','nunique'),observed=('wait','mean'),**{name:(name,'mean') for name in predictions})
    metrics=[]
    for tag,selection in [('all',values),('large',values[values['size']>=10])]:
        for name in predictions:
            metrics.append([tag,name,len(selection),selection.wait.sum(),selection[name].sum(),np.mean((selection[name]-selection.wait)**2),roc_auc_score(selection.wait,selection[name])])
    return calibration,pd.DataFrame(metrics,columns=['sample','model','n','cases','expected','brier','auc'])


def summarize(test,runs,tag):
    selected=test['size'].ge(10).to_numpy() if tag!='all' else np.ones(len(test),dtype=bool)
    observed=runs['record']
    rows=[]
    for rule,results in runs.items():
        row={'scenario':tag,'rule':rule,'n':int(selected.sum())}
        for key in ENDPOINTS:
            row[key]=float(results[key][selected].sum())
        row['revised_minutes']=float(results['shift'][selected].sum())
        row['higher']=int((pd.Series((results['log']-observed['log'])[selected]).groupby(test.event.to_numpy()[selected]).sum()>1e-8).sum())
        rows.append(row)
    return rows


def event_table(test,runs):
    tables=[]
    for name,values in runs.items():
        stored=test[['event','start','Dest','size','wait']].copy()
        for key in ENDPOINTS:
            stored[key]=values[key]
        stored=stored[stored['size']>=10].groupby(['event','start','Dest','size']).sum().reset_index()
        stored['rule']=name
        tables.append(stored)
    return pd.concat(tables,ignore_index=True)


def intervals(event):
    rows=[]
    for cluster in ['start','Dest']:
        blocks=event.groupby(['rule',cluster])[ENDPOINTS+['size']].sum()
        denominator=blocks.loc['record','size'].to_numpy()
        generator=np.random.default_rng(6821)
        indices=generator.integers(len(denominator),size=(4000,len(denominator)))
        for first,second in [(rule,'record') for rule in RULES[1:]]+CONTRASTS:
            for name in ENDPOINTS:
                diff=blocks.loc[first,name].to_numpy()-blocks.loc[second,name].to_numpy()
                factor=1 if name in ('time','ground','flight','pairs') else 1000
                draws=factor*diff[indices].sum(axis=1)/denominator[indices].sum(axis=1)
                rows.append([cluster,first,second,name,factor*diff.sum()/denominator.sum(),*np.quantile(draws,[.025,.975])])
    return pd.DataFrame(rows,columns=['cluster','first','second','measure','point','lower','upper'])


def model_draws(train,later,test,plan,repeats):
    output=[]
    day=pd.factorize(test.start)[0]
    eligible=test['size'].ge(10).to_numpy()
    for seed in range(repeats):
        generator=np.random.default_rng(12608+seed)
        decision=Forecast(train,weights(train,generator),True)
        evaluation=Forecast(later,weights(later,generator))
        full=run(plan,decision,evaluation,['record','fast','price','linear10','pairs','cap'])
        multiplier=generator.multinomial(day.max()+1,np.full(day.max()+1,1/(day.max()+1)))[day]*eligible
        if not multiplier.sum():
            continue
        for rule in full:
            data={'seed':seed,'rule':rule,'highest':decision.price[-1]}
            for key in ('time','pairs','log','bins','none'):
                data[key]=float(np.average(full[rule][key]-full['record'][key],weights=multiplier))*(1000 if key in ['log','bins','none'] else 1)
            output.append(data)
        if seed%25==0:
            print('development refits',seed+1,flush=True)
    return pd.DataFrame(output)


def study(mode):
    check=json.loads((OUT/'check.json').read_text())
    assert check['prefix']==900
    frame,airports,flow=prepare()
    train=frame[frame.year.eq(2024)].reset_index(drop=True)
    later=frame[frame.year.eq(2025)].reset_index(drop=True)
    small=mode=='check'
    if small:
        test=later.head(1800).copy()
    elif mode=='development':
        test=later.copy()
    else:
        assert (OUT/'check_run/complete.json').exists()
        test=frame[frame.year.eq(2026)].reset_index(drop=True)
        assert test.month.nunique()==len(json.loads((DATA/'manifest.json').read_text()))
    target=OUT/(mode+'_run')
    target.mkdir(parents=True,exist_ok=True)
    decision=Forecast(train,weights(train,None),True)
    evaluator=Forecast(later,weights(later,None))
    options=make_options(train,test,airports)
    if mode in ('refit','check'):
        refits=model_draws(train,later,test,options,2 if small else 200)
        assert np.isfinite(refits['log']).all()
        refits.to_csv(target/'refits.csv',index=False)
        if not small:
            print(refits.groupby('rule')[['log','pairs','time']].quantile([.025,.975]).round(3).to_string())
            return
    regimes={'dynamic':{},'fixed':{'fixed':True},'lead15':{'lead':15},'lead45':{'lead':45},'landed':{'strict':True}}
    main=run(options,decision,evaluator)
    assert np.array_equal(main['record']['prior'],test.prior60)
    calibration,scores=distribution(test,evaluator)
    calibration.to_csv(target/'calibration.csv')
    scores.to_csv(target/'predict.csv',index=False)
    gradient(pd.concat([train,later],ignore_index=True)).to_csv(target/'development_gradient.csv',index=False)
    gradient(test).to_csv(target/'gradient.csv',index=False)
    event=event_table(test,main)
    event.to_csv(target/'events.csv',index=False)
    intervals(event).to_csv(target/'contrasts.csv',index=False)
    rows=summarize(test,main,'all')
    for tag,params in regimes.items():
        plan=options if tag=='dynamic' else make_options(train,test,airports,**params)
        measures=main if tag=='dynamic' else run(plan,decision,evaluator)
        rows.extend(summarize(test,measures,tag))
    rows.extend(summarize(test,run(options,decision,evaluator,budget=True),'restricted'))
    draws=2 if small else 50
    for rule in ('sample2','sample3'):
        pooled={}
        for draw in range(draws):
            options['random']=random.Random(3824+draw)
            result=run(options,decision,evaluator,[rule])[rule]
            for name,value in result.items():
                pooled[name]=pooled.get(name,0)+value/draws
        rows.append(summarize(test,{'record':main['record'],rule:pooled},'dynamic')[1])
    table=pd.DataFrame(rows)
    table.to_csv(target/'policies.csv',index=False)
    print(table[table.scenario.eq('dynamic')][['rule','n','time','pairs','log','none','moved','higher']].round(3).to_string(index=False))
    big=test['size'].ge(10)
    concentration=options['options'].groupby('index').size()
    sample=test[big]
    info={'counts':flow,'training_increments':decision.price.tolist(),'events':int(sample.event.nunique()),'flights':len(sample),
        'multichoice':int((concentration[big]>1).sum()),'destinations':int(sample.Dest.nunique()),'sites':int(sample.Div1Airport.nunique()),
        'days':int(sample.start.nunique()),'mean_choices':float(concentration[big].mean()),'all_events':int(test.event.nunique()),
        'all_flights':len(test),'release':float(test.reported_release.mean()),'end':test.FlightDate.max(),
        'n_eligible':int(test.eligible.sum()),'events_eligible':int(test.loc[test.eligible,'event'].nunique()),
        'test_year':int(test.year.iloc[0]),'unique_support':int(test.Div1Airport.isin(set(later.Div1Airport)).sum()),
        'fit_ground_slope':float(decision.ground.coef_[-1]),'eval_slope':float(evaluator.models['log'].coef_.ravel()[-1]),
        'eval_ground_slope':float(evaluator.ground.coef_[-1])}
    print(info,flush=True)
    (target/'complete.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','development','test','refit'])
    with threadpool_limits(limits=1):
        study(parser.parse_args().mode)
