"""Additional checks of the order mechanism, calibration and time errors."""
import argparse
import json
from collections import defaultdict
from itertools import groupby

from replay import Forecast, make_options, run, select, weights, threadpool_limits
from prepare_panel import OUT, prepare, history
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups


def exposure(sites, times, destinations):
    output=np.zeros(len(times))
    common=output.copy()
    for indices in pd.Series(sites).groupby(pd.Series(sites)).indices.values():
        minutes=times[indices]
        order=indices[np.argsort(minutes,kind='stable')]
        clock=times[order]
        for position,upper in enumerate(np.searchsorted(clock,clock+60,side='right')):
            first=order[position]
            others=order[position+1:upper]
            output[first]+=len(others)*.5
            output[others]+=.5
            separate=others[destinations[others]!=destinations[first]]
            common[first]+=len(separate)*.5
            common[separate]+=.5
    return output,common


def inversion(plan, chosen, decision, rule):
    bookings=defaultdict(list)
    rows=[]
    for stamp,group in groupby(enumerate(plan['stamps']),key=lambda pair:pair[1]):
        current=[index for index,_ in group]
        for index in current:
            alternatives=[]
            for position,station,landing,keep in plan['groups'][index]:
                bookings[station]=[minute for minute in bookings[station] if minute>=stamp-plan['lead']-60]
                times=np.asarray(bookings[station])
                before=int(((times>=landing-60)&(times<landing)).sum())
                later=int(((times>landing)&(times<=landing+60)).sum())
                ties=int((times==landing).sum())
                cost=plan['base'][position]+decision.ground.coef_[-1]*np.log1p(before)+10*before
                alternatives.append((position, cost, not keep, later, ties))
            prior=min(alternatives,key=lambda row:(row[1],row[2],row[0]))
            pair=min(alternatives,key=lambda row:(row[1]+10*(row[3]+row[4]),row[2],row[0]))
            actual=prior if rule=='linear10' else pair
            assert actual[0]==chosen[index]
            rows.append([len(alternatives),prior[0]!=pair[0],actual[3],actual[4],max(item[3]+item[4] for item in alternatives)])
        for index in current:
            choice=chosen[index]
            bookings[plan['sites'][choice]].append(plan['times'][choice])
    return pd.DataFrame(rows,columns=['choices','switch','later','tied','any_option'])


def calibration(test, estimates, small):
    large=test['size'].ge(10).to_numpy()
    start=pd.to_datetime(test.start)
    training=(start<('2025-03-01' if small else '2026-07-01')).to_numpy()&large
    testing=large&~training
    if small:
        training=large&(np.arange(len(test))<len(test)//2)
        testing=large&~training
    target=test.wait.to_numpy()
    rows=[]
    for family in ['log','bins','pulse','none']:
        recorded=logit(estimates['record'][family])
        offset=brentq(lambda intercept:np.sum(expit(recorded[training]+intercept)-target[training]),-25,25)
        for adjustment in [0.,offset]:
            forecast={name:expit(logit(result[family][testing])+adjustment) for name,result in estimates.items()}
            baseline=forecast['record']
            rows.append(dict(model=family,offset=adjustment,fit=int(training.sum()),test=int(testing.sum()),cases=int(target[testing].sum()),expected=baseline.sum(),brier=np.mean((baseline-target[testing])**2),**{name:1000*(values-baseline).mean() for name,values in forecast.items()}))
    return pd.DataFrame(rows)


def following(test):
    sample=test.copy()
    stations=sample.Div1Airport
    times=sample.minute.to_numpy()
    for width in [15,30,60,120,150]:
        sample['next'+str(width)]=history(stations,-times,width)
    sample['far']=sample.next150-sample.next120
    sample['ties']=sample.groupby(['Div1Airport','minute']).minute.transform('size')-1
    sample=sample[sample.eligible].copy()
    sample['progress']=sample.groupby('event').minute.rank(method='average')/sample['size']
    sample['elapsed']=np.log1p(sample.minute-sample.groupby('event').minute.transform('min'))
    sample['pair']=sample.event.astype(str)+'_'+sample.Div1Airport
    for start,end in [(1,1),(2,3),(4,7),(8,9999)]:
        sample['at'+str(start)]=sample.prior60.between(start,end).astype(float)
    rows=[]
    for width in [15,30,60]:
        sample['future']=sample['next'+str(width)]
        for extra in [[],['far']]:
            names=['future','ties','at1','at2','at4','at8','progress','elapsed']+extra
            values=sample[['wait']+names]
            demeaned=values-values.groupby(sample.pair).transform('mean')
            fit=OLS(demeaned.wait,demeaned[names]).fit()
            cov=cov_cluster_2groups(fit,pd.factorize(sample.start)[0],pd.factorize(sample.Div1Airport)[0])[0]
            for name in ['future','ties']+extra:
                position=names.index(name)
                rows.append([width, bool(extra), name, len(sample),fit.params[name],np.sqrt(max(0,cov[position,position]))])
    return pd.DataFrame(rows,columns=['minutes','later_control','term','n','estimate','se'])


def physical(plan, selections, test, small):
    large=test['size'].ge(10).to_numpy()
    early=test.minute.to_numpy()-plan['lead']+1
    generator=np.random.default_rng(8305)
    rows=[]
    for spread in [0,5,15,30]:
        for draw in range(1 if spread==0 else 3 if small else 200):
            error=generator.integers(-spread,spread+1,size=len(large))
            for rule,selection in selections.items():
                sites=plan['sites'][selection]
                minutes=np.maximum(early,plan['times'][selection]+error)
                counts=history(sites,minutes)
                ties=pd.DataFrame({'site':sites,'time':minutes}).groupby(['site','time']).time.transform('size').to_numpy()-1
                pairs=(counts+history(sites,-minutes)+ties)/2
                rows.append([spread,draw,rule,pairs[large].mean(),(counts[large]>=4).mean()])
    return pd.DataFrame(rows,columns=['spread','draw','rule','pairs','high'])


def checks(small):
    frame,airports,_=prepare()
    train=frame[frame.year==2024].reset_index(drop=True)
    later=frame[frame.year==2025].reset_index(drop=True)
    test=later.head(1800).copy() if small else frame[frame.year==2026].reset_index(drop=True)
    folder=OUT/('diagnostic_check' if small else 'diagnostics')
    folder.mkdir(parents=True,exist_ok=True)
    if not small:
        assert (OUT/'diagnostic_check/verified.json').exists()
    decision=Forecast(train,weights(train,None),True)
    evaluator=Forecast(later,weights(later,None))
    rules=['record','linear10','pairs','cap','fast','price','linear15']
    plan=make_options(train,test,airports)
    estimates=run(plan,decision,evaluator,rules)
    chosen={name:select(plan,decision,name) for name in rules}
    large=test['size'].ge(10).to_numpy()
    fixed=make_options(train,test,airports,fixed=True)
    fixed['base']=fixed['flights']+decision.offsets(fixed['meta'])['ground']
    for budget in [False,True]:
        np.testing.assert_array_equal(select(fixed,decision,'linear10',budget),select(fixed,decision,'pairs',budget))
    stats={'fixed_equal':len(test),'large':int(large.sum()),'different_choices':int(((chosen['linear10']!=chosen['pairs'])&large).sum())}
    for name in ['record','linear10','pairs','cap']:
        selection=chosen[name]
        actual,common=exposure(plan['sites'][selection],plan['times'][selection],test.Dest.to_numpy())
        np.testing.assert_array_equal(actual,estimates[name]['pairs'])
        counts=estimates[name]['prior']
        stats[name]=dict(pairs=float(actual[large].sum()),cross=float(common[large].sum()),n_high=int((counts[large]>=4).sum()),flight=float(estimates[name]['flight'][large].mean()),ground=float(estimates[name]['ground'][large].mean()))
        if name in ['linear10','pairs']:
            audit=inversion(plan,selection,decision,name)[large]
            stats[name].update(switch=int(audit.switch.sum()),later=int(audit.later.sum()),tied=int(audit.tied.sum()),offered=int(audit.any_option.gt(0).sum()),flights=int(audit.later.gt(0).sum()))
    data=calibration(test,estimates,small)
    assert np.isfinite(data.select_dtypes('number')).all().all()
    data.to_csv(folder/'calibration.csv',index=False)
    following(test).to_csv(folder/'subsequent.csv',index=False)
    print(stats,flush=True)
    timing=physical(plan,{name:chosen[name] for name in ['linear10','pairs']},test,small)
    for name in ['pairs','linear10']:
        np.testing.assert_allclose(timing.loc[timing.rule.eq(name)&timing.spread.eq(0),'pairs'],estimates[name]['pairs'][large].mean())
    timing.to_csv(folder/'timing.csv',index=False)
    wide=timing.pivot(index=['spread','draw'],columns='rule',values=['pairs','high'])
    delta=wide.xs('pairs',axis=1,level=1)-wide.xs('linear10',axis=1,level=1)
    summary=delta.groupby('spread').agg(['mean','min','max'])
    summary.to_csv(folder/'timing_summary.csv')
    print(summary.to_string())
    (folder/'verified.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):
        checks(parser.parse_args().smoke)
