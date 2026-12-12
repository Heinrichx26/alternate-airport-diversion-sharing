"""Time-ordered plan revision across destinations, with a separate outcome model."""
import argparse
from bisect import bisect_left, bisect_right, insort
from collections import defaultdict
from itertools import groupby
import json
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits
from prepare_panel import DATA, OUT, prepare, history, distance

RULES=['record','fast','price','linear10','linear12','linear15','least','cap','pairs']


def bucket(values):
    return np.searchsorted([1,2,4,8],values,side='right')


def weights(frame, generator):
    if generator is None:
        return np.ones(len(frame))
    codes,days=pd.factorize(frame.day)
    return generator.multinomial(len(days),np.full(len(days),1/len(days)))[codes]


def pricing(train, weight):
    mask=train.eligible.to_numpy()
    group=pd.factorize(train.event[mask])[0]
    active=weight[mask]
    matrix=np.column_stack([train.wait[mask],np.eye(5)[bucket(train.prior60[mask])][:,1:]])
    sums=np.maximum(1,np.bincount(group,weights=active))
    for col in range(matrix.shape[1]):
        matrix[:,col]-=(np.bincount(group,weights=active*matrix[:,col])/sums)[group]
    matrix*=np.sqrt(active[:,None])
    return np.r_[0,np.linalg.lstsq(matrix[:,1:],matrix[:,0],rcond=None)[0]]


def metadata(frame):
    return list(zip(frame.Dest,frame.Reporting_Airline,frame.month,frame.hour,frame.Div1Airport))


def records(meta):
    for dest,carrier,month,hour,airport in meta:
        yield {'destination':dest,'carrier':carrier,'month':str(month),'period':str(int(hour)//4),'airport':airport}


class Forecast:
    def __init__(self,frame,weight,decision=False):
        self.encoder=DictVectorizer()
        fixed=self.encoder.fit_transform(records(metadata(frame)))
        load=frame.prior60.to_numpy()
        self.ground=Ridge(alpha=20,solver='lsqr',tol=1e-7).fit(self.features(fixed,load,'log'),frame.Div1TotalGTime,sample_weight=weight)
        if decision:
            self.price=pricing(frame,weight)
            return
        self.models={}
        for kind in ['log','bins','none','pulse','active']:
            inputs=self.features(fixed,load,kind,frame.prior15,frame.active)
            self.models[kind]=LogisticRegression(C=.2,max_iter=400,tol=1e-7).fit(inputs,frame.wait,sample_weight=weight)

    @staticmethod
    def features(fixed,load,kind,pulse=None,active=None):
        from scipy.sparse import hstack
        if kind=='none':
            return fixed
        extra=np.log1p(load)[:,None]
        if kind=='bins':
            extra=np.eye(5)[bucket(load)][:,1:]
        if kind=='pulse':
            extra=np.column_stack([extra,np.log1p(pulse)])
        if kind=='active':
            extra=np.column_stack([extra,np.log1p(active)])
        return hstack([fixed,extra],format='csr')

    def offsets(self,meta):
        fixed=self.encoder.transform(records(meta))
        def offset(model):
            return np.asarray(fixed@model.coef_.reshape(-1)[:fixed.shape[1]]).ravel()+model.intercept_
        return {key:offset(model) for key,model in {'ground':self.ground,**getattr(self,'models',{})}.items()}


def make_options(train,test,airports,lead=30,strict=False,fixed=False):
    support=set(train.groupby(['Reporting_Airline','Div1Airport']).size().loc[lambda counts:counts>=2].index)
    prior=defaultdict(list)
    groups=[]
    rows=[]
    for stamp,batch in groupby(test.itertuples(),key=lambda row:row.minute):
        batch=list(batch)
        for flight in batch:
            recent=[(time,airport) for time,airport in prior[flight.Dest] if stamp-time<=60]
            prior[flight.Dest]=recent
            choices={flight.Div1Airport}
            if len(recent)>=2:
                choices.update(airport for time,airport in recent if (not strict or time<stamp-lead) and (flight.Reporting_Airline,airport) in support)
            for airport in sorted(choices):
                rows.append((flight.Index,stamp,flight.Dest,flight.Reporting_Airline,flight.month,airport,flight.Div1Airport,flight.distance))
        for flight in batch:
            prior[flight.Dest].append((stamp,flight.Div1Airport))
    options=pd.DataFrame(rows,columns=['index','stamp','dest','carrier','month','airport','original','baseline'])
    options['km']=distance(airports,options.dest,options.airport)
    options['original_plan']=options.airport.eq(options.original)
    change=np.rint((options.km-options.baseline)*.075).astype(int)
    options['landing']=options.stamp if fixed else options.stamp+change
    allowed=options.km.le(np.maximum(options.baseline+100,1.25*options.baseline)) & (options.stamp+change>options.stamp-lead)
    options=options.loc[allowed|options.original_plan].reset_index(drop=True)
    assert options.original_plan.sum()==len(test)
    options['zone']=options.airport.map(airports.tz)
    for zone,positions in options.groupby('zone').groups.items():
        options.loc[positions,'hour']=pd.to_datetime(options.loc[positions,'landing'],unit='m',utc=True).dt.tz_convert(zone).dt.hour
    meta=list(zip(options.dest,options.carrier,options.month,options.hour,options.airport))
    options['flight']=options.km*.075
    specs=list(zip(options.index,options.airport,options.landing,options.original_plan))
    for index,positions in options.groupby('index',sort=False).indices.items():
        groups.append([specs[position] for position in positions])
    return dict(options=options,meta=meta,groups=groups,stamps=test.minute.tolist(),dest=test.Dest.tolist(),
                original=options.index[options.original_plan].to_numpy(),flights=options.flight.to_numpy(),
                times=options.landing.to_numpy(),sites=options.airport.to_numpy(),lead=lead)


def select(plan,model,rule,restricted=False):
    if rule=='record':
        return plan['original']
    selected=plan['original'].copy()
    traffic=defaultdict(list)
    changed=defaultdict(list)
    pending=[]
    previous=None
    for index,(stamp,dest,choices) in enumerate(zip(plan['stamps'],plan['dest'],plan['groups'])):
        if stamp!=previous:
            for site,landing in pending:
                insort(traffic[site],landing)
            pending=[]
            previous=stamp
        original=selected[index]
        if len(choices)>1 and (not restricted or not changed[dest] or changed[dest][-1]<=stamp-60):
            ranked=[]
            for position,site,landing,keep in choices:
                booked=traffic[site]
                lower=bisect_left(booked,landing-60)
                count=bisect_left(booked,landing)-lower
                duration=plan['base'][position]+model.ground.coef_[-1]*np.log1p(count)
                score=duration
                if rule=='price':
                    score+=1200*model.price[(count>=1)+(count>=2)+(count>=4)+(count>=8)]
                elif rule.startswith('linear'):
                    score+=int(rule[6:])*count
                elif rule=='pairs':
                    score+=10*(bisect_right(booked,landing+60)-lower)
                elif rule in ('least','sample2','sample3'):
                    score=(count,duration)
                if keep:
                    original_count=count
                ranked.append((score,not keep,position,count))
            if rule.startswith('sample'):
                ranked=plan['random'].sample(ranked,min(len(ranked),int(rule[-1])))
            if rule=='cap':
                ranked=[item for item in ranked if item[3]<4] if original_count>=4 else []
            if ranked:
                selected[index]=min(ranked)[2]
            if selected[index]!=original:
                changed[dest].append(stamp)
        place=selected[index]
        pending.append((plan['sites'][place],plan['times'][place]))
    return selected


def evaluate(plan,selection,model):
    from scipy.special import expit
    sites=plan['sites'][selection]
    minutes=plan['times'][selection]
    loads=history(sites,minutes)
    recent=history(sites,minutes,15)
    pairs=np.zeros(len(selection))
    for positions in pd.Series(sites).groupby(pd.Series(sites)).indices.values():
        times=minutes[positions]
        ordered=np.sort(times)
        pairs[positions]=(np.searchsorted(ordered,times+60,side='right')-np.searchsorted(ordered,times-60)-1)/2
    result={'pairs':pairs,'high':(loads>=4).astype(float),'moved':(selection!=plan['original']).astype(float),
            'flight':plan['flights'][selection],'prior':loads,'shift':np.abs(minutes-plan['times'][plan['original']])}
    offsets=plan['eval']
    result['ground']=np.maximum(1,offsets['ground'][selection]+np.log1p(loads)*model.ground.coef_[-1])
    result['time']=result['flight']+result['ground']
    for kind in ['none','log','bins','pulse']:
        coefficients=model.models[kind].coef_.ravel()
        extra=0
        if kind=='log':
            extra=coefficients[-1]*np.log1p(loads)
        if kind=='bins':
            extra=np.r_[0,coefficients[-4:]][bucket(loads)]
        if kind=='pulse':
            extra=coefficients[-2]*np.log1p(loads)+coefficients[-1]*np.log1p(recent)
        result[kind]=expit(offsets[kind][selection]+extra)
    return result


def predict(model,test):
    fixed=model.encoder.transform(records(metadata(test)))
    outputs={}
    for name,estimator in model.models.items():
        inputs=model.features(fixed,test.prior60.to_numpy(),name,test.prior15,test.active)
        outputs[name]=estimator.predict_proba(inputs)[:,1]
    return outputs


def run(plan,decision,evaluation,rules=RULES,budget=False):
    plan['base']=plan['flights']+decision.offsets(plan['meta'])['ground']
    plan['eval']=evaluation.offsets(plan['meta'])
    return {name:evaluate(plan,select(plan,decision,name,budget),evaluation) for name in rules}


def validate():
    frame,airports,flow=prepare()
    train=frame[frame.year.eq(2024)].reset_index(drop=True)
    later=frame[frame.year.eq(2025)].reset_index(drop=True)
    test=later.head(1800).copy()
    plan=make_options(train,test,airports)
    decision=Forecast(train,weights(train,None),True)
    evaluation=Forecast(later,weights(later,None))
    results=run(plan,decision,evaluation)
    assert np.array_equal(results['record']['prior'],test.prior60)
    observed=predict(evaluation,test)
    for kind in ['log','bins','pulse','none']:
        np.testing.assert_allclose(results['record'][kind],observed[kind],atol=1e-8)
    short=make_options(train,test.head(900).copy(),airports)
    short['base']=short['flights']+decision.offsets(short['meta'])['ground']
    for rule in RULES:
        small=select(short,decision,rule)
        large=select(plan,decision,rule)[:900]
        assert np.array_equal(small,large)
        assert np.isfinite(results[rule]['time']).all()
    restricted=run(plan,decision,evaluation,budget=True)
    assert restricted['fast']['moved'].sum()<=results['fast']['moved'].sum()
    assert results['price']['moved'].sum()>0
    check={'prefix':900,'check':len(test),'options':len(plan['options']),'moved':float(results['price']['moved'].sum()),'risk':decision.price.tolist()}
    print(check,flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'check.json').write_text(json.dumps(check,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        validate()
