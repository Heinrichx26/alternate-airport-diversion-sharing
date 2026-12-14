"""Independent policy and evaluation clocks with a common set of airport choices."""
from prepare_panel import OUT,prepare
from replay import Forecast,weights,make_options,select,evaluate
from alternatives import restrict
from clock_check import forecast
from routing import stations,insertion
import numpy as np
import pandas as pd

FOLDER=OUT/'routing'
METRICS={'time':1,'pairs':1,'log':1000,'high':100,'moved':100,'none':1000,'bins':1000,'pulse':1000}
FAMILIES={'speed':[1],'power':[2,3,5],'rank':[2,4,9],'sparse':[1,2,3],'reusable':[2,4,8]}


def panel(stage):
    frame,airports,_=prepare()
    train=frame[frame.year.eq(2024)].reset_index(drop=True)
    later=frame[frame.year.eq(2025)].reset_index(drop=True)
    evaluation=frame[frame.year.eq(2026)].reset_index(drop=True)
    sample=later.head(1800).copy() if stage=='smoke' else later if stage=='tune' else evaluation
    return train,later,sample,airports


class Context:
    def __init__(self,data,scenario='main',generator=None):
        train,later,test,airports=data
        self.scenario=scenario
        if scenario=='forecast':
            predicted=forecast(train,test[['FlightDate','Origin','Dest','DepTime']],airports)
            test=test.assign(projected=predicted).sort_values(['projected','FlightDate','Reporting_Airline','Flight_Number_Reporting_Airline','Origin','Dest'],kind='stable').reset_index(drop=True)
            requests=test[['Dest','Div1Airport','Reporting_Airline','month','distance','projected']].rename(columns={'projected':'minute'})
        else:
            requests=test
        self.test=test
        self.large=test['size'].ge(10).to_numpy()
        self.policy=Forecast(train,weights(train,None),True)
        self.own=Forecast(train,weights(train,None))
        self.judge=Forecast(later,weights(later,None))
        plan=make_options(train,requests,airports,fixed=scenario=='fixed')
        if scenario=='strict':
            restrict(plan,train,test,airports)
        plan['base']=plan['flights']+self.policy.offsets(plan['meta'])['ground']
        plan['risk']=self.own.offsets(plan['meta'])['log']
        plan['risk_slope']=self.own.models['log'].coef_.ravel()[-1]
        plan['time_slope']=self.policy.ground.coef_[-1]
        plan['service']=stations.station_inputs(train,plan['sites'])
        self.plan=plan
        self.scoring=plan.copy()
        meta=plan['meta']
        if scenario=='forecast':
            options=plan['options'].copy()
            actual=test.minute.to_numpy()
            indices=options['index'].to_numpy()
            shifted=actual[indices]+plan['times']-options.stamp.to_numpy()
            self.scoring['times']=shifted
            self.invalid=(np.minimum(shifted,actual[indices])<=options.stamp.to_numpy()-30)
            for zone,rows in options.groupby('zone').groups.items():
                options.loc[rows,'hour']=pd.to_datetime(shifted[rows],unit='m',utc=True).tz_convert(zone).hour
            meta=list(zip(options.dest,options.carrier,options.month,options.hour,options.airport))
        self.scoring['eval']=self.judge.offsets(meta)
        self.original=self.score(plan['original'])
        np.testing.assert_array_equal(self.original['prior'],test.prior60.to_numpy())

    def score(self,selection):
        if self.scenario=='forecast':
            selection=np.where(self.invalid[selection],self.plan['original'],selection)
        return evaluate(self.scoring,selection,self.judge)

    def summarize(self,outcome):
        return {metric:scale*(outcome[metric][self.large]-self.original[metric][self.large]).mean() for metric,scale in METRICS.items()}

    def assess(self,name,setting=None,repeats=1,dispatch=None):
        messages=[]
        fallbacks=[]
        simulations=[]
        sums={key:np.zeros(len(self.test)) for key in METRICS}
        for seed in range(repeats):
            if dispatch is not None or name in FAMILIES:
                choice,updates,rejected=(dispatch or stations.dispatch)(self.plan,name,setting,seed)
                messages.append(updates)
                fallbacks.append(rejected)
            elif setting is None:
                choice=select(self.plan,self.policy,name,self.scenario=='limited')
            else:
                choice=insertion.route(self.plan,setting,self.scenario=='limited')
            result=self.score(choice)
            for key in METRICS:
                sums[key]+=result[key]/repeats
            simulations.append(self.summarize(result)['log'])
        summary=self.summarize(sums)
        summary.update(rule=name,setting=str(setting),scenario=self.scenario,repeats=repeats,mc_se=float(np.std(simulations,ddof=1)/np.sqrt(repeats)) if repeats>1 else 0.,messages=np.mean(messages or [0]),fallbacks=np.mean(fallbacks or [0]))
        return summary,sums
