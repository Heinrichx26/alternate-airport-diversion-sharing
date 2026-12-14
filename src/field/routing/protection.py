"""Two-class integer protection curves from ordered demand reward ratios."""
from collections import defaultdict
import numpy as np
import pandas as pd
from replay import make_options


def advice(train,airports):
    menus=make_options(train,train,airports)
    flexible=np.array([len(group)>1 for group in menus['groups']],dtype=int)
    demands=pd.DataFrame(dict(site=train.Div1Airport,hour=(train.minute-30)//60,low=flexible,high=1-flexible))
    totals=demands.groupby(['site','hour'])[['low','high']].sum()
    return tuple(int(value) for value in totals.quantile(.95,interpolation='higher'))


def ratio(capacity,low,high,reserve):
    priority=min(high,capacity)
    optimum=2*priority+min(low,capacity-priority)
    accepted=min(low,capacity-reserve)
    earned=accepted+2*min(high,capacity-accepted)
    return earned/optimum if optimum else 1.


def protection(capacity,bounds):
    low_max,high_max=bounds
    scores={}
    for low in range(max(capacity,low_max)+1):
        for reserve in range(capacity+1):
            values=[ratio(capacity,low,high,reserve) for high in range(capacity+1)]
            consistency=min(values[:high_max+1]) if low<=low_max else 1.
            scores[low,reserve]=(consistency,min(values))

    def solve(threshold,criterion):
        previous={}
        for low in range(max(capacity,low_max)+1):
            current={}
            for reserve in range(capacity+1):
                ratios=scores[low,reserve]
                if ratios[0]+1e-12<threshold:
                    continue
                parents=[previous[prior] for prior in (reserve,reserve+1) if prior in previous] if low else [(1.,())]
                if parents:
                    current[reserve]=max((min(value,ratios[criterion]),path+(reserve,)) for value,path in parents)
            previous=current
        return max(previous.values())

    optimum,_=solve(0,0)
    robustness,curve=solve(.95*optimum,1)
    return curve,optimum,robustness


def dispatch(plan,capacity,bounds):
    curve,_,_=protection(capacity,bounds)
    requested=defaultdict(int)
    served=defaultdict(int)
    assigned=defaultdict(int)
    selected=plan['original'].copy()
    fallback=0
    for index,choices in enumerate(plan['groups']):
        hour=(plan['stamps'][index]-plan['lead'])//60
        flexible=len(choices)>1
        for position,site,_,keep in sorted(choices,key=lambda item:(plan['base'][item[0]],not item[3],item[1])):
            block=(site,hour)
            if flexible:
                requested[block]+=1
                reserve=curve[min(requested[block],len(curve)-1)]
                if served[block]>=capacity-reserve:
                    continue
            if assigned[block]<capacity:
                selected[index]=position
                served[block]+=int(flexible)
                break
        else:
            fallback+=1
        assigned[plan['sites'][selected[index]],hour]+=1
    return selected,0,fallback
