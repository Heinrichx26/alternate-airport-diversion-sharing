"""Greedy feasible matching of a single unit with reusable service capacity."""
from heapq import heappop,heappush
from random import Random


def dispatch(plan,capacity,seed):
    service,means,_=plan['service']
    generator=Random(87000+seed)
    busy={site:[] for site in service}
    selected=plan['original'].copy()
    fallback=0
    for index,choices in enumerate(plan['groups']):
        stamp=plan['stamps'][index]
        offers=[]
        for position,site,_,_ in choices:
            while busy[site] and busy[site][0]<=stamp:
                heappop(busy[site])
            if len(busy[site])<capacity:
                offers.append((means[site],site,position))
        if offers:
            selected[index]=min(offers)[2]
        else:
            fallback+=1
        site=plan['sites'][selected[index]]
        heappush(busy[site],stamp+service[site][generator.randrange(5)])
    return selected,0,fallback
