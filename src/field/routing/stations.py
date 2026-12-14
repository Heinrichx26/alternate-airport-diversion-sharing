"""Shared tranches of station service times, estimated only on the 2024 panel."""
from collections import Counter, deque
from itertools import groupby
from random import Random
import numpy as np
from routing import power,rank,reusable,sparse,speed


def station_inputs(train,sites):
    values=train.groupby('Div1Airport').Div1TotalGTime.apply(list).to_dict()
    pooled=np.quantile(train.Div1TotalGTime,[.1,.3,.5,.7,.9])
    service={}
    returns={}
    average={}
    for site in set(sites):
        history=values.get(site,[])
        sample=np.array(history+list(pooled)*2)
        duration=np.maximum(1,np.rint(np.quantile(sample,[.1,.3,.5,.7,.9]))).astype(int).tolist()
        service[site]=duration
        average[site]=sum(duration)/len(duration)
        returns[site]=[(minute,count/len(duration)) for minute,count in Counter(duration).items()]
    return service,average,returns


def dispatch(plan,name,parameter,seed):
    generator=Random(62000+seed)
    draws=Random(87000+seed)
    service,means,returns=plan['service']
    selected=plan['original'].copy()
    queues={site:deque() for site in service}
    stations={site:sparse.Station(mean,parameter) for site,mean in means.items()} if name=='sparse' else {}
    inventory=reusable.Pool(parameter,returns,{site:1/mean for site,mean in means.items()}) if name=='reusable' else None
    for stamp,items in groupby(enumerate(plan['groups']),key=lambda pair:plan['stamps'][pair[0]]):
        pending=[]
        if inventory:
            inventory.advance(stamp)
        for index,choices in items:
            if len(choices)>1:
                locations={site:position for position,site,_,_ in choices}
                sites=list(locations)
                loads={}
                for site in sites:
                    if name=='sparse':
                        stations[site].advance(stamp)
                    queue=queues[site]
                    while queue and queue[0]<=stamp:
                        queue.popleft()
                    loads[site]=len(queue)
                if name=='power':
                    assigned=power.choose(sites,loads,parameter,generator)
                elif name=='distinct':
                    assigned=power.distinct(sites,loads,parameter,generator)
                elif name=='rank':
                    assigned=rank.choose(sites,loads,parameter,generator)
                elif name=='speed':
                    assigned=speed.choose(sites,loads,means,generator)
                elif name=='sparse':
                    assigned=sparse.choose(sites,stations,generator)
                elif name=='reusable':
                    assigned=inventory.match(stamp,sites,plan['sites'][selected[index]],generator.random())
                else:
                    raise ValueError(name)
                selected[index]=locations[assigned]
            elif inventory:
                inventory.match(stamp,[choices[0][1]],choices[0][1],generator.random())
            site=plan['sites'][selected[index]]
            duration=service[site][draws.randrange(5)]
            if inventory:
                inventory.occupy(stamp,site,duration)
            else:
                pending.append((site,duration))
        for site,duration in pending:
            if name=='sparse':
                stations[site].advance(stamp)
                stations[site].enter(stamp,duration)
            queue=queues[site]
            queue.append(max(stamp,queue[-1] if queue else stamp)+duration)
    return selected,sum(station.messages for station in stations.values()),inventory.fallbacks if inventory else 0
