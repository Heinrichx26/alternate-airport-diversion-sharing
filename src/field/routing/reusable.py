"""Goyal, Iyengar and Udwani: ranked units, fluid returns and Sample G-ALG."""
from math import exp, log, sqrt
from collections import defaultdict
from heapq import heappush, heappop


class Pool:
    def __init__(self,capacity,distributions,rewards):
        self.size=capacity
        self.returns=distributions
        self.value=rewards
        self.probability=1/(1+sqrt(log(capacity)/capacity))
        self.free=defaultdict(lambda:[1.0]*capacity)
        self.actual=defaultdict(int)
        self.events=[]
        self.fallbacks=0

    def advance(self,stamp):
        while self.events and self.events[0][0]<=stamp:
            _,site,index,fraction=heappop(self.events)
            if index==-1:
                self.actual[site]-=1
            else:
                self.free[site][index]=min(1.,self.free[site][index]+fraction)

    def offer(self,sites):
        remaining=1.
        assignments=[]
        used={site:self.free[site].copy() for site in sites}
        while remaining>1e-9:
            candidates=[]
            for site,units in used.items():
                for index in reversed(range(self.size)):
                    if units[index]>1e-9:
                        candidates.append((-self.value[site]*(1-exp(-(index+1)/self.size)),site,index))
                        break
            if not candidates:
                break
            _,site,index=min(candidates)
            portion=min(remaining,used[site][index])
            assignments.append((site,index,portion))
            remaining-=portion
            used[site][index]-=portion
        return assignments

    def match(self,stamp,sites,original,draw):
        sampled=None
        for site,index,fraction in self.offer(sites):
            self.free[site][index]-=fraction
            for duration,weight in self.returns[site]:
                heappush(self.events,(stamp+duration,site,index,weight*fraction))
            if sampled is None and draw<self.probability*fraction:
                sampled=site
            draw-=self.probability*fraction
        if sampled is None or self.actual[sampled]>=self.size:
            self.fallbacks+=1
            return original
        return sampled

    def occupy(self,stamp,site,duration):
        self.actual[site]+=1
        heappush(self.events,(stamp+duration,site,-1,1.))
