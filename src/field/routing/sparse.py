"""Mendelson and Kuang: deterministic mean-service emulator and error-triggered reports."""
from collections import deque


class Station:
    def __init__(self, mean, threshold):
        self.mean=mean
        self.threshold=threshold
        self.real=deque()
        self.estimated=deque()
        self.messages=0

    def advance(self, stamp):
        while self.real or self.estimated:
            event=min(self.real[0] if self.real else float('inf'),self.estimated[0] if self.estimated else float('inf'))
            if event>stamp:
                return
            for queue in (self.real,self.estimated):
                if queue and queue[0]==event:
                    queue.popleft()
            if abs(len(self.real)-len(self.estimated))>=self.threshold:
                self.messages+=1
                self.estimated=deque(event+self.mean*(index+1) for index in range(len(self.real)))

    def enter(self,stamp,duration):
        for queue,service in ((self.real,duration),(self.estimated,self.mean)):
            queue.append(max(stamp,queue[-1] if queue else stamp)+service)


def choose(sites, stations, generator):
    best=min(len(stations[site].estimated) for site in sites)
    return generator.choice([site for site in sites if len(stations[site].estimated)==best])
