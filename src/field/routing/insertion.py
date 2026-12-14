"""Score the additional expected waits created among earlier commitments."""
from math import exp, log1p
from collections import defaultdict
from itertools import groupby


def probability(offset, coefficient, count):
    return 1/(1+exp(-offset-coefficient*log1p(count)))


def effects(booked, landing, coefficient):
    earlier=equal=later=0
    spill=0.0
    for minute,offset in booked:
        if landing-60<=minute<landing:
            earlier+=1
        elif minute==landing:
            equal+=1
        elif landing<minute<=landing+60:
            later+=1
            count=sum(minute-60<=other<minute for other,_ in booked)
            spill+=probability(offset,coefficient,count+1)-probability(offset,coefficient,count)
    return earlier,earlier+equal+later,spill


def route(plan, setting, restricted=False):
    selected=plan['original'].copy()
    history=defaultdict(list)
    changed={}
    unit,price,switch,mode=setting
    risk=plan['risk']
    slope=plan['risk_slope']
    for stamp,items in groupby(enumerate(plan['groups']),key=lambda pair:plan['stamps'][pair[0]]):
        pending=[]
        for index,choices in items:
            dest=plan['dest'][index]
            if len(choices)>1 and (not restricted or stamp-changed.get(dest,-10**10)>=60):
                ranked=[]
                for position,site,landing,keep in choices:
                    recent=[entry for entry in history[site] if entry[0]>=stamp-plan['lead']-60]
                    history[site]=recent
                    count,close,spill=effects(recent,landing,slope)
                    own=probability(risk[position],slope,count)
                    if mode=='no_own':
                        own=0
                    if mode in ('direct','prior_only'):
                        spill=0
                    price_count=count if mode in ('prior_only','prior_count') else close
                    score=plan['base'][position]+plan['time_slope']*log1p(count)
                    score+=unit*price_count+price*(own+spill)+switch*(not keep)
                    ranked.append((score,not keep,position))
                selected[index]=min(ranked)[2]
                if selected[index]!=plan['original'][index]:
                    changed[dest]=stamp
            position=selected[index]
            pending.append((plan['sites'][position],plan['times'][position],risk[position]))
        for site,minute,offset in pending:
            history[site].append((minute,offset))
    return selected
