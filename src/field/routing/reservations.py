"""Golrezaei and Yao: two-type nested allocation with one-period carry-over."""
from collections import defaultdict


class Calendar:
    def __init__(self,capacity):
        self.capacity=capacity
        self.limit=round(capacity/(3-1/2))
        self.period=None
        self.flexible=0
        self.urgent=0
        self.reserved=0

    def advance(self,period):
        if self.period is None:
            self.period=period
        if period==self.period:
            return
        assert period>self.period
        free=self.capacity-self.flexible-self.urgent
        self.flexible=max(0,self.reserved-free) if period==self.period+1 else 0
        self.urgent=0
        self.reserved=0
        self.period=period

    def accept(self,period,flexible):
        self.advance(period)
        if flexible and self.reserved<self.limit:
            self.reserved+=1
            return True
        if self.flexible+self.urgent>=self.capacity:
            return False
        if flexible:
            if self.flexible>=self.limit:
                return False
            self.flexible+=1
        else:
            self.urgent+=1
        return True


def dispatch(plan,capacity):
    books=defaultdict(lambda:Calendar(capacity))
    selected=plan['original'].copy()
    fallbacks=0
    for index,choices in enumerate(plan['groups']):
        hour=(plan['stamps'][index]-plan['lead'])//60
        for position,site,landing,keep in sorted(choices,key=lambda item:(plan['base'][item[0]],not item[3],item[1])):
            if books[site].accept(hour,landing//60>hour):
                selected[index]=position
                break
        else:
            fallbacks+=1
    return selected,0,fallbacks


def check():
    book=Calendar(5)
    assert book.limit==2
    assert [book.accept(0,True) for index in range(5)]==[True,True,True,True,False]
    assert [book.accept(0,False) for index in range(4)]==[True,True,True,False]
    book.advance(1)
    assert (book.flexible,book.urgent,book.reserved)==(2,0,0)
    assert book.accept(1,True)
    book.advance(2)
    assert (book.flexible,book.urgent,book.reserved)==(0,0,0)
    assert all(book.accept(2,False) for index in range(5)) and book.accept(2,True)
    book.advance(4)
    assert book.flexible==0
