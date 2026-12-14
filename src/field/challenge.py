"""Run a smoke test, tune on 2025, then evaluate the frozen additional comparisons."""
import argparse
import json
from replay import threadpool_limits,select
from routing.context import Context,FOLDER,panel,FAMILIES
from routing import tuning,insertion,reusable,sparse,stations
import numpy as np


def smoke_test(data):
    context=Context(data)
    assert insertion.effects([(110,0),(100,0),(40,0),(161,0)],100,.8)[:2]==(1,3)
    assert insertion.effects([(110,0)],100,.8)[2]>0
    assert insertion.effects([(100,0)],100,.8)[2]==0
    for mode,rule in [('full','pairs'),('prior_only','linear10')]:
        np.testing.assert_array_equal(insertion.route(context.plan,(10,0,0,mode)),select(context.plan,context.policy,rule))
    pool=reusable.Pool(2,{'station':[(5,.5),(10,.5)]},{'station':1})
    assert pool.match(0,['station'],'original',0)=='station'
    pool.occupy(0,'station',10)
    pool.advance(5)
    assert pool.free['station']==[1,.5] and pool.actual['station']==1
    pool.advance(10)
    assert pool.free['station']==[1,1] and pool.actual['station']==0
    station=sparse.Station(15,1)
    station.enter(0,5)
    station.advance(6)
    assert not station.estimated and station.messages==1
    train,later,test,airports=data
    short=Context((train,later,test.head(900),airports))
    for name,settings in FAMILIES.items():
        first=stations.dispatch(short.plan,name,settings[0],42)[0]
        second=stations.dispatch(context.plan,name,settings[0],42)[0]
        np.testing.assert_array_equal(first,second[:len(first)])
    np.testing.assert_array_equal(insertion.route(short.plan,(10,600,5,'full')),insertion.route(context.plan,(10,600,5,'full'))[:900])
    chosen=tuning.fit(context,True)
    for scenario in ['strict','forecast','fixed','limited']:
        trial=Context(data,scenario)
        scores,_=trial.assess('insertion',chosen['insertion'])
        assert np.isfinite(scores['time']) and np.isfinite(scores['log'])
    (FOLDER/'smoke/verified.json').write_text(json.dumps({'scope':len(test),'prefix':900,'checks':'passed'}))
    print('Smoke passed: original decisions, prefix, spill, queues, restricted and forecast clocks.',flush=True)


def main(stage):
    data=panel(stage)
    if stage=='smoke':
        smoke_test(data)
        from routing.evaluation import compare
        compare(data,True)
    elif stage=='tune':
        assert (FOLDER/'smoke/verified.json').exists()
        tuning.fit(Context(data))
    elif stage in ['refit-check','refit']:
        from routing.refitting import refit
        refit(stage=='refit-check')
    else:
        from routing.evaluation import compare
        compare(data)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','tune','evaluate','refit-check','refit'])
    with threadpool_limits(limits=1):
        main(parser.parse_args().stage)
