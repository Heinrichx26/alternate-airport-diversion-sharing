"""Observed station activity, forecast calibration and risk by landing order."""
import argparse
import json
from collections import defaultdict
from itertools import groupby

from prepare_panel import DATA
from replay import select, threadpool_limits
from routing import insertion, stations
from routing.context import Context, FOLDER, panel
from routing.evaluation import variants
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups


def station_estimates(sample, traffic):
    pd.testing.assert_frame_equal(sample[['event', 'Div1Airport', 'minute']], traffic.iloc[:, :3])
    target = sample.join(traffic.iloc[:, 3:]).loc[lambda rows: rows.eligible].copy()
    target['elapsed'] = np.log1p(target.minute - target.groupby('event').minute.transform('min'))
    target['rank'] = target.groupby('event').minute.rank() / target['size']
    target['arrivals'] = np.log1p(target.landings)
    target['gates'] = np.log1p(target.completed)
    target['taxi'] = np.log1p(target.taxi_minutes / target.completed.clip(lower=1))
    target['empty'] = target.completed.eq(0).astype(float)
    target['burst'] = np.log1p(target.prior15)
    target['present'] = np.log1p(target.active)
    controls = ['rank', 'elapsed']
    demand = ['arrivals', 'gates', 'taxi', 'empty']
    groups = ['one', 'two', 'four', 'eight']
    for key, lower, upper in zip(groups, [1, 2, 4, 8], [1, 3, 7, np.inf]):
        target[key] = target.prior60.between(lower, upper).astype(float)
    results = []
    for name, adjustments in [('base', []), ('routine', demand), ('combined', demand + ['burst', 'present']),
                              ('carrier', demand + ['burst', 'present']), ('interior', demand + ['burst', 'present'])]:
        part = target
        if name == 'interior':
            part = part[part.day.gt(sample.day.min()) & part.day.lt(sample.day.max())]
        variables = part[['wait'] + groups + controls + adjustments]
        if name in ('carrier', 'interior'):
            variables = variables.join(pd.get_dummies(part.Reporting_Airline, drop_first=True, dtype=float))
        centred = variables - variables.groupby([part.event, part.Div1Airport]).transform('mean')
        fit = OLS(centred.wait, centred.drop(columns='wait')).fit()
        variance = cov_cluster_2groups(fit, pd.factorize(part.start)[0], pd.factorize(part.Div1Airport)[0])[0]
        for index, key in enumerate(groups):
            estimate = 100 * fit.params[key]
            error = 100 * np.sqrt(max(0, variance[index, index]))
            results.append(dict(model=name, group=key, count=len(part), events=part.event.nunique(),
                                observed=part[key].sum(), estimate=estimate, se=error,
                                lower=estimate-1.96*error, upper=estimate+1.96*error))
    return pd.DataFrame(results)


def before_later_requests(sites, minutes, stamps):
    known = np.zeros(len(sites), dtype=int)
    committed = defaultdict(list)
    for stamp, members in groupby(range(len(sites)), key=stamps.__getitem__):
        batch = list(members)
        for index in batch:
            committed[sites[index]].append(minutes[index])
        for index in batch:
            history = committed[sites[index]]
            known[index] = sum(minutes[index]-60 <= other < minutes[index] for other in history)
            if len(history) > 60:
                committed[sites[index]] = [minute for minute in history if minute >= stamp - 90]
    return known


def order_effect(context, chosen, outcome, smoke):
    plan = context.plan
    sites = plan['sites'][chosen]
    times = plan['times'][chosen]
    stamps = np.array(plan['stamps'])
    known = before_later_requests(sites, times, stamps)
    additions = outcome['prior'] - known
    assert np.min(additions) >= 0
    if smoke:
        for index, minute in enumerate(times):
            later = (stamps > stamps[index]) & (sites == sites[index]) & (times >= minute-60) & (times < minute)
            assert additions[index] == later.sum()
    slope = context.judge.models['log'].coef_.ravel()[-1]
    earlier = expit(context.scoring['eval']['log'][chosen] + slope * np.log1p(known))
    remainder = outcome['log'] - earlier
    np.testing.assert_allclose(remainder[additions == 0], 0., atol=1e-14)
    return dict(reversals=additions, affected=(additions > 0).astype(int), extra=remainder,
                other=earlier, total=outcome['log'])


def contrasts(sample, traces, draws):
    events = []
    for rule, counts in traces.items():
        events.append(sample[['event', 'start', 'Dest']].assign(**counts, flights=1, rule=rule))
    by_event = pd.concat(events).groupby(['rule', 'event', 'start', 'Dest']).sum().reset_index()
    results = []
    for unit in ['start', 'Dest']:
        fields = ['flights', 'reversals', 'affected', 'extra', 'other', 'total']
        blocks = by_event.groupby(['rule', unit])[fields].sum()
        base = blocks.loc['insertion']
        frequency = np.random.default_rng(15217).multinomial(len(base), np.full(len(base), 1 / len(base)), size=draws)
        sizes = frequency @ base.flights.to_numpy()
        for name in traces:
            values = blocks.loc[name]
            for field in fields[1:]:
                differences = 1000 * (base[field] - values[field]).to_numpy()
                lower, upper = np.quantile((frequency @ differences) / sizes, [.025, .975])
                results.append(dict(unit=unit, rule=name, metric=field, count=values[field].sum(),
                                    rate=1000*values[field].sum()/len(sample), delta=differences.sum()/len(sample),
                                    lower=lower, upper=upper))
    return pd.DataFrame(results), by_event


def offsets_by_month(sample, baseline, smoke):
    months = pd.to_datetime(sample.start).dt.to_period('M')
    observed = sample.wait.to_numpy()
    estimates = logit(baseline)
    shifts = np.full(len(sample), np.nan)
    reports = []
    if smoke:
        segments = [(1, np.arange(len(sample)) < len(sample)//2, np.arange(len(sample)) >= len(sample)//2)]
    else:
        segments = [(month.month, (months < month-1).to_numpy(), (months == month).to_numpy())
                    for month in pd.period_range('2026-04', '2026-09', freq='M')]
    for month, training, testing in segments:
        assert not np.any(training & testing) and observed[training].sum() > 0
        if not smoke:
            assert sample.day[training].max() < sample.start[testing].min()
        offset = brentq(lambda value: expit(estimates[training]+value).sum()-observed[training].sum(), -25, 25)
        shifts[testing] = offset
        updated = expit(estimates[testing]+offset)
        actual = observed[testing]
        reports.append(dict(month=month, training=training.sum(), evaluation=testing.sum(), shift=offset,
                            actual=actual.sum(), original=baseline[testing].sum(), updated=updated.sum(),
                            brier=np.mean((actual-baseline[testing])**2), updated_brier=np.mean((actual-updated)**2)))
    return shifts, pd.DataFrame(reports)


def run(smoke):
    folder = FOLDER / ('mini' if smoke else 'evaluation')
    if not smoke:
        assert (FOLDER / 'mini/sequence.csv').exists()
    source = FOLDER / ('smoke' if smoke else 'tune')
    parameters = json.loads((source/'extra.json').read_text())['settings']
    parameters.update(variants(parameters))
    train, later, test, airports = panel('evaluate')
    if smoke:
        test = test.loc[test.month.eq(1)].reset_index(drop=True)
    traffic = pd.read_csv(DATA / 'routine_traffic.csv').iloc[:len(test)].copy()
    estimates = station_estimates(test, traffic)
    if not smoke:
        assert len(test) == 15885 and len(estimates) == 20
        assert abs(estimates.query("model == 'base' and group == 'four'").estimate.item()-6.60) < .005
    print(estimates.query("group == 'four'").round(3).to_string(index=False), flush=True)
    context = Context((train, later, test, airports))
    sample = test[context.large].reset_index(drop=True)
    baseline = context.original['log'][context.large]
    shifts, calibration = offsets_by_month(sample, baseline, smoke)
    eligible = np.isfinite(shifts)
    print(calibration.round(5).to_string(index=False), flush=True)
    trajectories = {}
    rescored = []
    grid = ['record', 'linear10', 'pairs', 'pair_tuned', 'direct_tuned', 'no_spill', 'insertion',
            'limited_direct', 'limited_full', 'sparse']
    original = pd.read_csv(folder/'expanded.csv', index_col='rule')
    for name in grid:
        repetitions = (2 if smoke else 50) if name == 'sparse' else 1
        raw = np.zeros(len(sample))
        updated = np.zeros(len(sample))
        for seed in range(repetitions):
            if name in ('record', 'linear10', 'pairs'):
                chosen = select(context.plan, context.policy, name)
            elif name == 'sparse':
                chosen = stations.dispatch(context.plan, name, parameters[name], seed)[0]
            else:
                chosen = insertion.route(context.plan, parameters[name])
            result = context.score(chosen)
            probability = result['log'][context.large]
            raw += probability / repetitions
            updated += expit(logit(probability)+shifts) / repetitions
            if repetitions == 1:
                values = order_effect(context, chosen, result, smoke)
                trajectories[name] = {key: value[context.large] for key, value in values.items()}
        if not smoke and name in original.index:
            np.testing.assert_allclose(1000*(raw-baseline).mean(), original.at[name, 'log'], atol=1e-9)
        rescored.append(dict(rule=name, original=raw[eligible].sum(), updated=updated[eligible].sum(), flights=eligible.sum()))
    comparison, events = contrasts(sample, trajectories, 250 if smoke else 12000)
    assert comparison.query("rule == 'record' and metric == 'reversals'")['count'].eq(0).all()
    rescored = pd.DataFrame(rescored).set_index('rule')
    for metric in ['original', 'updated']:
        rescored[metric+'_change'] = 1000*(rescored[metric]-rescored.at['record', metric])/eligible.sum()
    print(rescored.round(4).to_string(), flush=True)
    print(comparison.query("unit == 'start' and rule in ['no_spill','insertion','direct_tuned','pairs']").round(4).to_string(index=False), flush=True)
    for frame, name in [(comparison, 'sequence'), (events, 'sequence_events'), (estimates, 'station'),
                        (calibration, 'monthly'), (rescored.reset_index(), 'rescored')]:
        frame.to_csv(folder / (name+'.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    with threadpool_limits(limits=1):
        run(parser.parse_args().smoke)
