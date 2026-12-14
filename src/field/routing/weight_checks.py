"""Matched costs on both clocks and alternative durations on unchanged routes."""
import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from replay import records, threadpool_limits, metadata
from routing.context import Context, FOLDER, panel
from routing.insertion import route
from routing.service_checks import station_estimates
from routing.tuning import settings
from prepare_panel import DATA


def compare_weights(context, smoke):
    combinations = dict(settings(smoke))['insertion']
    eligible = context.large
    results = []
    for pair, wait, revision, _ in combinations:
        scores = {}
        for mode in ('direct', 'full'):
            selection = route(context.plan, (pair, wait, revision, mode))
            scores[mode] = context.score(selection)
        values = {key: factor * (scores['full'][key]-scores['direct'][key])[eligible].mean()
                  for key, factor in [('log', 1000), ('pairs', 1), ('time', 1), ('moved', 100)]}
        results.append(dict(scenario=context.scenario, pair=pair, wait=wait, revision=revision, **values))
    return pd.DataFrame(results)


def durations(context, later, smoke):
    parameters = json.loads((FOLDER / ('smoke' if smoke else 'tune') / 'extra.json').read_text())['settings']
    parameters['no_spill'] = [*parameters['insertion'][:3], 'direct']
    plan = context.plan
    evaluator = context.judge
    history = evaluator.encoder.transform(records(metadata(later)))
    design = evaluator.features(history, later.prior60.to_numpy(), 'log')
    alternatives = evaluator.encoder.transform(records(plan['meta']))
    models = {}
    for threshold in (90, 120, 150, 180):
        label = later.Div1LongestGTime.ge(threshold).astype(int)
        fitted = LogisticRegression(C=.2, max_iter=400, tol=1e-7).fit(design, label)
        models[threshold] = (alternatives @ fitted.coef_[0, :-1] + fitted.intercept_, fitted.coef_[0, -1])
    rows = []
    sample = context.test
    active = sample.loc[context.large]
    traffic = pd.read_csv(DATA/'routine_traffic.csv').iloc[:len(sample)].copy()
    for name in ['record', 'direct_tuned', 'no_spill', 'insertion']:
        chosen = plan['original'] if name == 'record' else route(plan, parameters[name])
        outcome = context.score(chosen)
        for limit, (offset, slope) in models.items():
            predicted = expit(offset[chosen] + slope * np.log1p(outcome['prior']))
            if limit == 120:
                np.testing.assert_allclose(predicted, outcome['log'], atol=1e-10)
            rows.append(dict(rule=name, minutes=limit, observed=active.Div1LongestGTime.ge(limit).sum(),
                             predicted=predicted[context.large].sum(), rate=1000*predicted[context.large].mean()))
    conditions = []
    for limit in models:
        changed = sample.assign(wait=sample.Div1LongestGTime.ge(limit).astype(int))
        estimates = station_estimates(changed, traffic)
        conditions.append(estimates.assign(minutes=limit))
    return pd.DataFrame(rows), pd.concat(conditions, ignore_index=True)


def run(smoke):
    folder = FOLDER / ('mini' if smoke else 'evaluation')
    if not smoke:
        assert (FOLDER / 'mini/matched_weights.csv').exists()
    train, later, test, stations = panel('evaluate')
    if smoke:
        test = test.loc[test.month.eq(1)].reset_index(drop=True)
    inputs = (train, later, test, stations)
    context = Context(inputs)
    rates, estimates = durations(context, later, smoke)
    print(rates.pivot(index='minutes', columns='rule', values='rate').round(4), flush=True)
    print(estimates.query("group=='four' and model=='routine'").round(3).to_string(index=False), flush=True)
    results = pd.concat([compare_weights(context, smoke), compare_weights(Context(inputs, 'forecast'), smoke)])
    assert np.isfinite(results.log).all()
    if not smoke:
        assert len(results) == 160
        saved = pd.read_csv(folder/'contrasts.csv').query("group=='start' and metric=='log' and reference=='no_spill'")
        trimmed = results.query('pair==15 and wait==1800 and revision==0')
        np.testing.assert_allclose(trimmed.log, saved.set_index('scenario').loc[trimmed.scenario].delta, atol=1e-9)
    print(results.groupby('scenario').log.describe().to_string())
    print(results.groupby('scenario').log.apply(lambda values: (values < 0).sum()))
    for frame, name in [(estimates, 'duration_groups'), (rates, 'duration_rates'), (results, 'matched_weights')]:
        frame.to_csv(folder / (name+'.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    with threadpool_limits(limits=1):
        run(parser.parse_args().smoke)
