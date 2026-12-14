"""Select the first two-station decision changed by one pending arrival."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
import numpy as np
import pandas as pd

from replay import threadpool_limits
from routing.context import Context, FOLDER, panel
from routing.insertion import effects, probability, route


def cases(context, parameters):
    plan = context.plan
    choices = route(plan, parameters)
    price, wait, revision, mode = parameters
    assert mode == 'full'
    history = defaultdict(list)
    examples = []
    comparisons = 0
    changed = 0
    for stamp, members in groupby(range(len(choices)), key=plan['stamps'].__getitem__):
        batch = list(members)
        for index in batch:
            if len(plan['groups'][index]) == 1:
                continue
            items = []
            for position, site, landing, keep in plan['groups'][index]:
                recent = [(minute, value) for minute, value in history[site] if minute >= stamp-90]
                history[site] = recent
                prior, close, spill = effects(recent, landing, plan['risk_slope'])
                own = probability(plan['risk'][position], plan['risk_slope'], prior)
                duration = plan['base'][position] + plan['time_slope']*np.log1p(prior)
                direct = duration + price*close + wait*own + revision*(not keep)
                following = [minute for minute, _ in recent if landing < minute <= landing+60]
                items.append(dict(flight=index, site=site, keep=keep, position=position, decision=stamp-30,
                                  landing=landing, other=following[0] if len(following)==1 else None,
                                  prior=prior, close=close, duration=duration, probability=own, extra=spill,
                                  direct=direct, combined=direct+wait*spill))
            short = min(items, key=lambda row: (row['direct'], not row['keep'], row['position']))
            full = min(items, key=lambda row: (row['combined'], not row['keep'], row['position']))
            assert full['position'] == choices[index]
            if context.large[index]:
                comparisons += 1
                changed += int(short != full)
            if short != full and len(items)==2 and short['close']==1 and short['other'] and full['close']==0:
                examples.extend([short, full])
        for index in batch:
            chosen = choices[index]
            history[plan['sites'][chosen]].append((plan['times'][chosen], plan['risk'][chosen]))
    return pd.DataFrame(examples), dict(comparisons=comparisons, changed=changed)


def run(smoke):
    folder = FOLDER / ('mini' if smoke else 'evaluation')
    if not smoke:
        assert (FOLDER / 'mini/choice_counts.json').exists()
    settings = json.loads((FOLDER / 'tune/extra.json').read_text())['settings']['insertion']
    development = Context(panel('smoke' if smoke else 'tune'))
    examples, counts = cases(development, settings)
    print('Development:', counts, flush=True)
    print(examples.head(2).to_string(index=False), flush=True)
    report = {'development': counts}
    if not smoke:
        assert len(examples) >= 2
        report['evaluation'] = cases(Context(panel('evaluate')), settings)[1]
        print('Evaluation:', report['evaluation'], flush=True)
        examples.to_csv(folder / 'choices.csv', index=False)
    (folder / 'choice_counts.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    with threadpool_limits(limits=1):
        run(parser.parse_args().smoke)
