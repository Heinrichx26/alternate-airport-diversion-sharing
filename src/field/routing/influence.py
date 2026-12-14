"""Examine how the risk contrasts depend on the waves contributing to the totals."""
import argparse
import numpy as np
import pandas as pd
from routing.context import FOLDER


def comparison(data, policy, reference, unit, smoke):
    measures = ['flights', 'affected', 'extra', 'other', 'total']
    sums = data.groupby(['rule', unit])[measures].sum()
    treated, control = sums.loc[policy], sums.loc[reference]
    pd.testing.assert_series_equal(treated.flights, control.flights)
    difference = treated - control
    np.testing.assert_allclose(difference.total, difference.other + difference.extra, atol=1e-12)
    retained = treated.flights.sum() - treated.flights
    changes = (difference.sum() - difference).div(retained, axis='index') * 1000
    if smoke:
        for key in treated.index:
            subset = data[data[unit] != key].groupby('rule')[measures].sum()
            raw = 1000 * (subset.loc[policy] - subset.loc[reference]) / subset.at[policy, 'flights']
            np.testing.assert_allclose(changes.loc[key], raw, atol=1e-11)
    changes['flights'] = retained
    return changes.rename_axis('omitted').reset_index().assign(unit=unit, policy=policy, reference=reference)


def run(smoke):
    folder = FOLDER / ('mini' if smoke else 'evaluation')
    if not smoke:
        assert (FOLDER / 'mini/influence.csv').exists()
    waves = pd.read_csv(folder / 'sequence_events.csv')
    assert not waves.duplicated(['rule', 'event']).any()
    pairs = [('insertion', 'no_spill'), ('insertion', 'direct_tuned'), ('insertion', 'pair_tuned'),
             ('limited_full', 'limited_direct')]
    units = ['event', 'start', 'Dest']
    contrasts = pd.concat([comparison(waves, policy, reference, unit, smoke)
                           for policy, reference in pairs for unit in units], ignore_index=True)
    if not smoke:
        assert len(contrasts) == (313 + 152 + 37) * len(pairs)
        assert waves.groupby('rule').flights.sum().eq(6943).all()
    assert np.isfinite(contrasts[['flights', 'affected', 'extra', 'other', 'total']]).all().all()
    print(contrasts.groupby(['reference', 'unit'])[['total', 'extra']].agg(['min', 'max']).round(5).to_string())
    totals = waves.groupby('rule')[['affected', 'extra']].sum()
    print((100 * totals.extra / totals.affected.replace(0, np.nan)).round(4).to_string())
    contrasts.to_csv(folder / 'influence.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args().smoke)
