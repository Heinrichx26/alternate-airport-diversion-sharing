"""Editable, paired statistical displays from archived estimates."""
import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager
import numpy as np
import pandas as pd


NAVY = '#253e59'
TEAL = '#00756d'
RUST = '#ac452c'
GRAY = '#627383'
GRID = '#dce2e6'


def styling():
    available = {font.name for font in font_manager.fontManager.ttflist}
    face = next(name for name in ('Times New Roman', 'Liberation Serif', 'DejaVu Serif') if name in available)
    plt.rcParams.update({'font.family': face, 'font.size': 11, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': True,
                         'axes.linewidth': .65, 'axes.edgecolor': GRAY, 'axes.labelsize': 11,
                         'axes.titleweight': 'bold', 'axes.titlesize': 11, 'axes.titlepad': 6,
                         'axes.labelpad': 4, 'axes.axisbelow': True, 'axes.unicode_minus': True,
                         'xtick.labelsize': 10, 'ytick.labelsize': 10, 'xtick.major.width': .55,
                         'ytick.major.width': .55, 'legend.frameon': False, 'legend.fontsize': 10,
                         'grid.linewidth': .5, 'grid.color': GRID, 'text.color': '#151e25',
                         'legend.handletextpad': .4, 'legend.columnspacing': 1.6})


def marker(symbol, color, label):
    return Line2D([], [], marker=symbol, markersize=5.5, lw=0, color=color, label=label)


def publish(figure, path):
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for axis in figure.axes:
        for labels in [axis.get_xticklabels(), axis.get_yticklabels()]:
            bounds = [text.get_window_extent(renderer) for text in labels if text.get_visible() and text.get_text()]
            for index, box in enumerate(bounds):
                assert not any(box.overlaps(other) for other in bounds[:index]), path
        if axis.get_legend():
            assert not axis.bbox.overlaps(axis.get_legend().get_window_extent(renderer)), path
    for legend in figure.legends:
        assert not any(axis.get_tightbbox(renderer).overlaps(legend.get_window_extent(renderer))
                       for axis in figure.axes), path
        assert not any(text.get_window_extent(renderer).overlaps(legend.get_window_extent(renderer))
                       for text in figure.texts), path
    for extension in ('.svg', '.pdf'):
        figure.savefig(path.with_suffix(extension), bbox_inches='tight', pad_inches=.045)
    plt.close(figure)


def rows(axis, labels):
    axis.spines['left'].set_visible(False)
    axis.set_yticks(-np.arange(len(labels)), labels)
    axis.set_ylim(-len(labels)+.48, .52)
    axis.tick_params(axis='y', length=0, pad=5)
    axis.grid(axis='x')
    axis.axvline(0, lw=.8, color=GRAY)


def example(source, results):
    pair = pd.read_csv(results/'choices.csv').iloc[:2]
    price, wait, revision, mode = json.loads((results.parent/'tune/extra.json').read_text())['settings']['insertion']
    assert revision == 0 and mode == 'full'
    assert pair.site.tolist() == ['DTW', 'BNA']
    figure, axis = plt.subplots(figsize=(7.1, 1.86))
    figure.subplots_adjust(left=.18, right=.98, bottom=.45, top=.95)
    axis.spines['left'].set_visible(False)
    axis.grid(axis='x')
    axis.tick_params(axis='y', length=0, pad=6)
    axis.set(xlim=(0, 251), ylim=(-.51, 1.55), xticks=np.arange(0, 251, 50),
             yticks=[1, 0], yticklabels=['Detroit', 'Nashville'], xlabel='Decision score (aircraft-minutes)')
    offset = np.zeros(2)
    direct = pair.direct.to_numpy()
    parts = [('Flight and ground time', NAVY, pair.duration.to_numpy()),
             ('Close pair', '#667c8c', price*pair.close.to_numpy()),
             ('Own risk', TEAL, wait*pair.probability.to_numpy()),
             ('Risk to others', RUST, wait*pair.extra.to_numpy())]
    np.testing.assert_allclose(direct, pair.combined-wait*pair.extra, atol=1e-7)
    for label, color, values in parts:
        axis.barh([1, 0], values, height=.58, left=offset, label=label, color=color, linewidth=.6, edgecolor='white')
        for index, value in enumerate(values):
            if value > 0:
                axis.text(offset[index]+value/2, 1-index, f'{value:.1f}' if value > 20 else f'{value:.0f}',
                          color='white', ha='center', va='center', fontsize=9.5)
        offset += values
    np.testing.assert_allclose(offset, pair.combined, atol=1e-7)
    for index, total in enumerate(offset):
        axis.text(total+2, 1-index, f'{total:.1f}', ha='left', va='center', fontsize=10, weight='bold')
    figure.legend(loc='lower center', ncol=4, bbox_to_anchor=(.5, -.06), handlelength=1.35)
    publish(figure, source/'choice')


def observed(source, original, results):
    rates = pd.read_csv(original/'calibration.csv')
    estimates = pd.read_csv(original/'gradient.csv')
    adjusted = pd.read_csv(results/'station.csv').query("model=='routine'")
    figure, axes = plt.subplots(1, 2, figsize=(7.25, 3.04))
    figure.subplots_adjust(left=.077, right=.99, bottom=.35, top=.9, wspace=.29)
    groups = ['0', '1', '2–3', '4–7', '8+']
    for index, axis in enumerate(axes):
        axis.set_xlabel('Prior diversions in one hour')
        axis.set_xticks(np.arange(index, 5), groups[index:])
        axis.set_xlim(index-.48, 4.48)
        axis.grid(axis='y')
        axis.set_yticks([0, 3, 6, 9, 12, 15])
        axis.set_ylim(-1 if index else 0, 15.1)
    axes[0].set_title('(a) Frequency of prolonged waits', loc='left')
    axes[0].set_ylabel('Flights with a prolonged wait (%)')
    for index, (key, label, style, color) in enumerate([('observed', 'Observed', 'o', NAVY),
                                                        ('log', 'Hourly count', 's', TEAL),
                                                        ('none', 'Station and flight factors', '^', RUST)]):
        axes[0].plot(np.arange(5)+.17*(index-1), 100*rates[key], style, color=color, label=label, ms=5)
    axes[1].set_title('(b) Difference from zero prior diversions', loc='left')
    axes[1].set_ylabel('Difference (percentage points)')
    axes[1].axhline(0, color=GRAY, lw=.7)
    for index, (factor, label, style, color) in enumerate([('event', 'Event', 'o', NAVY),
                                                           ('pair', 'Event and airport', 's', TEAL),
                                                           ('routine', 'With routine traffic', '^', RUST)]):
        if factor == 'routine':
            values, errors = adjusted.estimate, adjusted.se
        else:
            chosen = estimates.query("window==60 and effect==@factor and extra=='base' and outcome=='wait'")
            chosen = chosen[chosen.term.str.startswith('at')]
            values, errors = 100*chosen.estimate, 100*chosen.se
        axes[1].errorbar(np.arange(1, 5)+.19*(index-1), values, yerr=1.96*errors, color=color,
                         fmt=style, ms=4.3, capsize=2.2, lw=1.05, label=label)
    for axis in axes:
        axis.legend(loc='upper center', bbox_to_anchor=(.5, -.34), ncol=2, fontsize=9.3, columnspacing=1, handlelength=1)
    publish(figure, source/'observed')


def departures(source, original, names):
    data = pd.read_csv(original/'contrasts.csv').query("cluster=='start' and second=='record'").set_index(['first','measure'])
    policies = ['fast', 'price', 'linear10', 'linear12', 'linear15', 'pairs', 'least', 'cap']
    figure, axes = plt.subplots(1, 3, figsize=(7.22, 2.94), sharey=True, layout='constrained')
    for axis, key, title, unit in zip(axes, ['time', 'pairs', 'log'], ['(a) Time', '(b) Close pairs', '(c) Prolonged waits'],
                                       ['Minutes per flight', 'Pairs per flight', 'Waits per 1,000 flights']):
        rows(axis, [names[name] for name in policies])
        for index, name in enumerate(policies):
            row = data.loc[name, key]
            color = TEAL if name == 'pairs' else NAVY
            axis.hlines(-index, row.lower, row.upper, color=color, lw=1.25)
            axis.plot(row.point, -index, 's' if name == 'pairs' else 'o', color=color, ms=4.6)
        axis.set_title(title, loc='left')
        axis.set_xlabel(unit)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        axis.margins(x=.08)
    publish(figure, source/'effects')


def intervals(source, paired, policies, names):
    figure, axis = plt.subplots(figsize=(7.18, 3.92))
    figure.subplots_adjust(left=.205, right=.98, bottom=.23, top=.99)
    rows(axis, [names[name] for name in policies])
    for boundary in [-3.5, -7.5]:
        axis.axhline(boundary, color=GRID, lw=.8)
    for index, (group, label, color, symbol) in enumerate([('start', 'By event start date', TEAL, 'o'),
                                                           ('Dest', 'By intended destination', RUST, 's')]):
        results = paired.loc[group].loc[policies]
        positions = -np.arange(len(results))+.155-.31*index
        axis.errorbar(results.delta, positions, xerr=[results.delta-results.joint_lower, results.joint_upper-results.delta],
                      color=color, fmt=symbol, label=label, ms=3.5, lw=1.05, capsize=1.65)
    axis.set_xlabel('Combined risk minus comparison policy (predicted waits per 1,000 flights)')
    axis.set_xlim(-11.6, .36)
    figure.legend(loc='lower center', bbox_to_anchor=(.55, -.015), ncol=2)
    publish(figure, source/'contrasts')


def workload(source, results, labels):
    data = pd.read_csv(results/'outcomes.csv').set_index(['scenario', 'rule'])
    policies = ['pairs', 'cap', 'pair_tuned', 'direct_tuned', 'insertion']
    figure, axes = plt.subplots(1, 2, figsize=(7.12, 2.69), sharey=True)
    figure.subplots_adjust(left=.19, right=.99, bottom=.325, top=.88, wspace=.12)
    for axis, key, title, unit in zip(axes, ['pairs', 'log'], ['(a) Close pairs', '(b) Prolonged waits'],
                                      ['Pairs per flight', 'Predicted waits per 1,000 flights']):
        rows(axis, [labels[name] for name in policies])
        for index, name in enumerate(policies):
            first, second = (data.at[(scenario, name), key] for scenario in ['main', 'limited'])
            axis.hlines(-index, first, second, color='#9eabb5', lw=1.15)
            axis.plot(first, -index, 'o', ms=5.4, color=TEAL)
            axis.plot(second, -index, 's', ms=5, color=RUST)
        axis.set_xlabel(unit)
        axis.set_title(title, loc='left')
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    figure.legend(handles=[marker('o', TEAL, 'Unrestricted revisions'), marker('s', RUST, 'One revision per destination per hour')],
                  loc='lower center', ncol=2, bbox_to_anchor=(.54, -.016))
    publish(figure, source/'authority')


def sensitivity(source, results):
    values = pd.read_csv(results/'matched_weights.csv')
    figure, axes = plt.subplots(1, 2, figsize=(7.15, 2.82), sharey=True)
    figure.subplots_adjust(left=.112, right=.985, bottom=.32, top=.877, wspace=.075)
    costs = sorted(values.wait.unique())
    for axis, setting, title in zip(axes, ['main', 'forecast'], ['(a) Recorded landing times', '(b) Departure-based forecasts']):
        axis.set_title(title, loc='left')
        axis.grid(axis='y')
        axis.axhline(0, color=GRAY, lw=.85)
        axis.set_ylim(-1.94, .23)
        axis.set_yticks([-1.8, -1.2, -.6, 0])
        for index, cost in enumerate(costs):
            risks = np.sort(values.loc[(values.scenario==setting) & (values.wait==cost), 'log'])
            assert len(risks)==16
            first, median, third = np.quantile(risks, [.25, .5, .75])
            axis.vlines(index, risks[0], risks[-1], lw=1.05, color=NAVY)
            axis.hlines([risks[0], risks[-1]], index-.12, index+.12, color=NAVY, lw=1.05)
            axis.vlines(index, first, third, lw=6.8, color=TEAL)
            axis.plot(index, median, 'o', ms=4.1, color='white', mec=NAVY, mew=.7)
        axis.set_xticks(range(len(costs)), [f'{cost:,}' for cost in costs])
        axis.set_xlim(-.57, 4.57)
    axes[0].set_ylabel('Waits per 1,000 flights')
    figure.text(.545, .135, 'Cost per expected prolonged wait (aircraft-minutes)', ha='center', fontsize=11)
    figure.legend(handles=[Line2D([], [], color=NAVY, lw=1.05, label='Full range'),
                           Line2D([], [], color=TEAL, lw=5, solid_capstyle='butt', label='Interquartile range'),
                           Line2D([], [], color=NAVY, mfc='white', marker='o', lw=0, ms=4, label='Median')],
                  loc='lower center', bbox_to_anchor=(.545, -.024), ncol=3)
    publish(figure, source/'weights')


def draw(source, original, results, labels, policies, count_labels, paired):
    styling()
    example(source, results)
    observed(source, original, results)
    departures(source, original, count_labels)
    intervals(source, paired, policies, labels)
    workload(source, results, {**labels, **count_labels})
    sensitivity(source, results)
