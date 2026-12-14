"""Produce the revised tables and editable statistical graphics from archived results."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
import exhibits
from exhibits import ROOT,OUT,table,bold,number
from routing import figures
import pandas as pd

FOLDER=OUT/'routing'
SOURCE=ROOT/'article/Comparative/Source'
LABELS={'power':'Sampled queue','speed':'Speed-aware','rank':'Rank mixture','sparse':'Sparse reports',
        'greedy':'Greedy matching','reusable':'Ranked units','protection':'Protection','reservations':'Nested booking',
        'linear_tuned':'Tuned predecessors','pair_tuned':'Tuned pairs','direct_tuned':'Direct risk','insertion':'Combined risk',
        'no_spill':'Omit risk to others','no_own':'Omit own risk','no_pairs':'Omit pair cost','prior_count':'Price predecessors',
        'no_risk':'Omit both risks','own_alone':'Own risk and time','record':'Recorded'}
ORDER=list(LABELS)[:12]


def limits(lower,upper,digits=2):
    return '['+number(lower,digits)+', '+number(upper,digits)+']'


def service_tables(results):
    values=pd.read_csv(results/'sequence.csv').query("unit=='start'").pivot(index='rule',columns='metric',values=['count','rate'])
    rows=[]
    for name,label in [('linear10','Linear 10'),('pairs','Close pairs'),('pair_tuned','Tuned pairs'),('direct_tuned','Direct risk'),
                       ('no_spill','Direct, same weights'),('insertion','Combined risk'),('limited_direct','Direct, 25\\% ceiling'),('limited_full','Combined, 25\\% ceiling')]:
        data=values.loc[name]
        line=[label]+[f"{data['count',key]:,.0f}" for key in ['reversals','affected']]+[f"{data['rate',key]:.3f}" for key in ['other','extra','total']]
        rows.append([bold(value) for value in line] if name=='insertion' else line)
    table('order',['Policy','Reversals','Flights affected','Initial','Added','Total'],rows)
    dates=pd.read_csv(results/'monthly.csv')
    rows=[]
    for entry,label in zip(dates.itertuples(),['April','May','June','July','August','September']):
        rows.append([label,f'{entry.training:,}',f'{entry.evaluation:,}',f'{entry.shift:.3f}',str(entry.actual),
                     f'{entry.original:.1f}',f'{entry.updated:.1f}'])
    rows.append([bold(cell) for cell in ['Pooled','',f'{dates.evaluation.sum():,}','',str(dates.actual.sum()),f'{dates.original.sum():.1f}',f'{dates.updated.sum():.1f}']])
    table('monthly',['Month','Fit','Scored','Shift','Observed','Original','Updated'],rows)
    estimates=pd.read_csv(results/'duration_groups.csv').query("group=='four' and model=='routine'").set_index('minutes')
    rates=pd.read_csv(results/'duration_rates.csv').set_index(['minutes','rule'])
    rows=[]
    for limit,data in estimates.iterrows():
        record=rates.loc[limit]
        line=[str(limit),f"{record.at['record','observed']:,}",f'{data.estimate:.2f} '+limits(data.lower,data.upper)]
        line.extend(f"{record.at[name,'rate']:.2f}" for name in ['record','no_spill','insertion'])
        rows.append([bold(cell) for cell in line] if limit==120 else line)
    table('durations',['Minutes','Cases','Difference (points)','Recorded','Direct','Combined'],rows)


def comparison(smoke):
    results=FOLDER/('mini' if smoke else 'evaluation')
    development=FOLDER/('smoke' if smoke else 'tune')
    values=pd.read_csv(results/'expanded.csv',index_col='rule')
    paired=pd.read_csv(results/'expanded_contrasts.csv').query("metric=='log'").set_index(['group','reference'])
    if smoke:
        figures.styling()
        figures.intervals(exhibits.SOURCE/'figures',paired,ORDER[:-1],LABELS)
    else:
        figures.draw(exhibits.SOURCE/'figures',OUT/'test_run',results,LABELS,ORDER[:-1],exhibits.LABELS,paired)
        service_tables(results)
    rows=[]
    for name in ORDER:
        item=values.loc[name]
        line=[LABELS[name],number(item.time),number(item.pairs,3),number(item.high),number(item.log),f'{item.moved:.1f}']
        for index,key in enumerate(['time','pairs','high','log','moved'],1):
            if item[key]==values.loc[ORDER,key].min():
                line[index]=bold(line[index])
        rows.append(line)
    table('expanded',['Policy','Minutes','Pairs','High load','Waits','Changed (\\%)'],rows)
    rows=[]
    for name in ['no_spill','no_own','no_pairs','prior_count','no_risk','own_alone']:
        item=values.loc[name]-values.loc['insertion']
        row=paired.loc['start',name]
        line=[LABELS[name],number(item.time),number(item.pairs,3),number(item.moved),number(item.log)+' '+limits(-row.upper,-row.lower)]
        if name=='no_spill':
            line[-1]=bold(line[-1])
        rows.append(line)
    table('removals',['Change','Minutes','Pairs','Revisions','Waits per 1,000'],rows)
    if smoke:
        print('Preview generated from the small comparison.')
        return
    settings=json.loads((development/'extra.json').read_text())['settings']
    grid=pd.concat([pd.read_csv(development/path) for path in ['grid.csv','extra_grid.csv']])
    rows=[]
    for name in ORDER:
        group=grid[grid.rule==name]
        winner=group.sort_values(['shortfall','log']).iloc[0]
        assert str(settings[name])==str(winner.setting).replace('(','[').replace(')',']')
        formats={'speed':'Fixed','rank':'Scale {}','power':'Sample {}','sparse':'Error {}','reusable':'{} units','greedy':'{} units','protection':'{} slots','reservations':'{} slots'}
        label=formats[name].format(settings[name]) if name in formats else ', '.join(str(value) for value in settings[name][:3])
        line=[LABELS[name],label,f'{int(group.eligible.sum())}/{len(group)}',f'{winner.shortfall:.3f}',number(winner.time),number(winner.pairs,3),number(winner.log),f'{winner.moved:.1f}']
        rows.append([bold(value) for value in line] if name=='insertion' else line)
    table('grid',['Policy','Setting','Met','Loss','Time','Pairs','Waits','Moved (\\%)'],rows)
    rows=[]
    for name in ORDER:
        line=[LABELS[name]]+[number(values.at[name,key]) for key in ['log','bins','pulse','none','tree']]
        rows.append([bold(value) for value in line] if name=='insertion' else line)
    table('judge',['Policy','Hourly','Grouped','Burst','No load','Trees'],rows)
    comparisons=pd.read_csv(results/'contrasts.csv').query("group=='start' and metric=='log'").set_index(['scenario','reference'])
    rows=[]
    for case,label in [('main','Main'),('strict','Tighter screen'),('forecast','From departure'),('limited','One change per hour'),('fixed','Fixed landing times')]:
        line=[label]
        for rule in ['no_spill','direct_tuned']:
            item=comparisons.loc[case,rule]
            entry=number(item.delta,3)+' '+limits(item.lower,item.upper,3) if item.delta else '0.000 [0.000, 0.000]'
            line.append(bold(entry) if case=='main' else entry)
        rows.append(line)
    table('timing',['Scenario','Same weights','Separate weights'],rows)
    refits=pd.read_csv(results/'refits.csv')
    rows=[]
    for name in ['record','linear_tuned','pair_tuned','direct_tuned','no_spill']:
        line=[LABELS[name]]
        for metric in ['time','pairs','log']:
            scores=refits.pivot(index='seed',columns='rule',values=metric)
            contrast=scores.insertion-(scores[name] if name!='record' else 0)
            line.append(limits(*contrast.quantile([.025,.975]),3 if metric=='pairs' else 2))
        rows.append([bold(value) for value in line] if name=='no_spill' else line)
    table('repeated',['Reference','Minutes','Pairs','Waits'],rows)
    print('Updated comparison exhibits',flush=True)


def generate(smoke):
    exhibits.SOURCE=FOLDER/'fig_check' if smoke else SOURCE
    for part in ['tables','figures']:
        (exhibits.SOURCE/part).mkdir(exist_ok=True,parents=True)
    if not smoke:
        with tempfile.TemporaryDirectory(dir=FOLDER) as directory:
            for path in (OUT/'test_run').glob('*'):
                if path.suffix in ['.csv','.json']:
                    shutil.copyfile(path,Path(directory)/path.name)
            exhibits.generate(Path(directory),False,render=False)
    comparison(smoke)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    generate(parser.parse_args().smoke)
