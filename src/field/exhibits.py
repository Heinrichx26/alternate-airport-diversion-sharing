"""Typeset the article tables and plot saved results, without running an experiment."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/field'
SOURCE=ROOT/'article/Strengthened/Source'
LABELS={'record':'Recorded','fast':'Fastest','price':'Risk price','linear10':'Linear 10','linear12':'Linear 12','linear15':'Linear 15','pairs':'Close pairs','least':'Least load','cap':'Cap of four','sample2':'Sample two','sample3':'Sample three'}
ORDER=['fast','price','linear10','linear12','linear15','pairs','least','sample2','sample3','cap']
METRICS={'time':1,'log':1000,'bins':1000,'none':1000,'pulse':1000,'high':100,'pairs':1,'flight':1,'ground':1}


def bold(text):
    return r'\textbf{'+str(text)+'}'


def table(name,header,rows,groups=()):
    wide=SOURCE.parent.name=='Comparative'
    begin=r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l' if wide else r'\begin{tabular}{@{}l'
    content=[begin+'r'*(len(header)-1)+r'@{}}\toprule']
    if groups:
        width=(len(header)-1)//len(groups)
        content.append(' & '+' & '.join(r'\multicolumn{'+str(width)+'}{c}{'+group+'}' for group in groups)+r'\\')
        content.append(''.join(r'\cmidrule(lr){'+str(2+index*width)+'-'+str(1+(index+1)*width)+'}' for index in range(len(groups))))
    content.append(' & '.join(header)+r'\\\midrule')
    breaks={'expanded':[4,8], 'judge':[4,8], 'grid':[4,8], 'windows':[5], 'joint':[3], 'flow':[6], 'order':[2,4,6]}
    for index,row in enumerate(rows):
        assert len(row)==len(header)
        if wide and index in breaks.get(name,[]):
            content.append(r'\addlinespace[2pt]')
        content.append(' & '.join(str(cell) for cell in row)+r'\\')
    content.append(r'\bottomrule\end{tabular*}' if wide else r'\bottomrule\end{tabular}')
    (SOURCE/'tables'/f'{name}.tex').write_text('\n'.join(content)+'\n',encoding='utf-8')


def number(value,places=2):
    return f'{value:+.{places}f}'.replace('-','$-$')


def interval(row,places=2):
    return number(row.point,places)+' ['+number(row.lower,places)+', '+number(row.upper,places)+']'


def changes(raw):
    groups=[]
    for scenario,group in raw.groupby('scenario'):
        group=group.set_index('rule')
        base=group.loc['record']
        for metric,factor in METRICS.items():
            group[metric]=factor*(group[metric]-base[metric])/base.n
        group['changed']=100*group.moved/base.n
        groups.append(group.reset_index())
    return pd.concat(groups,ignore_index=True).set_index(['scenario','rule'])


def visuals(target):
    plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
    def save(figure,name):
        for extension in ('pdf','svg'):
            figure.savefig(SOURCE/'figures'/(name+'.'+extension),bbox_inches='tight',pad_inches=.06)
        plt.close(figure)
    calibration=pd.read_csv(target/'calibration.csv')
    estimates=pd.read_csv(target/'gradient.csv')
    raw=pd.read_csv(target/'policies.csv')
    effects=changes(raw)
    effects.to_csv(target/'changes.csv')
    contrast=pd.read_csv(target/'contrasts.csv').set_index(['cluster','first','second','measure'])
    figure,axes=plt.subplots(1,2,figsize=(7.3,2.8),layout='constrained')
    colors=['#263746','#00766d','#af541a']
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis='y',linewidth=.5,color='#dadee2')
    positions=np.arange(5)
    for index,(field,label,point) in enumerate([('observed','Observed','o'),('log','Log count','s'),('none','Without count','^')]):
        axes[0].plot(positions,100*calibration[field],color=colors[index],marker=point,lw=1.4,ms=4,label=label)
    axes[0].set(xticks=positions,xticklabels=calibration['bin'],xlabel='Prior arrivals in one hour',ylabel='Two-hour waits (%)')
    axes[0].set_title('(a) Recorded stops',loc='left',weight='bold',fontsize=10)
    axes[0].legend(frameon=False,fontsize=8)
    for index,(effect,label) in enumerate([('event','Event'),('pair','Event and station')]):
        series=estimates[(estimates.window==60)&(estimates.effect==effect)&(estimates.extra=='base')&(estimates.outcome=='wait')&estimates.term.str.startswith('at')]
        axes[1].errorbar(positions[1:]+(index-.5)*.145,100*series.estimate,yerr=196*series.se,fmt='os'[index],color=colors[index],capsize=3,label=label,ms=4)
    axes[1].axhline(0,color='#84909b',linewidth=.6)
    axes[1].set(xticks=positions[1:],xticklabels=calibration['bin'][1:],xlabel='Prior arrivals in one hour',ylabel='Difference (percentage points)')
    axes[1].legend(frameon=False,fontsize=8)
    axes[1].set_title('(b) Difference from zero load',loc='left',weight='bold',fontsize=10)
    save(figure,'observed')
    rules=['fast','price','linear10','linear12','linear15','pairs','least','cap']
    figure,axes=plt.subplots(1,3,figsize=(7.4,3.0),sharey=True,layout='constrained')
    for position,(measure,title,xlabel) in enumerate([('time','(a) Time','Minutes per flight'),('pairs','(b) Close pairs','Pairs per flight'),('log','(c) Long waits','Per 1,000 flights')]):
        axis=axes[position]
        axis.set_axisbelow(True)
        axis.grid(axis='y',linewidth=.6,color='#e0e4e6')
        axis.axvline(0,color='#85919a',linewidth=.8)
        for index,rule in enumerate(rules):
            row=contrast.loc['start',rule,'record',measure]
            color=colors[1] if rule in ['pairs','cap'] else colors[0]
            axis.plot([row.lower,row.upper],[-index]*2,lw=1.2,color=color)
            axis.plot(row.point,-index,'o',ms=4,color=color)
        axis.set_xlabel(xlabel,fontsize=8)
        axis.set_title(title,fontsize=9,weight='bold',loc='left')
        axis.set_yticks(-np.arange(len(rules)),[LABELS[rule] for rule in rules])
        axis.tick_params(labelsize=8)
    save(figure,'effects')
    figure,axes=plt.subplots(1,2,figsize=(7.2,2.95),layout='constrained')
    for axis,metric,label,scale in [(axes[0],'pairs','Close pairs per flight',1),(axes[1],'log','Modelled waits per 1,000 flights',1)]:
        for index,rule in enumerate(['fast','price','linear10','pairs','cap']):
            first=effects.loc[('dynamic',rule),metric]*scale
            second=effects.loc[('restricted',rule),metric]*scale
            axis.plot([first,second],[-index,-index],color='#abb6bb',lw=1.4)
            axis.plot(first,-index,'o',ms=5,color=colors[0],label='Open' if index==0 else '')
            axis.plot(second,-index,'s',ms=5,color=colors[2],label='Limited' if index==0 else '')
        axis.set_yticks(-np.arange(5),[LABELS[key] for key in ['fast','price','linear10','pairs','cap']])
        axis.axvline(0,lw=.6,color='#84909b')
        axis.set_xlabel(label,fontsize=8)
        axis.legend(loc='lower left',ncol=2,bbox_to_anchor=(0,1),frameon=False,fontsize=8)
        axis.tick_params(labelsize=8)
    save(figure,'authority')
    return raw,effects,contrast


def generate(target,smoke,render=True):
    for sub in ['tables','figures']:
        (SOURCE/sub).mkdir(parents=True,exist_ok=True)
    if render:
        raw,effects,contrast=visuals(target)
    else:
        effects=changes(pd.read_csv(target/'policies.csv'))
        contrast=pd.read_csv(target/'contrasts.csv').set_index(['cluster','first','second','measure'])
    if smoke:
        print('Figure smoke passed')
        return
    counts=json.loads((target/'complete.json').read_text())['counts']
    years=['2024','2025','2026']
    table('flow',['Stage']+years,[[label]+[f'{counts[key][year]:,}' for year in years] for key,label in [('reported','Reported diversions'),('single','One alternate landing'),('third','Third airport identified'),('location','Geographic match'),('duration','Consistent durations'),('unique','Valid times and unique records'),('eligible','Within-event estimates'),('large',bold('Large waves'))]])
    scores=pd.read_csv(target/'predict.csv').set_index(['sample','model'])
    rows=[]
    for key,label in [('none','No load'),('log','Log count'),('bins','Groups'),('pulse','Log count and burst'),('active','Log count and occupancy')]:
        row=[label]
        for sample in ['all','large']:
            estimate=scores.loc[sample,key]
            row.extend([f'{estimate.expected:.1f}',f'{estimate.brier:.5f}',f'{estimate.auc:.3f}'])
        rows.append([bold(value) for value in row] if key=='log' else row)
    table('prediction',['Specification','Expected','Brier','Area','Expected','Brier','Area'],rows,['All stops','Large waves'])
    summary=effects.loc['dynamic']
    rows=[]
    for key in ORDER:
        row=summary.loc[key]
        line=[LABELS[key],number(row.time),number(row.pairs,3),number(row.high),number(row.log),f'{row.changed:.1f}']
        if key in ('pairs','linear10'):
            line[2]=bold(line[2])
        rows.append(line)
    table('policies',['Rule','Minutes','Pairs','High load','Waits','Changed (\\%)'],rows)
    rows=[]
    for first,second in [('price','linear10'),('pairs','linear10'),('pairs','fast'),('cap','price')]:
        line=[LABELS[first]+' vs '+LABELS[second]]+[interval(contrast.loc['start',first,second,measure]) for measure in ['time','log']]
        rows.append([bold(value) for value in line] if first=='pairs' and second=='linear10' else line)
    table('matched',['First minus second','Minutes per flight','Waits per 1,000'],rows)
    scenarios={'dynamic':'30-minute lead','lead15':'15-minute lead','lead45':'45-minute lead','fixed':'Fixed times','landed':'Earlier plans due','restricted':'One change per hour','all':'All events'}
    rows=[]
    for key,label in scenarios.items():
        line=[label]
        for rule in ('linear10','pairs','cap'):
            item=effects.loc[key,rule]
            line.extend([number(item.time),number(item.log)])
        rows.append([bold(value) for value in line] if key=='restricted' else line)
    table('scenarios',['Setting','Time','Waits','Time','Waits','Time','Waits'],rows,['Linear 10','Close pairs','Cap of four'])
    table('models',['Rule','Continuous','Grouped','Burst','No load'],[[bold(cell) if rule=='pairs' else cell for cell in [LABELS[rule]]+[number(summary.loc[rule,measure]) for measure in ['log','bins','pulse','none']]] for rule in ORDER])
    rows=[]
    for period,file in [('Development','development_gradient'),('Evaluation','gradient')]:
        values=pd.read_csv(target/(file+'.csv'))
        for (window,effect,extra),part in values.groupby(['window','effect','extra'],sort=False):
            selected=part.set_index('term')
            risk=selected.loc['at8']
            duration=selected.loc['load']
            line=[period,str(window),'Event' if effect=='event' else ('Station' if extra=='base' else 'Station and traffic'),f'{100*risk.estimate:.2f} ({100*risk.se:.2f})',f'{duration.estimate:.3f} ({duration.se:.3f})']
            rows.append([bold(value) for value in line] if window==60 and effect=='pair' and extra=='base' else line)
    table('windows',['Period','Window','Comparison','Wait difference','Time elasticity'],rows)
    refits=pd.read_csv(OUT/'refit_run/refits.csv')
    assert refits.seed.nunique()==200
    rows=[]
    for first,second in [('fast','record'),('price','record'),('linear10','record'),('pairs','record'),('cap','record'),('pairs','linear10'),('price','linear10')]:
        main=refits[refits.rule==first].set_index('seed')
        ref=refits[refits.rule==second].set_index('seed')
        line=[LABELS[first] if second=='record' else LABELS[first]+' vs '+LABELS[second]]
        for metric in ('time','pairs','log'):
            lower,upper=(main[metric]-ref[metric]).quantile([.025,.975])
            digits=3 if metric=='pairs' else 2
            line.append('['+number(lower,digits)+', '+number(upper,digits)+']')
        rows.append([bold(value) for value in line] if first=='pairs' and second=='linear10' else line)
    table('refits',['Contrast','Minutes','Pairs','Waits'],rows)
    additional=pd.read_csv(OUT/'alternatives/comparisons.csv').set_index(['setting','rule'])
    rows=[]
    for setting,rule in [('batch','slots'),('batch','linear10'),('batch','pairs'),('strict','linear10'),('strict','pairs'),('strict','cap')]:
        item=additional.loc[setting,rule]
        line=['Batch' if setting=='batch' else 'Tighter screen',LABELS.get(rule,'Joint slots'),number(item.time),number(item.pairs,3),number(item.high),number(item.log),f'{item.moved:.1f}']
        if setting=='batch':
            for column in ([2,4] if rule=='slots' else [3,5] if rule=='pairs' else []):
                line[column]=bold(line[column])
        rows.append(line)
    table('joint',['Setting','Rule','Minutes','Pairs','High load','Waits','Changed (\\%)'],rows)
    clock=pd.read_csv(OUT/'clock/comparison.csv').set_index('rule')
    rows=[]
    for rule in ['fast','linear10','pairs','cap']:
        item=clock.loc[rule]
        line=[LABELS[rule],f'{item.attempts:,.0f}',f'{item.missed:,.0f}',f'{item.changes:,.0f}',number(item.time),number(item.pairs,3),number(item.log)]
        if rule in ('pairs','linear10'):
            line[5]=bold(line[5])
        rows.append(line)
    table('clock',['Rule','Proposed','Too late','Revised','Minutes','Pairs','Waits'],rows)
    print('Generated exhibits',len(summary),'policies')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--changes-only',action='store_true')
    args=parser.parse_args()
    if args.changes_only:
        target=OUT/'test_run'
        changes(pd.read_csv(target/'policies.csv')).to_csv(target/'changes.csv')
    else:
        if args.smoke:
            SOURCE=OUT/'preview'
        generate(OUT/('check_run' if args.smoke else 'test_run'),args.smoke)
