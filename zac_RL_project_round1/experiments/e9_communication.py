from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from bandit import arrays, group_scores, observed_features, paired
from metrics import write_json

MODES=('q1','q2_avg','q2_split','q3_10','q3_5')
PRICES=(0.,.1,.25,.5,1.)
RUN=Path('runs')
RESULT=Path('results/e9_communication')


def evaluate(mode):
    root=RUN/f'library_{mode}'
    desc=json.loads((root/'library.json').read_text())
    data,keys=arrays(mode,'valid')
    scores=data.mean(0)
    folder=RUN/f'policy_{mode}'
    policy=np.load(folder/'policy.npz')
    features=observed_features('valid',keys,int(policy['features'].item()))
    logits=((features-policy['center'])/policy['normalizer'])@policy['weights'].T
    positions=np.arange(len(keys))
    subject=keys[:,0]
    scale={'q3_5':5,'q3_10':10}.get(mode,20)
    baseline=np.load(RUN/desc['big_model']/f'valid_t{scale}_scores.npy').mean(0)[:,:2]
    averages=group_scores(scores,subject).mean(0)
    forward=np.array([sum(sum(desc['model_cost_u'][k] for k in step['members']) for step in trace)
                      for trace in desc['schedules']])
    comm=np.array([sum(max(0,len(step['members'])-1) for step in trace) for trace in desc['schedules']])
    if not np.allclose(forward+.25*comm,desc['cost_u']):
        raise ValueError('Existing communication baseline mismatch')
    cap=desc['budget_u']
    output=[]
    for price in PRICES:
        total=forward+price*comm
        legal=np.flatnonzero(total<=cap+1e-9)
        if not len(legal):
            output.append(dict(mode=mode,price_u=price,budget_u=cap,feasible_arms=0))
            continue
        fixed=int(legal[np.argmax(averages[legal,0])])
        predicted=legal[np.argmax(logits[:,legal],1)]
        oracle=legal[np.argmax(scores[:,legal,0],1)]
        row=dict(mode=mode,price_u=price,budget_u=cap,feasible_arms=int(len(legal)),rows={})
        for kind,idx in [('fixed',np.repeat(fixed,len(keys))),('masked_learned',predicted),('oracle',oracle)]:
            values=scores[positions,idx]
            avg=group_scores(values,subject).mean(0)
            row['rows'][kind]={'cost_u':float(total[idx].mean()),'psnr_db':float(avg[0]),'mse':float(avg[1]),
                               'vs_big':paired(values,baseline,subject),'mean_messages':float(comm[idx].mean())}
        output.append(row)
    return output


def plots(values):
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    for mode in MODES:
        rows=[row for row in values if row['mode']==mode and row['feasible_arms']]
        ax.plot([x['rows']['masked_learned']['cost_u'] for x in rows],
                [x['rows']['masked_learned']['psnr_db'] for x in rows],marker='o',label=mode)
    ax.set(xlabel='Repriced mean cost (U)',ylabel='Validation PSNR (dB)',title='Communication-price sensitivity')
    ax.grid(alpha=.2); ax.legend()
    fig.savefig(RESULT/'quality_cost.png',dpi=170)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    for y,mode in enumerate(MODES):
        for row in (p for p in values if p['mode']==mode and p['feasible_arms']):
            change=row['rows']['masked_learned']['vs_big']['mse_delta_percent']
            ax.scatter([row['price_u']],[y],color='#197665' if change<=1 else '#ab473b',s=155)
            ax.annotate(f'{change:+.1f}%',(row['price_u'],y),xytext=(0,11),textcoords='offset points',ha='center',fontsize=7)
    ax.set(xlabel='Communication price per aggregated extra prediction (U)',
           yticks=range(len(MODES)),yticklabels=MODES,xlim=(-.07,1.07),ylim=(-.4,len(MODES)-.25),
           title='Validation relative MSE, +1% budget-quality criterion')
    ax.grid(alpha=.17)
    fig.savefig(RESULT/'communication_phase.png',dpi=170)
    plt.close(fig)


def main():
    RESULT.mkdir(parents=True,exist_ok=True)
    rows=[row for mode in MODES for row in evaluate(mode)]
    for row in rows:
        if row['feasible_arms']:
            n=row['rows']['masked_learned']
            print(row['mode'],row['price_u'],row['feasible_arms'],n['psnr_db'],n['cost_u'],flush=True)
    with (RESULT/'sensitivity.csv').open('w',newline='') as handle:
        fields=['mode','price_u','feasible_arms','policy','mse_delta_pct','psnr_db','cost_u']
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader()
        for row in rows:
            for name,n in row.get('rows',{}).items():
                writer.writerow({**{k:row[k] for k in ('mode','price_u','feasible_arms')},'policy':name,
                                 'mse_delta_pct':n['vs_big']['mse_delta_percent'],'psnr_db':n['psnr_db'],'cost_u':n['cost_u']})
    plots(rows)
    placement={}
    for mode in MODES:
        p=json.loads((RUN/f'policy_{mode}'/'metrics.json').read_text())
        schedule=p['mean_cost_u_by_slot']
        placement[mode]={'first_5_u':sum(schedule[:5]),'middle_10_u':sum(schedule[5:15]),'last_5_u':sum(schedule[-5:])}
    write_json(RUN/'e9_communication/metrics.json',{
        'split':'valid','prices_u':list(PRICES),'observations':rows,'cost_by_noise_section':placement,
        'policy':'Frozen validation-trained policy repriced with feasible-arm masking; no change of weights or test selection.',
        'plots':[str(RESULT/'quality_cost.png'),str(RESULT/'communication_phase.png')] })


if __name__=='__main__':
    main()
