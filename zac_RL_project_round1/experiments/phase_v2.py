from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from metrics import write_json


def read(name):
    path=Path('runs')/name/'metrics.json'
    return json.loads(path.read_text()) if path.exists() else None


def draw():
    diversity=read('e4_diversity')
    if not diversity:
        return
    rho=diversity['mean_pair_rho']
    outcome=[]
    for mode, ratio in [('q2_avg',1),('q3_10',2),('q3_5',4)]:
        value=read('policy_'+mode)
        if value:
            cmp=value['rows']['learned']['vs_big']
            outcome.append(dict(ratio=ratio,rho=rho,mse_delta_pct=cmp['mse_delta_percent'],ci=cmp['mse_ci_95'],
                                cost=value['rows']['learned']['mean_cost_u'],big_cost=value['rows']['big']['mean_cost_u']))
    fig,ax=plt.subplots(figsize=(7.4,4.6),layout='constrained')
    if not outcome:
        ax.scatter([1],[rho],s=90,marker='x',color='#345675',label='Q1 observed ρ, unequal cost')
    for point in outcome:
        sign=point['mse_delta_pct']
        ax.scatter([point['ratio']],[rho],s=110,c='#21876f' if sign<0 else '#ab4439')
        ax.annotate(f"{sign:+.2f}% MSE",(point['ratio'],rho),textcoords='offset points',xytext=(3,9),fontsize=9)
    ax.set(xlabel='Small-network steps / big-model steps',ylabel='Measured mean foreground residual correlation ρ',
           xticks=[1,2,4],ylim=(max(-1,rho-.18),min(1.06,rho+.20)))
    ax.grid(alpha=.2)
    if not outcome:
        ax.legend()
    name=Path('results/budget_ratio_phase.png')
    fig.savefig(name,dpi=180)
    plt.close(fig)
    write_json('runs/phase/metrics.json',{'plot':str(name),'rho_source':'runs/e4_diversity/metrics.json','points':outcome,
        'interpretation':'Measured points only. A crossing cannot be identified from undifferentiated or missing measurements.'})


if __name__=='__main__':
    draw()
