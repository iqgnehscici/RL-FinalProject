from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from bandit import arrays, group_scores, paired
from experiments.measure import calculate
from metrics import write_json
from models import Denoiser

RUN=Path('runs')
BASE='d_big'
VARIANTS={4:'d_big_scale_g4',6:BASE,8:'d_big_scale_g8'}


def read(path):
    return json.loads(path.read_text())


def setup():
    cfg=yaml.safe_load(Path('configs/d_big.yaml').read_text())
    shape=cfg['shape']
    unit=read(RUN/'unet_s/mac_profile.json')['macs']
    result={}
    for target in (4,8):
        name=VARIANTS[target]
        widths=range(32,47,2) if target==4 else range(50,65,2)
        configs=[]
        for width in widths:
            for cap in (2*width-8,2*width,2*width+8):
                model=dict(cfg['model'],width=width,max_width=cap)
                raw=dict(cfg,exp_id=name,model=model)
                with torch.device('meta'):
                    net=Denoiser(raw)
                m=calculate(net,shape,'meta')['kernel_macs']
                configs.append((abs(m/unit-target),raw))
        _, selected=min(configs,key=lambda item:item[0])
        cfg_path=Path('configs')/f'{name}.yaml'
        encoded=yaml.safe_dump(selected,sort_keys=False)
        if cfg_path.is_file() and cfg_path.read_text()!=encoded:
            raise ValueError(f'Existing scale configuration differs: {cfg_path}')
        cfg_path.write_text(encoded)
        row=calculate(Denoiser(selected),shape,'cpu',include_thop=True)
        row.update(cost_u=row['macs']/unit,target_g=target,
                   method='THOP with explicit attention cross-check, one 240x240 forward')
        write_json(RUN/name/'mac_profile.json',row)
        result[name]=row
        print('E10 candidate',name,selected['model'],row,flush=True)
    write_json(RUN/'e10_scale/configuration.json',result)


def budget_scan():
    pool=[]
    sizes=[]
    lookups=[]
    subject=None
    expected=None
    for mode in ('q1','q2_avg','q2_split','q3_10','q3_5'):
        path=RUN/f'library_{mode}'
        raw,keys=arrays(mode,'valid')
        if expected is not None and not np.array_equal(expected,keys):
            raise RuntimeError('Scale comparisons need aligned held-out validation records.')
        expected=keys
        subject=keys[:,0]
        d=read(path/'library.json')
        pool.append(raw.mean(0))
        sizes.extend(d['cost_u'])
        lookups.extend((mode,i) for i in range(len(d['schedules'])))
    joined=np.concatenate(pool,axis=1)
    sizes=np.asarray(sizes)
    prior=group_scores(joined,subject).mean(0)
    answer=[]
    for scale,name in VARIANTS.items():
        root=RUN/name
        meta=read(root/'metrics.json')
        mac=read(root/'mac_profile.json')
        g=mac['cost_u']
        for steps in (5,10,20):
            cap=steps*g
            base=np.load(root/f'valid_t{steps}_scores.npy').mean(0)[:,:2]
            available=np.flatnonzero(sizes<=cap+1e-9)
            if not len(available):
                raise ValueError((name,steps,cap))
            selected=int(available[np.argmax(prior[available,0])])
            upper=available[np.argmax(joined[:,available,0],1)]
            fixed=joined[:,selected]
            oracle=joined[np.arange(len(joined)),upper]
            f=group_scores(fixed,subject).mean(0)
            o=group_scores(oracle,subject).mean(0)
            b=group_scores(base,subject).mean(0)
            answer.append({'model':name,'target_g':scale,'measured_g':g,'converged':meta['converged'],
                           'large_steps':steps,'budget_u':cap,'large_psnr_db':float(b[0]),'large_mse':float(b[1]),
                           'feasible_traces':int(len(available)),
                           'fixed':{'candidate':lookups[selected],'psnr_db':float(f[0]),'mse':float(f[1]),
                                    'cost_u':float(sizes[selected]),'vs_large':paired(fixed,base,subject)},
                           'oracle':{'psnr_db':float(o[0]),'mse':float(o[1]),
                                     'cost_u':float(sizes[upper].mean()),'vs_large':paired(oracle,base,subject)}})
    folder=Path('results/e10_scale')
    folder.mkdir(parents=True,exist_ok=True)
    fig,axs=plt.subplots(1,3,figsize=(10.7,4.1),sharey=True,layout='constrained')
    for t,ax in zip((5,10,20),axs):
        items=[row for row in answer if row['large_steps']==t]
        x=[row['measured_g'] for row in items]
        for key,label,style in [('big','Big model','s-'),('fixed','Best fixed feasible','o-'),('oracle','Library oracle','x--')]:
            y=[r['large_psnr_db'] if key=='big' else r[key]['psnr_db'] for r in items]
            ax.plot(x,y,style,label=label)
        ax.set(xlabel='Measured scale ratio G',title=f'Big model {t} steps')
        ax.grid(alpha=.2)
    axs[0].set_ylabel('Validation PSNR (dB)')
    axs[-1].legend(fontsize=8)
    plot=folder/'scale_crossing.png'
    fig.savefig(plot,dpi=170);plt.close(fig)
    write_json(RUN/'e10_scale/metrics.json',{
        'split':'valid','rows':answer,'plot':str(plot),
        'scope':'New scratch-trained G≈4 and G≈8 large models versus G≈6 baseline. All candidate network routes have 20 actual updates and are pooled from the already evaluated finite libraries. Best fixed and oracle are validation-only.'})
    print('E10 scale study saved',flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('configure','analyze'))
    stage=parser.parse_args().stage
    if stage=='configure':
        setup()
    else:
        budget_scan()
