from itertools import combinations
from pathlib import Path
import json
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from bandit import paired
from diffusion import initial_noise, predict, sample, scaled
from enumerate_schedules import one_trace
from eval_diffusion import load_model
from evaluate_policies import score_images, trajectory_timing
from metrics import aggregate, as_bchw, write_json
from schedules import Move, restore
from train_diffusion import choose_indices, files

RUN=Path('runs')
MODES=('q1','q2_avg','q2_split')
NAMES=('UNet','NAFNet','Restormer','SRResNet')


def read(path):
    return json.loads(path.read_text())


def protocol(mode):
    desc=read(RUN/f'library_{mode}'/'library.json')
    metrics=read(RUN/f'policy_{mode}'/'metrics.json')
    traces=[restore(s) for s in desc['schedules']]
    return desc,metrics,traces


def masked_routes(traces,disabled,costs):
    fallback=min(set(range(len(costs)))-set(disabled),key=lambda i:costs[i])
    adjusted=[]
    for route in traces:
        updated=[]
        for move in route:
            live=tuple(i for i in move.members if i not in disabled)
            members=live if live or not move.members else (fallback,)
            updated.append(Move(move.target,members))
        adjusted.append(tuple(updated))
    return adjusted


def robustness():
    data,keys_all=files('valid')
    idx=choose_indices(keys_all,3,seed=2026)
    keys=keys_all[idx]
    panel=np.array(data[idx],copy=True)
    paths={}
    for mode in MODES:
        desc,_,traces=protocol(mode)
        assert np.array_equal(np.load(RUN/f'library_{mode}/valid_keys.npy'),keys_all)
        choices=np.load(RUN/f'policy_{mode}/learned_choices.npy')[idx]
        models=[load_model(name)[0] for name in desc['members']]
        chosen={arm:i for i,arm in enumerate(np.unique(choices))}
        traces=[traces[int(arm)] for arm in chosen]
        choices=np.array([chosen[arm] for arm in choices])
        base=score_images(models,traces,panel,keys,choices,desc['noise_seeds']).mean(0)
        original=aggregate(base,keys[:,0])
        paths[mode]={'baseline':original,'failures':[]}
        for n in (1,2):
            for group in combinations(range(len(models)),n):
                path=masked_routes(traces,group,desc['model_cost_u'])
                output=score_images(models,path,panel,keys,choices,desc['noise_seeds']).mean(0)
                summary=aggregate(output,keys[:,0])
                metric=paired(output[:,:2],base[:,:2],keys[:,0])
                paths[mode]['failures'].append({'disabled':[NAMES[i] for i in group],
                                               'count':n,'scores':summary,'relative_to_full':metric})
            print(mode,'members removed',n,'complete',flush=True)
        del models
    plots=Path('results/e11_robustness')
    plots.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(7.6,4.6),layout='constrained')
    for mode,result in paths.items():
        mean,worst=[],[]
        for n in (1,2):
            values=[x['relative_to_full']['psnr_delta_db'] for x in result['failures'] if x['count']==n]
            mean.append(float(np.mean(values)))
            worst.append(float(np.min(values)))
        result.update(mean_delta_db=mean,worst_delta_db=worst)
        ax.plot([1,2],mean,'o-',label=mode+' mean')
        ax.plot([1,2],worst,'x--',label=mode+' worst')
    ax.set(xlabel='Number of disabled members',ylabel='PSNR difference vs intact network (dB)',
           xticks=[1,2],title='Validation robustness to missing model operators')
    ax.axhline(0,color='grey',linewidth=.7);ax.grid(alpha=.2);ax.legend(ncol=2)
    graph=plots/'member_loss.png'
    fig.savefig(graph,dpi=170);plt.close(fig)
    write_json(RUN/'e11_robustness/metrics.json',{
        'split':'valid','images':len(idx),'subjects':len(np.unique(keys[:,0])),
        'data_keys':keys.tolist(),'seed_list':[2026,2027,2028,2029],'plot':str(graph),
        'replacement':'Preserve the chosen route, average surviving operators; use cheapest surviving member when none of the requested members is available.',
        'sample_policy':'Subject-balanced, 3 validation slices per subject; all distinct 1-member and 2-member failures.',
        'runs':paths})


@torch.inference_mode()
def parallel_trace(models, route, cond, starting, streams):
    schedule=models[0].schedule
    grid=schedule.grid(20)
    slot=0
    noisy=starting
    main=torch.cuda.current_stream()
    for move in route:
        t,dest=grid[slot],grid[move.target]
        if len(move.members)<=1:
            if not move.members:
                raise ValueError('Benchmark trace must call a model at each step')
            vel=predict(models[move.members[0]],noisy,cond,t)
        else:
            predictions=[]
            for member in move.members:
                stream=streams[member]
                stream.wait_stream(main)
                noisy.record_stream(stream)
                cond.record_stream(stream)
                with torch.cuda.stream(stream):
                    predictions.append((stream,predict(models[member],noisy,cond,t)))
            for stream,value in predictions:
                main.wait_stream(stream)
                value.record_stream(main)
            vel=sum(value for _,value in predictions)/len(predictions)
        noisy=schedule.update(noisy,vel,t,dest)
        slot=move.target
    return (noisy*.5+.5).clamp(0,1)


def performance():
    data,keys=files('valid')
    condition=scaled(as_bchw(data[:1],'cuda').chunk(2,1)[0])
    noise=initial_noise(condition,keys[:1],2026)
    all_modes={}
    for mode in MODES:
        desc,policy,traces=protocol(mode)
        models=[load_model(name)[0] for name in desc['members']]
        i=policy['trajectory_timing']['learned_most_frequent_arm']
        route=traces[i]
        streams=[torch.cuda.Stream() for net in models]
        left=lambda:one_trace(models,route,condition,noise)
        right=lambda:parallel_trace(models,route,condition,noise,streams)
        serial=left()
        parallel=right()
        metric_difference=float(torch.max(torch.abs(serial-parallel)).item())
        torch.testing.assert_close(serial,parallel,atol=.0001,rtol=.0001)
        all_modes[mode]={'serial':trajectory_timing(left),'cuda_streams':trajectory_timing(right),
                         'max_abs_output_difference':metric_difference,'arm':i,
                         'network_parallelizable_updates':sum(len(step.members)>1 for step in route)}
        print('E12',mode,all_modes[mode],flush=True)
        del serial,parallel,models,streams
    big, _=load_model('d_big')
    timings={str(i):trajectory_timing(lambda i=i: sample(big,big.schedule,condition,noise,i))
             for i in (5,10,20)}
    dest=Path('results/e12_performance')
    dest.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(7.5,4.6),layout='constrained')
    x=np.arange(len(MODES))
    ax.bar(x-.16,[value['serial']['median_ms'] for value in all_modes.values()],.32,label='Serial')
    ax.bar(x+.16,[value['cuda_streams']['median_ms'] for value in all_modes.values()],.32,label='CUDA streams')
    ax.axhline(timings['20']['median_ms'],ls='--',color='#546375',label='Big model, 20 steps')
    ax.set(ylabel='Single-image DDIM latency P50 (ms)',xticks=x,xticklabels=MODES)
    ax.grid(axis='y',alpha=.2);ax.legend()
    plot=dest/'serial_vs_streams.png'
    fig.savefig(plot,dpi=170);plt.close(fig)
    write_json(RUN/'e12_performance/metrics.json',{
        'device':torch.cuda.get_device_name(0),'batch_size':1,'modes':all_modes,'big':timings,'plot':str(plot),
        'scope':'One V100, local CUDA streams; tensor transfer over an external network is unmeasured. Timing input fixed before measurement.'})

if __name__=='__main__':
    if not (RUN/'e12_performance/metrics.json').is_file():
        performance()
    if not (RUN/'e11_robustness/metrics.json').is_file():
        robustness()
