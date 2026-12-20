from argparse import ArgumentParser
from pathlib import Path
import json
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from bandit import paired
from diffusion import initial_noise, sample, scaled
from enumerate_schedules import one_trace
from eval_diffusion import load_model
from metrics import aggregate, as_bchw, image_scores, write_json
from schedules import price, restore
from train_diffusion import files


@torch.inference_mode()
def score_assignments(models, schedules, data, keys, assignments, seeds):
    if len(data) != len(keys) or len(keys) != assignments.shape[1]:
        raise ValueError('Images, choices and keys must align')
    scores = np.empty((len(assignments), len(seeds), len(keys), 3), dtype='float32')
    for arm in np.unique(assignments):
        arms = assignments == arm
        chosen = np.flatnonzero(arms.any(0))
        trace = schedules[arm]
        for start in range(0,len(chosen),16):
            rows=chosen[start:start+16]
            lq,hq=as_bchw(data[rows],'cuda').chunk(2,1)
            cond=scaled(lq)
            for j,seed in enumerate(seeds):
                noise=initial_noise(cond,keys[rows],seed)
                prediction=one_trace(models,trace,cond,noise)
                values=image_scores(prediction,hq).cpu().numpy()
                for route,n in enumerate(arms[:,rows]):
                    scores[route,j,rows[n]]=values[n]
    return scores


def score_images(models, schedules, data, keys, choices, seeds):
    return score_assignments(models,schedules,data,keys,choices[None],seeds)[0]


@torch.inference_mode()
def trajectory_timing(fn):
    warmup, repeats=20,60
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latency=[]
    start_wall=time.perf_counter()
    for _ in range(repeats):
        first,last=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        first.record()
        fn()
        last.record()
        latency.append((first,last))
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start_wall
    values=np.asarray([a.elapsed_time(b) for a,b in latency])
    return dict(median_ms=float(np.median(values)),p95_ms=float(np.quantile(values,.95)),
                local_images_per_second=repeats/elapsed,
                allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                repetitions=repeats,warmup=warmup,device=torch.cuda.get_device_name(0),
                deployment='One GPU, batch 1, local serial member calls without measured network transport')


def timing_plot(path, traces, weights, costs):
    total = np.zeros(20)
    counts = np.bincount(weights, minlength=len(traces))/len(weights)
    for idx, trace in enumerate(traces):
        start = 0
        for move in trace:
            total[start] += counts[idx] * price(move.members,costs)
            start = move.target
    fig, ax=plt.subplots(figsize=(7.5,4.3),layout='constrained')
    times = np.arange(1,21)
    ax.bar(times,total,color='#336d83')
    ax.set(xlabel='DDIM slot (high noise to low noise)',ylabel='Mean budget spent (U)',xticks=times[::2])
    ax.grid(axis='y',alpha=.25)
    fig.savefig(path,dpi=180)
    plt.close(fig)
    return total.tolist()


def refine(mode):
    folder = Path('runs')/('policy_'+mode)
    score_path = folder/'metrics.json'
    report=json.loads(score_path.read_text())
    manifest=json.loads((Path('runs')/('library_'+mode)/'library.json').read_text())
    models=[load_model(name)[0] for name in manifest['members']]
    trace=[restore(seq) for seq in manifest['schedules']]
    data, keys=files('valid')
    big_steps=report['big_steps']
    baseline=np.load(Path('runs')/manifest['big_model']/f'valid_t{big_steps}_scores.npy',mmap_mode='r')
    report['rows']['big'].update(aggregate(baseline.mean(0),keys[:,0]))
    labels=tuple(label for label in ('learned','fixed','oracle','random','fixed_single') if label in report['rows'])
    assignments=np.stack([np.load(folder/f'{label}_choices.npy') for label in labels])
    scores=score_assignments(models,trace,data,keys,assignments,manifest['noise_seeds'])
    for label,result in zip(labels,scores):
        summary=aggregate(result.mean(0),keys[:,0])
        row=report['rows'][label]
        row.update(summary)
        row['vs_big']=paired(result.mean(0)[:,:2],baseline.mean(0)[:,:2],keys[:,0])
        np.save(folder/f'{label}_eval.npy',result)
        print(mode,label,summary,flush=True)
    out=Path('results')/('policy_'+mode)/'cost_by_slot.png'
    learned=np.load(folder/'learned_choices.npy')
    report['mean_cost_u_by_slot']=timing_plot(out,trace,learned,manifest['model_cost_u'])
    if str(out) not in report['plots']:
        report['plots'].append(str(out))
    # A typical policy path is chosen by frequency, without using validation labels.
    dominant=int(np.argmax(np.bincount(learned)))
    example=as_bchw(data[:1],'cuda').chunk(2,1)[0]
    cond=scaled(example)
    raw=initial_noise(cond,keys[:1],manifest['noise_seeds'][0])
    network=trajectory_timing(lambda:one_trace(models,trace[dominant],cond,raw))
    del models
    whole_big=json.loads(Path('planning/reference.json').read_text())['modes'][mode]['timing_big']
    report['big_source']='Round 1 archive, including timing'
    report['trajectory_timing']={'learned_most_frequent_arm':dominant,'learned_arm_frequency':float((learned==dominant).mean()),
                                 'learned':network,'big':whole_big}
    write_json(score_path,report)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--mode',required=True,choices=['q1','q2_avg','q2_split','q3_10','q3_5'])
    refine(parser.parse_args().mode)
