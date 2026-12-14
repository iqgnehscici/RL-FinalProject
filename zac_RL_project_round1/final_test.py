from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import re

import numpy as np
import torch

from bandit import paired, summaries
from data.audit import index, read_pair, upsample
from enumerate_schedules import fingerprint
from eval_diffusion import load_model
from evaluate_policies import score_assignments
from metrics import aggregate, write_json
from schedules import restore
from train_diffusion import evaluate

FROZEN = Path('frozen.json')
DEST = Path('runs/e13_test')


def require_safe_allocation():
    handoff = Path('.runtime/slurm_handoff.json')
    if not handoff.exists():
        return
    spec = json.loads(handoff.read_text())
    job = os.environ.get('SLURM_JOB_ID')
    if not job or job == str(spec['old_job']):
        raise RuntimeError('Single-use frozen test deferred to the replacement Slurm allocation.')
    output = subprocess.check_output(['scontrol','show','job','-o',job], text=True)
    match = re.search(r'\bJobState=(\w+).*?\bEndTime=(\S+)',output)
    if not match or match[1] != 'RUNNING':
        raise RuntimeError('Replacement allocation is not a verified running job.')
    end = datetime.fromisoformat(match[2])
    seconds = (end - datetime.now()).total_seconds()
    if seconds < spec['min_final_runtime_seconds']:
        raise RuntimeError('Replacement allocation needs more remaining time before a single test.')


def freeze():
    require_safe_allocation()
    if FROZEN.exists():
        raise RuntimeError('A frozen test specification already exists.')
    state=json.loads(Path('runs/g5_gate/metrics.json').read_text())
    if not state.get('all_required_validation_complete'):
        raise RuntimeError('Complete the validation comparisons before freezing.')
    if state['gate'] != 'pass' and not state.get('freeze_authorized_after_negative_gates'):
        raise RuntimeError('Freeze after a failed gate requires explicit continuation scope.')
    manifests = {}
    model_names=set()
    assets={}
    for mode in ('q1','q2_avg','q2_split','q3_10','q3_5'):
        base=Path('runs')/('policy_'+mode)
        lib=Path('runs')/('library_'+mode)/'library.json'
        metric=base/'metrics.json'
        if not metric.is_file():
            continue
        report=json.loads(metric.read_text())
        desc=json.loads(lib.read_text())
        info={'manifest':str(lib),'policy':str(base/'policy.npz'),'fixed_arm':report['fixed_arm'],
              'fixed_single_arm':report.get('fixed_single_arm'),
              'big_steps':report['big_steps'],'big_model':desc['big_model']}
        for path in (lib,base/'policy.npz',metric):
            assets[str(path)]=fingerprint(path)
        model_names.update(desc['members']+[desc['big_model']])
        manifests[mode]=info
    required={'q1','q2_avg','q2_split','q3_10','q3_5'}
    if set(manifests) != required:
        raise RuntimeError(f'Missing validation policy manifests: {required - manifests.keys()}')
    configs={}
    for name in sorted(model_names):
        root=Path('runs')/name
        configs[name]={'config':str(root/'config.yaml'),'weight':str(root/'best.pth')}
        for path in (root/'config.yaml',root/'best.pth'):
            assets[str(path)]=fingerprint(path)
    for file in ('bandit.py','diffusion.py','models/__init__.py','enumerate_schedules.py','evaluate_policies.py',
                 'final_test.py','metrics.py','schedules.py','train_diffusion.py','data/audit.py',
                 'runs/g5_gate/metrics.json','runs/e3_review/metrics.json','runs/e2_resume/metrics.json'):
        assets[file]=fingerprint(Path(file))
    value={'model_files':configs,'validated_policies':manifests,'file_sha256':assets,
           'noise_seeds':[2026,2027,2028,2029],'max_updates':20,'created_utc':datetime.now(timezone.utc).isoformat(),
           'rule':'Score 2x super-resolution on the test subjects in one read and one frozen evaluation.'}
    write_json(FROZEN,value)


def one_read_data():
    h,l=(index('test',quality) for quality in ('HQ','LQ'))
    if h.keys()!=l.keys():
        raise ValueError('Test pair identifiers changed after audit.')
    rows=sorted(h)
    audit=json.loads(Path('runs/e0_audit/metrics.json').read_text())
    shape=tuple(audit['shape'])
    if len(rows)!=audit['splits']['test']['pairs']:
        raise ValueError('Test size changed after audit.')
    data=np.empty((len(rows),*shape[:2],shape[2]*2),dtype='float32')
    with ThreadPoolExecutor(max_workers=8) as pool:
        for offset,(hq,lq) in enumerate(pool.map(read_pair,((h[key],l[key]) for key in rows))):
            if hq[0].shape!=shape:
                raise ValueError('Test grid changed after audit.')
            data[offset,:,:,:shape[2]]=upsample(lq[0],shape)
            data[offset,:,:,shape[2]:]=hq[0]
    return data,np.asarray(rows)


@torch.inference_mode()
def run():
    require_safe_allocation()
    if subprocess.check_output(['git','show','HEAD:frozen.json']) != FROZEN.read_bytes():
        raise RuntimeError('Frozen manifest must be committed in the V2 project before test access.')
    plan=json.loads(FROZEN.read_text())
    for filename,value in plan['file_sha256'].items():
        if fingerprint(Path(filename)) != value:
            raise RuntimeError(f'Frozen artifact changed: {filename}')
    models={name:load_model(name)[0] for name in plan['model_files']}
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'execution_started.json').open('x',encoding='utf-8') as marker:
        json.dump({'started_utc':datetime.now(timezone.utc).isoformat(),'freeze_sha256':fingerprint(FROZEN)},marker)
        marker.flush()
        os.fsync(marker.fileno())
    data,keys=one_read_data()
    seed_list=plan['noise_seeds']
    baselines={}
    results={}
    for mode,info in plan['validated_policies'].items():
        bucket=(info['big_model'],info['big_steps'])
        if bucket not in baselines:
            info_big,values=evaluate(models[bucket[0]],data,keys,bucket[1],seed_list,batch=16)
            baselines[bucket]=(info_big,values.mean(0)[:,:2])
        manifest=json.loads(Path(info['manifest']).read_text())
        nets=[models[name] for name in manifest['members']]
        traces=[restore(row) for row in manifest['schedules']]
        policy=np.load(info['policy'])
        features=summaries(data,keys,int(policy['features'].item()))
        features=(features-policy['center'])/policy['normalizer']
        choices={'learned':np.argmax(features @ policy['weights'].T,1),
                 'fixed':np.repeat(info['fixed_arm'],len(keys))}
        rows={'big':{**baselines[bucket][0], 'mean_cost_u':bucket[1]*manifest['big_cost_u']}}
        if info['fixed_single_arm'] is not None:
            choices['fixed_single']=np.repeat(info['fixed_single_arm'],len(keys))
        pooled=score_assignments(nets,traces,data,keys,np.stack(list(choices.values())),seed_list)
        for (label,indexes),result in zip(choices.items(),pooled):
            score=result.mean(0)
            rows[label]=aggregate(score,keys[:,0])
            rows[label]['vs_big']=paired(score[:,:2],baselines[bucket][1],keys[:,0])
            rows[label]['mean_cost_u']=float(np.asarray(manifest['cost_u'])[indexes].mean())
        results[mode]=rows
        print(mode,{key:value['psnr_db'] for key,value in rows.items()},flush=True)
    write_json(DEST/'metrics.json',{'rows':results,'test_pairs':len(keys),'test_subjects':len(np.unique(keys[:,0])),
                                  'freeze_sha256':fingerprint(FROZEN)})


if __name__=='__main__':
    p=ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze',action='store_true')
    group.add_argument('--run',action='store_true')
    args=p.parse_args()
    if args.freeze:
        freeze()
    else:
        run()
