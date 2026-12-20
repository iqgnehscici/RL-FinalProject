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
    job=os.environ['SLURM_JOB_ID']
    query=subprocess.check_output(['squeue','-h','-j',job,'-o','%L'],text=True).strip()
    days,_,tail=query.rpartition('-')
    h,m,sec=map(int,tail.split(':')) if tail.count(':')==2 else (0,*map(int,tail.split(':')))
    left=int(days or 0)*86400+h*3600+m*60+sec
    if left < 4*3600:
        Path('.runtime/needs_gpu').write_text(job)
        raise SystemExit('Less than 4 hours left. Defer one-time test until replacement allocation.')


def freeze():
    require_safe_allocation()
    if FROZEN.exists():
        raise RuntimeError('A frozen test specification already exists.')
    checks={}
    for mode,total in [('q1',238),('q2_avg',224),('q2_split',224)]:
        report=json.loads(Path('runs/policy_'+mode+'/metrics.json').read_text())
        desc=json.loads(Path('runs/library_'+mode+'/library.json').read_text())
        assert 'trajectory_timing' in report and report['big_steps']==20 and 'ssim' in report['rows']['learned']
        assert len(desc['schedules'])==total and max(desc['cost_u'])<=desc['budget_u']+1e-8
        for name,digest in desc['weight_sha256'].items():
            assert digest==fingerprint(Path('runs',name,'best.pth'))
        checks[mode]={'g3':json.loads(Path('runs/g3_'+mode+'/metrics.json').read_text())['gate_g3'],'g4':report['g4']}
    checks['training']=json.loads(Path('runs/e2_resume/metrics.json').read_text())['gate']
    rev=json.loads(Path('runs/e3_review/metrics.json').read_text())
    assert rev['review'] in ('pass','fail')
    checks['handoff']=rev['gate_g2']
    state=dict(all_required_validation_complete=True,checks=checks,freeze_authorized_after_negative_gates=True,
               gate='pass' if checks['training']==checks['handoff']=='pass' and all(checks[m]['g3']==checks[m]['g4']=='pass' for m in ('q1','q2_avg','q2_split')) else 'failed')
    write_json('runs/g5_gate/metrics.json',state)
    if not state.get('all_required_validation_complete'):
        raise RuntimeError('Complete the validation comparisons before freezing.')
    if state['gate'] != 'pass' and not state.get('freeze_authorized_after_negative_gates'):
        raise RuntimeError('Freeze after a failed gate requires explicit continuation scope.')
    manifests = {}
    model_names=set()
    assets={}
    for mode in ('q1','q2_avg','q2_split'):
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
        model_names.update(desc['members'])
        manifests[mode]=info
    required={'q1','q2_avg','q2_split'}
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
                 'planning/reference.json','planning/dataset.json','runs/g5_gate/metrics.json','runs/e3_review/metrics.json','runs/e2_resume/metrics.json'):
        assets[file]=fingerprint(Path(file))
    value={'model_files':configs,'validated_policies':manifests,'file_sha256':assets,
           'noise_seeds':[2026,2027,2028,2029],'max_updates':20,'created_utc':datetime.now(timezone.utc).isoformat(),
           'rule':'Score 2x super-resolution on the test subjects in one read and one frozen evaluation.'}
    write_json(FROZEN,value)
    Path('frozen.sha256').write_text(fingerprint(FROZEN)+'\n')


def one_read_data():
    h,l=(index('test',quality) for quality in ('HQ','LQ'))
    if h.keys()!=l.keys():
        raise ValueError('Test pair identifiers changed after audit.')
    rows=sorted(h)
    audit=json.loads(Path('planning/dataset.json').read_text())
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
    if fingerprint(FROZEN)!=Path('frozen.sha256').read_text().strip():
        raise RuntimeError('Freeze digest mismatch.')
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
    baseline=json.loads(Path('planning/reference.json').read_text())['big_test']
    assert len(keys)==baseline['images'] and len(np.unique(keys[:,0]))==baseline['subjects']
    np.save(DEST/'keys.npy',keys)
    results={}
    for mode,info in plan['validated_policies'].items():
        manifest=json.loads(Path(info['manifest']).read_text())
        nets=[models[name] for name in manifest['members']]
        traces=[restore(row) for row in manifest['schedules']]
        policy=np.load(info['policy'])
        features=summaries(data,keys,int(policy['features'].item()))
        features=(features-policy['center'])/policy['normalizer']
        choices={'learned':np.argmax(features @ policy['weights'].T,1),
                 'fixed':np.repeat(info['fixed_arm'],len(keys))}
        rows={'big':baseline}
        if info['fixed_single_arm'] is not None:
            choices['fixed_single']=np.repeat(info['fixed_single_arm'],len(keys))
        pooled=score_assignments(nets,traces,data,keys,np.stack(list(choices.values())),seed_list)
        for (label,indexes),result in zip(choices.items(),pooled):
            score=result.mean(0)
            rows[label]=aggregate(score,keys[:,0])
            rows[label]['vs_big']={'psnr_delta_db':rows[label]['psnr_db']-baseline['psnr_db'],
                                   'ssim_delta':rows[label]['ssim']-baseline['ssim'],'source':'archived mean, no paired CI'}
            np.save(DEST/f'{mode}_{label}_choices.npy',indexes)
            np.save(DEST/f'{mode}_{label}_scores.npy',result)
            rows[label]['mean_cost_u']=float(np.asarray(manifest['cost_u'])[indexes].mean())
        rows['learned']['vs_fixed']=paired(pooled[0].mean(0)[:,:2],pooled[1].mean(0)[:,:2],keys[:,0])
        results[mode]=rows
        write_json(DEST/(mode+'.json'),rows)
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
