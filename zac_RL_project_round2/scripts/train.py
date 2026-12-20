import os, sys, subprocess, json, socket, time
from pathlib import Path
import numpy as np, torch, yaml
from train_diffusion import files
from metrics import write_json
from models import Denoiser
from experiments.measure import latency
from eval_diffusion import collect, load_model
from datetime import datetime
def read(p):
    return json.loads(Path(p).read_text())
def log(*args):
    print(datetime.now().isoformat(timespec="seconds"), *args,flush=True)
root=Path("runs")
r1=Path(os.environ["R1"])
assert torch.cuda.device_count()==1 and "V100" in torch.cuda.get_device_name()
audit=dict(gpu=torch.cuda.get_device_name(),node=socket.gethostname(),job=os.environ['SLURM_JOB_ID'],torch=torch.__version__,python=sys.version,cache=str(r1/'.runtime/tensors'))
ids=[]
for split,N,S in [('train',9696,101),('valid',3072,32)]:
    x,i=files(split)
    log(split,x.shape,len(np.unique(i[:,0])))
    assert x.shape==(N,240,240,2) and len(np.unique(i[:,0]))==S and len(i)==N
    ids.append(set(i[:,0]))
    audit[split]=dict(shape=x.shape,subjects=S)
assert not ids[0]&ids[1]
write_json(root/'e0_audit/metrics.json',audit)
spec=read("planning/capacity.json")["models"]
scores={}
for name,info in spec.items():
    dest=root/name
    dest.mkdir(exist_ok=True)
    cfg=yaml.safe_load((r1/'configs'/(name+'.yaml')).read_text())
    assert cfg['model']==info['before']
    cfg['model']=info['after']
    assert sum(p.numel() for p in Denoiser(cfg).parameters())==info['proposal']['parameters']
    path=Path('configs',name+'.yaml')
    raw=yaml.safe_dump(cfg,sort_keys=False)
    if path.exists(): assert path.read_text()==raw
    else: path.write_text(raw)
    write_json(dest/'mac_profile.json',info['proposal'])
for name in spec:
    dest=root/name
    anneal=read(r1/'runs'/name/'resume_anneal.json')['from_step']
    for end in list(range(45000,anneal+1,12500))+[anneal+30000,anneal+47500,anneal+72500]:
        metrics=dest/'metrics.json'
        m=read(metrics) if metrics.exists() else {}
        if m.get('converged'): break
        if m.get('steps',0)>=end: continue
        args=[sys.executable,'-u','train_diffusion.py','--config',f'configs/{name}.yaml','--extend-to',str(end)]
        if end>anneal: args+=['--anneal-from',str(anneal),'--anneal-steps','10000','--anneal-floor','0.0000025']
        log("TRAIN",name,end)
        with (dest/'stdout.log').open('a') as f:
            subprocess.run(args,check=True,stdout=f,stderr=subprocess.STDOUT)
    m=read(metrics)
    if 'validation' not in m: collect(name,[20])
    if not (dest/'inference_profile.json').exists():
        net,cfg=load_model(name)
        write_json(dest/'inference_profile.json',latency(net,cfg['shape']))
        del net
    scores[name]=read(metrics)['validation']['20']['psnr_db']
    log("EVAL",name,scores[name],m['converged'])
spread=max(scores.values())-min(scores.values())
converged={n:read(root/n/'metrics.json')['converged'] for n in spec}
costs={n:v['proposal']['cost_u'] for n,v in spec.items()}
ok=all(converged.values()) and spread<=1.5 and all(abs(u/costs['unet_s']-1)<=.15 for u in costs.values())
write_json(root/'e2_resume/metrics.json',dict(members=list(spec),gate='pass' if ok else 'failed',valid_psnr=scores,spread_db=spread,converged=converged,forward_cost_u=costs))
log('E2',ok,converged)

