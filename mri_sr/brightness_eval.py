"""Paired brightness ablation on the 12 held-out routing validation subjects."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from mri_sr.test_final import create_predictors, participant_data
from mri_sr.freeze import load

# Match task-f-ensemble metrics.py (285a394), including valid Gaussian windows.
def scores(x, y):
    import torch.nn.functional as F
    d = (x-y).square().mean((1,2,3))
    u = torch.arange(-5, 6, device=x.device)
    w = torch.exp(-u.float().square()/4.5)
    w /= w.sum()
    z = torch.cat([x,y,x*x,y*y,x*y],1)
    z = F.conv2d(z,w.view(1,1,1,11).expand(5,1,1,11),groups=5)
    a,b,aa,bb,ab = F.conv2d(z,w.view(1,1,11,1).expand(5,1,11,1),groups=5).chunk(5,1)
    sim = ((2*a*b+.0001)*(2*(ab-a*b)+.0009) /
           ((a*a+b*b+.0001)*((aa-a*a).clamp_min(0)+(bb-b*b).clamp_min(0)+.0009)))
    return torch.stack([-10*d.clamp_min(1e-12).log10(),d,sim.mean((1,2,3))],1)

@torch.no_grad()
def run():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--refit',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.root
    protocol = load(Path('results/frozen_protocol.json'),root)
    names = ['lq','regression','A','fixed','dqn','fixed_fusion','adaptive_fusion','large']
    protocol['methods'] = {k:protocol['methods'][k] for k in names}
    if args.refit:
        protocol['models']['regression'] = str(args.refit.resolve())
        names = ['regression']
        protocol['methods'] = {'regression':protocol['methods']['regression']}
    predictors = create_predictors(protocol,root,torch.device('cuda'))
    rows = []
    for row,volume in participant_data(root/'data','rl_validation'):
        pieces = []
        for i in range(0,volume.shape[1],8):
            ids = np.arange(i,i+8)
            hq,lq = np.array(volume[:,ids])
            y = torch.as_tensor(hq,device='cuda')[:,None]
            block = []
            for name,fn in predictors.items():
                out = fn(lq,row['subject'],ids)[0]
                x = torch.as_tensor(out,device='cuda',dtype=torch.float32)[:,None]
                block.append(torch.stack([scores(x.clamp(0,1),y),scores(x,y),scores(x*row['k'],y)]))
            pieces.append(torch.stack(block).cpu().numpy())
        rows.append(np.concatenate(pieces,axis=2).mean(axis=2,dtype=np.float64))
        print(len(rows), 'subjects', np.mean(rows,axis=0)[:,0,0],flush=True)
    assert len(rows)==12 and np.isfinite(rows).all()
    np.save(args.out.with_suffix('.npy'),rows)
    with args.out.open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method','scale','psnr_db','mse','ssim'])
        for name,methods in zip(names,np.mean(rows,axis=0)):
            for mode,v in zip(['raw_clipped','raw','hq_scaled'],methods):
                writer.writerow([name,mode,*v])
if __name__ == '__main__':
    run()
