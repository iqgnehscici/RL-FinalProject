"""Non-routing controls on all 32 original IXI validation subjects."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from mri_sr.diffusion import sample
from mri_sr.evaluate_models import participant_data
from mri_sr.inference import patch_batch, reconstruct
from mri_sr.model_cost import measure
from mri_sr.routes import route_noise
from mri_sr.train import restore_model
if __package__:
    from .brightness_eval import scores
else:
    from brightness_eval import scores


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    device = torch.device('cuda')
    models = [restore_model(path, 'cpu') for path in
              (root.parent/'raw-target/regression/best.pt',root/'checkpoints/large-low/best.pt')]
    mac = [measure(m,64) for m,_,_ in models]
    params = [sum(p.numel() for p in m.parameters()) for m,_,_ in models]
    for model,_,_ in models:
        model.to(device,memory_format=torch.channels_last)
    (direct,_,_), (large,schedule,_) = models
    subjects, results, counts = set(), [], []
    for split in ('rl_train','rl_validation'):
        for row,vol in participant_data(root/'data',split):
            assert row['k']==1 and row['subject'] not in subjects and vol.shape==(2,96,240,240)
            subjects.add(row['subject'])
            batches = []
            for start in range(0,96,8):
                ids = np.arange(start,start+8)
                hq,lq = np.array(vol[:,ids])
                y = torch.as_tensor(hq,device=device)[:,None]
                x,keys,blocks,active = patch_batch(lq,row['subject'],ids,device)
                counts.append(len(keys))
                batch = [scores(torch.as_tensor(lq,device=device)[:,None], y)]
                for seed in [None,2026,2027,2028,2029]:
                    preds = []
                    for i in range(0,len(keys),96):
                        z = x[i:i+96]
                        with torch.autocast('cuda',dtype=torch.float16):
                            if seed is None:
                                p = direct(z,z,torch.zeros(len(z),dtype=torch.long,device=device))
                            else:
                                noises = route_noise(keys[i:i+96],z.shape[1:],device,seed)
                                p = sample(large,z,schedule,noises,(4,))
                        preds.append(p)
                    image = reconstruct(blocks.copy(),active,torch.cat(preds)) if preds else lq
                    batch.append(scores(torch.as_tensor(image,device=device)[:,None].clamp(0,1),y))
                batches.append(torch.stack(batch).cpu().numpy())
            results.append(np.concatenate(batches,axis=1).mean(1,dtype=np.float64))
            if len(results)%4==0:
                print(len(results),'validation subjects',flush=True)
    assert len(subjects)==32 and np.isfinite(results).all()
    assert abs(np.mean(results[-12:],axis=0)[2,0]-37.34134)<.01
    means = np.mean(results,axis=0)
    with (root/'valid32.csv').open('w',newline='') as stream:
        log = csv.writer(stream)
        log.writerow(['method','parameters','gmac_per_slice','psnr_db','mse','ssim'])
        for i,(name,metrics) in enumerate(zip(['lq','regression','large'],[means[0],means[1],means[2:].mean(0)])):
            log.writerow([name,([0]+params)[i],([0]+mac)[i]*sum(counts)/3072e9,*metrics])


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
