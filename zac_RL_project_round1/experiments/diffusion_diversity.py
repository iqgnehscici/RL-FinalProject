from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from diffusion import initial_noise, predict, scaled
from eval_diffusion import load_model
from metrics import as_bchw, write_json
from experiments.operator_dropout import panel_indices, run_trajectory
from train_diffusion import files


@torch.inference_mode()
def run():
    review = json.loads(Path('runs/e3_review/metrics.json').read_text())
    big = json.loads(Path('runs/e1_gate/metrics.json').read_text())
    if review['review'] == 'pending':
        raise RuntimeError('E4 requires completed G2 structural review.')
    models = [load_model(name)[0] for name in review['models']]
    anchor = load_model(big['model'])[0]
    schedule = anchor.schedule
    grid = schedule.grid(20)
    data, keys = files('valid')
    selection = panel_indices(keys)
    n = len(models)
    sums, cross, elements = np.zeros((20,n)), np.zeros((20,n,n)), np.zeros(20,dtype=np.int64)
    block_errors = []
    seeds = [2026, 2027, 2028, 2029]
    for start in range(0,len(selection),8):
        images = selection[start:start+8]
        lq, target = as_bchw(data[images],'cuda').chunk(2,1)
        condition, target_scaled = scaled(lq), scaled(target)
        foreground = target > .05
        for seed in seeds:
            starting = initial_noise(condition,keys[images],seed)
            view = starting
            for i,(t,dest) in enumerate(zip(grid,grid[1:])):
                a,s = schedule.factors(t,view)
                implied_noise = (view - a*target_scaled)/s
                implied_v = a*implied_noise - s*target_scaled
                prediction = torch.stack([predict(net,view,condition,t)-implied_v for net in models])
                matrix = prediction[:,foreground].double()
                sums[i] += matrix.sum(1).cpu().numpy()
                cross[i] += (matrix @ matrix.T).cpu().numpy()
                elements[i] += matrix.shape[1]
                view = schedule.update(view,predict(anchor,view,condition,t),t,dest)
            examples = []
            for member in range(n):
                estimate = run_trajectory(models,condition,starting,[member]*20)
                residual = (estimate-target).square().mean(1).cpu().numpy()
                rows = np.arange(0,residual.shape[-2],32)
                cols = np.arange(0,residual.shape[-1],32)
                pixels = np.outer(np.diff(np.r_[rows,residual.shape[-2]]),np.diff(np.r_[cols,residual.shape[-1]]))
                avg = np.add.reduceat(np.add.reduceat(residual,rows,axis=-2),cols,axis=-1)/pixels
                examples.append(avg.reshape(-1))
            block_errors.append(np.stack(examples))
    cov = cross/elements[:,None,None] - sums[:,:,None]*sums[:,None,:]/elements[:,None,None]**2
    errors = np.sqrt(np.diagonal(cov,axis1=1,axis2=2).clip(1e-12))
    rho_steps = cov/(errors[:,:,None]*errors[:,None,:])
    batches = np.concatenate(block_errors,axis=1)
    cut = np.quantile(batches,.9,axis=1)
    shared_failure = float(np.all(batches >= cut[:,None],axis=0).mean())
    pair_indices = np.triu_indices(n,1)
    rho = rho_steps.mean(0)
    path = Path('results/e4_diversity')
    path.mkdir(parents=True,exist_ok=True)
    fig,ax = plt.subplots(figsize=(7.2,5.5),layout='constrained')
    im=ax.imshow(rho,vmin=0,vmax=1,cmap='magma')
    ax.set_xticks(range(n),[f'M{i+1}' for i in range(n)])
    ax.set_yticks(range(n),[f'M{i+1}' for i in range(n)])
    for i,j in np.ndindex(rho.shape):
        ax.text(j,i,f'{rho[i,j]:.3f}',ha='center',va='center',color='white' if rho[i,j]<.65 else 'black')
    ax.set_title('Mean foreground velocity residual correlation, common DDIM states')
    fig.colorbar(im,ax=ax)
    fig.savefig(path/'rho.png',dpi=180)
    plt.close(fig)
    write_json(Path('runs/e4_diversity/metrics.json'),
               {'models':review['models'],'reference_trajectory':big['model'],'ddim_grid':grid,
                'rho_by_step':rho_steps.tolist(),'mean_pair_rho':float(rho[pair_indices].mean()),
                'max_pair_rho':float(rho[pair_indices].max()),'rho_matrix':rho.tolist(),
                'common_failure_share':shared_failure,'foreground_rule':'HQ > 0.05',
                'validation_images':len(selection),'noise_seeds':seeds,'plot':str(path/'rho.png')})
    print('E4 mean rho',float(rho[pair_indices].mean()),'shared failure fraction',shared_failure,flush=True)


if __name__ == '__main__':
    run()
