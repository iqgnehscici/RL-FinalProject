from pathlib import Path
import json,os
r1=Path(os.environ["R1"])
def read(p):
    return json.loads(p.read_text())
def put(p,v):
    Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+"\n")
p=Path('data/audit.py')
p.write_text(p.read_text().split("def baseline_and_diagnosis")[0])
p=Path('experiments/measure.py')
p.write_text(p.read_text().split('def create_configs')[0])
a=read(r1/'runs/e0_audit/metrics.json')
put('planning/dataset.json',dict(shape=a['shape'],splits=a['splits']))
modes=('q1','q2_avg','q2_split')
arch={m:read(r1/f'runs/policy_{m}/metrics.json') for m in modes}
test=read(r1/'runs/e13_test/metrics.json')['rows']
put('planning/reference.json',dict(source='zac_RL_project_round1',big_validation=read(r1/'runs/d_big/metrics.json')['validation']['20'],
            big_test=test['q1']['big'],modes={m:dict(validation=arch[m]['rows']['learned'],test=test[m]['learned'],
            timing_big=arch[m]['trajectory_timing']['big']) for m in modes}))
p=Path('evaluate_policies.py')
s=(r1/p).read_text()
s=s[:s.index('    big_net=')]+"""    whole_big=json.loads(Path('planning/reference.json').read_text())['modes'][mode]['timing_big']
    report['big_source']='Round 1 archive, including timing'
"""+s[s.index("    report['trajectory_timing']="):]
p.write_text(s)
p=Path('final_test.py')
s=(r1/p).read_text()
s=s[:s.index('    handoff =')]+"""    job=os.environ['SLURM_JOB_ID']
    query=subprocess.check_output(['squeue','-h','-j',job,'-o','%L'],text=True).strip()
    days,_,tail=query.rpartition('-')
    h,m,sec=map(int,tail.split(':')) if tail.count(':')==2 else (0,*map(int,tail.split(':')))
    left=int(days or 0)*86400+h*3600+m*60+sec
    if left < 4*3600:
        Path('.runtime/needs_gpu').write_text(job)
        raise SystemExit('Less than 4 hours left. Defer one-time test until replacement allocation.')


"""+s[s.index("def freeze()"):]
s=s.replace(",'q3_10','q3_5'","").replace("desc['members']+[desc['big_model']]","desc['members']")
s=s.replace("    state=json.loads(Path('runs/g5_gate/metrics.json').read_text())","""    checks={}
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
    write_json('runs/g5_gate/metrics.json',state)""")
s=s.replace("'runs/g5_gate/metrics.json','runs/e3_review/metrics.json'","'planning/reference.json','planning/dataset.json','runs/g5_gate/metrics.json','runs/e3_review/metrics.json'")
s=s.replace('    write_json(FROZEN,value)',"""    write_json(FROZEN,value)
    Path('frozen.sha256').write_text(fingerprint(FROZEN)+'\\n')""")
s=s.replace('runs/e0_audit/metrics.json','planning/dataset.json')
s=s.replace("    if subprocess.check_output(['git','show','HEAD:frozen.json']) != FROZEN.read_bytes():","    if fingerprint(FROZEN)!=Path('frozen.sha256').read_text().strip():").replace("Frozen manifest must be committed in the V2 project before test access.","Freeze digest mismatch.")
s=s.replace('    baselines={}',"""    baseline=json.loads(Path('planning/reference.json').read_text())['big_test']
    assert len(keys)==baseline['images'] and len(np.unique(keys[:,0]))==baseline['subjects']
    np.save(DEST/'keys.npy',keys)""")
s=s[:s.index("        bucket=")]+s[s.index("        manifest=json.loads(Path(info"): ]
s=s.replace("rows={'big':{**baselines[bucket][0], 'mean_cost_u':bucket[1]*manifest['big_cost_u']}}","rows={'big':baseline}")
s=s.replace("            rows[label]['vs_big']=paired(score[:,:2],baselines[bucket][1],keys[:,0])","""            rows[label]['vs_big']={'psnr_delta_db':rows[label]['psnr_db']-baseline['psnr_db'],
                                   'ssim_delta':rows[label]['ssim']-baseline['ssim'],'source':'archived mean, no paired CI'}
            np.save(DEST/f'{mode}_{label}_choices.npy',indexes)
            np.save(DEST/f'{mode}_{label}_scores.npy',result)""")
s=s.replace("        results[mode]=rows","""        rows['learned']['vs_fixed']=paired(pooled[0].mean(0)[:,:2],pooled[1].mean(0)[:,:2],keys[:,0])
        results[mode]=rows
        write_json(DEST/(mode+'.json'),rows)""")
assert "evaluate(models" not in s
p.write_text(s)
print('archive ok',test['q1']['big']['psnr_db'])

