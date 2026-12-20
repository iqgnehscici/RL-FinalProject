import argparse, json
from datetime import datetime
from pathlib import Path
def write_json(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)
p=argparse.ArgumentParser()
p.add_argument('decision',choices=['pass','fail'])
p.add_argument('observations')
a=p.parse_args()
path=Path('runs/e3_review/metrics.json')
s=json.loads(path.read_text())
assert not Path('frozen.json').exists() and s['review']=='pending'
assert Path(s['montage']).is_file() and a.observations.strip()
s.update(review=a.decision,review_observations=a.observations,visual_reviewed_examples=6,visual_noise_seed=2026,
         reviewed_at=datetime.now().isoformat(),gate_g2='pass' if a.decision==s['numerical_gate']=='pass' else 'failed')
write_json(path,s)
print(s)
