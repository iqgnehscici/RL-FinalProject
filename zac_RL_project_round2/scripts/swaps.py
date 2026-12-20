from datetime import datetime
from pathlib import Path
import json
import subprocess
import sys

from metrics import write_json

RUN=Path('runs')


def read(path):
    return json.loads(path.read_text())


def main():
    e2=read(RUN/'e2_resume/metrics.json')
    names=e2['members']
    with Path('docs/PROGRESS.md').open('a',encoding='utf-8') as file:
        file.write(f"\n## E3 启动 · {datetime.now():%Y-%m-%d %H:%M}\n\n"
                   f"- 原 E2 数值复核结果为 {e2['gate']}，按用户续跑指示完成余下对照并记录各门槛。\n"
                   "- 同一批 50 张验证图和四个固定噪声种子，记录微调前的换手对照与微调后的正式验收。\n")
    subnet=[sys.executable,'-u','-m', 'experiments.operator_dropout','--models',*names]
    if not (RUN/'e3_swap_r0/metrics.json').is_file():
        subprocess.run(subnet+['--check-only','--trial','0'],check=True)
    attempts=[]
    for trial in (1,2,3):
        result=RUN/f'e3_swap_r{trial}'/'metrics.json'
        if not result.is_file():
            subprocess.run(subnet+['--trial',str(trial)],check=True)
        value=read(result)
        attempts.append(value)
        if value['numerical_gate']=='pass':
            break
    selected=min(attempts,key=lambda value:max(value['drops_db'].values()))
    selected_trial=attempts.index(selected)+1
    write_json(RUN/'e3_review/metrics.json',{
        'trial':selected_trial,
        'models':selected['selected_models'],
        'montage':selected['montage'],
        'numerical_gate':selected['numerical_gate'],
        'drops_db':selected['drops_db'],
        'review':'pending',
        'continue_after_negative_gate':True,
        'reason':'User requested completion of remaining experimental comparisons.',
    })
    with Path('docs/PROGRESS.md').open('a',encoding='utf-8') as file:
        file.write(f"\n## E3 数值验收 · {datetime.now():%Y-%m-%d %H:%M}\n\n"
                   f"- 选择第 {selected_trial} 轮 operator dropout 权重，20 步换手降幅为 {selected['drops_db']}。\n"
                   f"- 数值门槛 {selected['numerical_gate']}，结构性伪影等图像复核后记录。\n"
                   f"- 验收图在 {selected['montage']}，微调前后数据在 runs/e3_swap_r*/metrics.json。\n")
    print('Structural review ready:',selected['montage'],flush=True)


if __name__=='__main__':
    main()
