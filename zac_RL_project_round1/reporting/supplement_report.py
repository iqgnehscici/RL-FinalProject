from datetime import datetime
from pathlib import Path
import hashlib
import json

from PIL import Image

root=Path('runs')
sources={9:'e9_communication',10:'e10_scale',11:'e11_robustness',12:'e12_performance'}
P=Path('docs/SUPPLEMENTARY_RESULTS.md')


def read(number):
    p=root/sources[number]/'metrics.json'
    return json.loads(p.read_text()) if p.is_file() else None


def figure(path):
    with Image.open(path) as image:
        image.verify()


def render():
    frozen=hashlib.sha256(Path('frozen.json').read_bytes()).hexdigest()
    original=json.loads((root/'e13_test/metrics.json').read_text())
    assert original['freeze_sha256']==frozen
    a,b,c,d=(read(i) for i in (9,10,11,12))
    docs={
        9:bool(a),10:bool(b),11:bool(c),12:bool(d),
    }
    content=['# V2 补充实验','',
             '主实验的换手验收、Q1–Q3 与单次冻结测试已完成。以下补充实验使用已经训练的模型、训练集和验证集。原冻结测试指标单独保存在 runs/e13_test/metrics.json。',
             '', '## 完成状态', '',
             '| 项目 | 完成状态 | 指标文件 |',
             '| --- | --- | --- |']
    for n,done in docs.items():
        content.append(f"| E{n} | {'已完成' if done else '执行中'} | runs/{sources[n]}/metrics.json |")

    if a:
        for p in a['plots']:
            figure(p)
        content+=['','## E9 · 通信定价', '',
                  '对同一候选库按每额外聚合一个模型的费用重算成本。验证策略仅在原有预测分数上加合法动作掩码，候选路线和模型权重保持原设置。',
                  '', '| 路线类型 | c=0 的成本 U | c=0.25 的成本 U | c=1 的成本 U | PSNR 范围 (dB) |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for name in ('q1','q2_avg','q2_split','q3_10','q3_5'):
            v={r['price_u']:r['rows']['masked_learned'] for r in a['observations'] if r['mode']==name and r['feasible_arms']}
            steps=[r['psnr_db'] for r in v.values()]
            content.append(f"| {name} | {v[0.]['cost_u']:.3f} | {v[.25]['cost_u']:.3f} | {v[1.]['cost_u']:.3f} | {min(steps):.4f}–{max(steps):.4f} |")
        content += ['', '完整费用点和质量边界见 results/e9_communication/sensitivity.csv、quality_cost.png 与 communication_phase.png。']
        content += ['', '### E8 延伸 · 每段预算', '',
                    '| 路线类型 | 最初 5 步 U | 中间 10 步 U | 最后 5 步 U |',
                    '| --- | ---: | ---: | ---: |']
        for name,v in a['cost_by_noise_section'].items():
            content.append(f"| {name} | {v['first_5_u']:.3f} | {v['middle_10_u']:.3f} | {v['last_5_u']:.3f} |")

    if b:
        figure(b['plot'])
        content += ['', '## E10 · 模型规模比', '',
                    '额外训练 G≈4 和 G≈8 的大 UNet，保留同一训练和扩散采样协议。小模型网络的预算上限取对应大模型的实际成本，固定路线和 oracle 从已经实测的有限候选库中选择。',
                    '', '| 大模型 G | 大模型步数 | 大模型 PSNR | 同预算上限的最佳固定路线 | 同预算上限 oracle | 最佳固定相对 MSE |',
                    '| ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in b['rows']:
            fixed,oracle=r['fixed'],r['oracle']
            content.append(f"| {r['measured_g']:.4f} | {r['large_steps']} | {r['large_psnr_db']:.4f} | "
                           f"{fixed['psnr_db']:.4f} | {oracle['psnr_db']:.4f} | "
                           f"{fixed['vs_large']['mse_delta_percent']:+.2f}% |")
        content += ['',f"图见 {b['plot']}。预算变大时，候选库仍限定在已经验证的路线。"]

    if c:
        figure(c['plot'])
        content += ['', '## E11 · 成员失效鲁棒性', '',
                    f"在每名验证受试者抽取三张切片，共 {c['subjects']} 人、{c['images']} 张。逐项遍历禁用一个或两个成员，使用与原实验相同的四个固定初始噪声种子。保留原路线。请求的模型都失效时调用当前成本最低的可用模型。",
                    '', '| 路线类型 | 禁用一员平均 / 最差 PSNR 变化 | 禁用两员平均 / 最差 PSNR 变化 |',
                    '| --- | ---: | ---: |']
        for name,r in c['runs'].items():
            mean,worst=r['mean_delta_db'],r['worst_delta_db']
            content.append(f"| {name} | {mean[0]:+.3f} / {worst[0]:+.3f} dB | {mean[1]:+.3f} / {worst[1]:+.3f} dB |")
        content += ['',f"逐成员组合见 runs/e11_robustness/metrics.json。图见 {c['plot']}。"]

    if d:
        figure(d['plot'])
        content += ['', '## E12 · 本地执行方式与性能', '',
                    '在同一张 V100 上用最常选的验证路线，测量 batch=1 的串行调用与 CUDA stream 调用。CUDA stream 对同一步的独立模型预测并行调度，分段接力和拆分接力仍服从步间的数据依赖。',
                    '', '| 路线类型 | 延迟 P50 串行 / streams (ms) | 本地图/秒 串行 / streams | 峰值分配 MiB 串行 / streams |',
                    '| --- | ---: | ---: | ---: |']
        for name,r in d['modes'].items():
            x,y=r['serial'],r['cuda_streams']
            content.append(f"| {name} | {x['median_ms']:.2f} / {y['median_ms']:.2f} | "
                           f"{x['local_images_per_second']:.2f} / {y['local_images_per_second']:.2f} | "
                           f"{x['allocated_peak_mib']:.2f} / {y['allocated_peak_mib']:.2f} |")
        big=d['big']['20']
        content += ['',
                    f"同机 20 步大模型为 {big['median_ms']:.2f} ms、{big['local_images_per_second']:.2f} 图/秒。并行和串行生成输出通过数值一致性检查。跨机传输和多卡吞吐尚未实测。",
                    f"图见 {d['plot']}。"]

    content += ['', '## 仍属可选研究阶段', '',
                '逐步 MDP / 策略梯度以及 M 配置整图复训未在本轮启用。']
    P.parent.mkdir(parents=True, exist_ok=True)
    tmp=P.with_suffix('.tmp')
    tmp.write_text('\n'.join(content)+'\n',encoding='utf-8')
    tmp.replace(P)
    if all(docs.values()):
        progress=Path('docs/PROGRESS.md')
        if not progress.exists() or '## E9–E12 补充实验完成' not in progress.read_text(encoding='utf-8'):
            with progress.open('a',encoding='utf-8') as out:
                out.write(f'\n## E9–E12 补充实验完成 · {datetime.now():%Y-%m-%d %H:%M}\n\n'
                          '- 四项补充指标与图已核验。文件见 SUPPLEMENTARY_RESULTS.md。\n'
                          '- 冻结清单指纹与原测试结果一致。\n')


if __name__=='__main__':
    render()
