"""Summarize only completed comparisons. Safe to run during training."""
from pathlib import Path
from datetime import datetime
import json
def read(p):
    return json.loads(Path(p).read_text()) if Path(p).is_file() else {}
def metrics(n): return read('runs/'+n+'/metrics.json')
ref=read('planning/reference.json')
cap=read('planning/capacity.json')
test=metrics('e13_test')
modes={'q1':'分段','q2_avg':'聚合','q2_split':'拆分'}
lines=['# Round 2 实验结果','',f"生成时间 {datetime.now():%Y-%m-%d %H:%M}（北京时间）",'',
       ('冻结测试已完成。' if test else '**实验进行中。尚无完整冻结测试结果。**'),'',
       '本轮用于检验扩大四种异构去噪网络后，20 次 DDIM 更新的策略能否超过 Round 1 大 UNet。大模型不重新训练或推理，分数与成本来自 [Round 1 存档摘要](planning/reference.json)。',
       '','## 基线和比较口径','',
       '2× MRI 超分辨率，240×240 同网格，噪声种子 2026 至 2029。先平均同一切片的四个种子分数，再在每位受试者内平均切片，最后对受试者等权平均。主要比较冻结策略的测试 PSNR，辅以 SSIM、MSE 和平均成本。1 U 为 1.971341312 GMAC，20 步预算为 124.18475 U。计算量与实测耗时分别记录。','',
       '| 大 UNet | PSNR (dB) | SSIM | MSE |','|---|---:|---:|---:|']
for label,k in [('验证','big_validation'),('测试','big_test')]:
    b=ref[k]
    lines.append(f"| {label} | {b['psnr_db']:.5f} | {b['ssim']:.6f} | {b['mse']:.8f} |")
lines+=['','## 四模型训练与验证','','每 2,500 步在 192 张固定验证切片上进行早停检查。达到 30,000 步后连续 5 次未达到至少 0.02 dB 的有效增益时判为收敛。全验证列使用最佳 EMA 权重在 3,072 张图上独立评估。','',
       '| 模型 | 参数 | U/次 | 已评估步 | 最佳面板步 | 面板最佳 dB | 收敛 | 全验证 dB | P50 ms |','|---|---:|---:|---:|---:|---:|---|---:|---:|']
for n,v in cap['models'].items():
    m=metrics(n)
    info=v['proposal']
    s=m.get('validation',{}).get('20',{})
    perf=read('runs/'+n+'/inference_profile.json')
    def num(z): return '—' if z is None else f'{z:.4f}'
    lines.append(f"| [{n}](runs/{n}/) | {info['parameters']:,} | {info['cost_u']:.4f} | {m.get('steps','—')} | {m.get('best_step','—')} | {num(m.get('best_panel_psnr_db'))} | {('是' if m['converged'] else '否') if m else '—'} | {num(s.get('psnr_db'))} | {num(perf.get('median_ms'))} |")
e2=metrics('e2_resume')
if e2: lines+=['',f"四模型验证 PSNR 极差 {e2['spread_db']:.4f} dB，训练验收为 {e2['gate']}。"]
lines+=['','## 换手验收','','在固定 50 张验证切片上，比较全 A、全 B、ABCD 轮换及前 12 步 A 后 8 步 C。换手降幅为全 A 和全 B 的均值减换手 PSNR，负值代表提升。两条换手路线的降幅均不超过 0.5 dB 才通过数值验收。']
for trial in range(4):
    x=metrics('e3_swap_r'+str(trial))
    if x:
        d=x['drops_db']
        lines+=['',f"[第 {trial} 轮]({x['montage']})（0 为微调前）轮换降幅 {d['cycle_ABCD']:+.4f} dB，分段降幅 {d['A60_C40']:+.4f} dB，数值验收 {x['numerical_gate']}。"]
review=metrics('e3_review')
if review: lines+=['',f"采用第 {review['trial']} 轮。结构复核 {review['review']}。{review.get('review_observations','')}"]
panel=read('runs/e3_review/panel_comparison.json')
if panel:
    base=panel['archived_big']
    lines+=['','### 同一批换手切片上的大模型对照','',
        '在同一批 50 张验证切片、32 名受试者和四个种子上，按受试者等权比较。大模型分数直接按切片编号从历史结果提取。[原始指标](runs/e3_review/panel_comparison.json) · [计算方法](scripts/compare_panel.py)。以下均为固定路线，只用于换手诊断，不能替代全验证或冻结测试。','',
        '| 路线 | 微调前 PSNR | 微调后 PSNR | 相对大模型 dB | 微调后 SSIM |','|---|---:|---:|---:|---:|',
        f"| 大 UNet 归档 | {base['psnr_db']:.4f} | — | — | {base['ssim']:.6f}（归档） |"]
    for key,name in [('all_A','全 A'),('all_B','全 B'),('cycle_ABCD','ABCD 轮换'),('A60_C40','前 12 步 A 后 8 步 C')]:
        lines.append(f"| {name} | {panel['before'][key]['psnr_db']:.4f} | {panel['after'][key]['psnr_db']:.4f} | {panel['delta_db'][key]:+.4f} | {panel['after'][key]['ssim']:.6f} |")
lines+=['','## Q2 调度','','分段从 238 条路线选一条，按连续区段切换模型。聚合从 224 条路线选一条，每步平均两或三个模型的预测。拆分从 224 条路线选一条，每个宏观区间连续执行两次更新。均为 20 步。LinUCB 用训练集 101 名受试者各 5 张切片的奖励学习，用验证集选择配置。冻结后只用输入低分辨率图像提取特征选路线。Oracle 用真值逐图选择，仅在验证集表示上限。']
for mode,title in modes.items():
    r=metrics('policy_'+mode)
    if not r or 'trajectory_timing' not in r: continue
    lines+=['',f"### {title}",'',f"[验证详情](runs/policy_{mode}/metrics.json) 中 Oracle 增益门槛为 {metrics('g3_'+mode)['gate_g3']}，策略相对固定路线的增益门槛为 {r['g4']}。",'',
            '| 数据 | 方案 | PSNR dB | SSIM | MSE | 平均 U | 相对大模型 dB |','|---|---|---:|---:|---:|---:|---:|']
    for split,splitname,rows in [('validation','验证',r['rows']),('test','测试',test.get('rows',{}).get(mode,{}))]:
        if not rows: continue
        base=ref['big_'+split]['psnr_db']
        for key,name in [('learned','学习策略'),('fixed','固定路线'),('fixed_single','固定单模型'),('random','随机'),('oracle','Oracle')]:
            if key not in rows: continue
            a=rows[key]
            lines.append(f"| {splitname} | {name} | {a['psnr_db']:.5f} | {a['ssim']:.6f} | {a['mse']:.8f} | {a['mean_cost_u']:.3f} | {a['psnr_db']-base:+.5f} |")
        gain=rows['learned']['psnr_db']-ref['modes'][mode][split]['psnr_db']
        lines+=['',f"{title}策略在{splitname}集相对 Round 1 同类策略变化 {gain:+.5f} dB。",''] if split=='test' else []
    val_gain=r['rows']['learned']['psnr_db']-ref['modes'][mode]['validation']['psnr_db']
    lines+=['',f"相对 Round 1 同类策略，验证集变化 {val_gain:+.5f} dB。"]
    timing=r['trajectory_timing']
    core=timing['learned']
    arch=timing['big']
    cost_saved=100*(1-r['rows']['learned']['mean_cost_u']/r['rows']['big']['mean_cost_u'])
    delay_change=100*(core['median_ms']/arch['median_ms']-1)
    lines+=['',f"验证集学习策略平均理论计算量比大模型少 {cost_saved:.2f}%。在单张 V100S、批量为 1 的串行推理测试中，最常用路线 {timing['learned_most_frequent_arm']}（占验证图像 {100*timing['learned_arm_frequency']:.2f}%）的 20 步推理中位耗时为 {core['median_ms']:.2f} ms，Round 1 大模型存档为 {arch['median_ms']:.2f} ms，耗时变化 {delay_change:+.2f}%。此项只测单条路线，不代表全策略的平均延迟。"]
if test:
    lines+=['','## 冻结测试结论','',f"共 {test['test_pairs']} 张、{test['test_subjects']} 名受试者。对照 [冻结清单](frozen.json) 和 [测试指标](runs/e13_test/metrics.json)。"]
    for mode,title in modes.items():
        a=test['rows'][mode]['learned']
        diff=a['psnr_db']-ref['big_test']['psnr_db']
        lo,hi=a['vs_fixed']['psnr_ci_95']
        lines+=['',f"{title}的 PSNR 为 {a['psnr_db']:.5f} dB，比大模型 {diff:+.5f} dB，计算成本占 {100*a['mean_cost_u']/cap['limit_u']:.2f}%。本轮相对固定路线的 PSNR 配对差 95% 区间为 [{lo:+.5f}, {hi:+.5f}] dB。"]
    lines+=['','测试集沿用 Round 1，上一轮结果已知。大模型归档测试分数只有汇总值，无法与本轮做逐受试者配对检验。相对大模型仅报告点估计，不能据此断言差异显著。']
if test:
    big=ref['big_test']
    summary=['## 冻结测试摘要','',
        '三种 LinUCB 策略的测试 PSNR、SSIM 均高于历史大模型，MSE 更低。拆分 LinUCB 为 35.16230 dB，最佳固定拆分为 35.17749 dB。三组学习策略均未超过各自的固定路线。','',
        '固定路线由验证集选定，所有测试切片执行同一条路线。学习策略仅根据低分辨率输入选择路线。下表的成本为测试集平均值，节省比例相对于大 UNet。','',
        '| 20 步方案 | PSNR (dB) | 较大模型 (dB) | SSIM | MSE | 平均 U | 计算量节省 |',
        '|---|---:|---:|---:|---:|---:|---:|',
        f"| 大 UNet（Round 1） | {big['psnr_db']:.5f} | — | {big['ssim']:.6f} | {big['mse']:.8f} | {big['mean_cost_u']:.3f} | — |"]
    for mode,title in modes.items():
        for label,tag in [('learned','LinUCB'),('fixed','固定')]:
            a=test['rows'][mode][label]
            summary.append(f"| {title}{tag} | {a['psnr_db']:.5f} | {a['psnr_db']-big['psnr_db']:+.5f} | {a['ssim']:.6f} | {a['mse']:.8f} | {a['mean_cost_u']:.3f} | {100*(1-a['mean_cost_u']/big['mean_cost_u']):.2f}% |")
    summary+=['','### 逐图选择的额外收益','',
        '按 43 名测试受试者配对，Bootstrap 重采样 5,000 次。区间未校正多重比较。三组里仅拆分的区间完全低于零。聚合策略在 4,128 张中有 4,109 张选择了与固定方案相同的路线。','',
        '| 方法 | Round 1 RL (dB) | Round 2 RL (dB) | 跨轮变化 (dB) | RL 减固定 (dB) | 95% 区间 (dB) |',
        '|---|---:|---:|---:|---:|---:|']
    for mode,title in modes.items():
        val=test['rows'][mode]['learned']
        earlier=ref['modes'][mode]['test']['psnr_db']
        ci=val['vs_fixed']['psnr_ci_95']
        summary.append(f"| {title} | {earlier:.5f} | {val['psnr_db']:.5f} | {val['psnr_db']-earlier:+.5f} | {val['vs_fixed']['psnr_delta_db']:+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] |")
    summary+=['','### 固定路线与解释','',
        'A 为 UNet，B 为 NAFNet，C 为 Restormer，D 为 SRResNet。编号从 0 开始。分段 61 号先后用 A、D、C、A、B 各 5、5、5、4、1 步。聚合 216 号每一步平均 A 和 B 的预测。拆分 48 号的 10 个区间依次执行 `AB AB DA DA DA BA BA BA CB AB`，每对字母代表先后两次更新。','',
        '若优先考虑本次测试的图像质量，固定拆分在所有已测方案中表现最好。若只比较 LinUCB，拆分同样领先。该排名是在同一测试集上观察到的，后续若据此选型，需要用独立数据检验。','',
        '理论计算量节省不代表实际加速。以下各组延迟来自验证集最常用路线的单独计时，对照为上一轮存档。四模型总参数量比大模型多约 24.7%。跨轮变化同时涉及训练权重和路线选择，不能单独归因于强化学习。','',
        '三组验证都未通过策略相对固定路线的提升门槛（G4），[总验收记录](runs/g5_gate/metrics.json) 因此为 failed。按预先确定的计划继续冻结评估，流程已完成。详见 [冻结清单](frozen.json)、[测试汇总](runs/e13_test/metrics.json) 和 [复核脚本](scripts/verify_results.py)。','']
    k=lines.index('## 基线和比较口径')
    lines[k:k]=summary
tmp=Path('RESULTS_SUMMARY.md.tmp')
tmp.write_text('\n'.join(lines)+'\n',encoding='utf8')
tmp.replace('RESULTS_SUMMARY.md')

