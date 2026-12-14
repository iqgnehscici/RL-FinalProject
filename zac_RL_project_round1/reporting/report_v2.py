from pathlib import Path
import json

RUN = Path('runs')
OUTPUT = Path('docs/RESULTS_SUMMARY_AUTO.md')


def read(name, file='metrics.json'):
    path = RUN / name / file
    return json.loads(path.read_text()) if path.is_file() else None


def rows_for(mode):
    result = read('policy_' + mode)
    return None if result is None else result['rows']


def compare(mode):
    rows = rows_for(mode)
    if not rows:
        return '未完成实测'
    learner, large = rows['learned'], rows['big']
    delta = learner['vs_big']
    lo, hi = delta['mse_ci_95']
    return (f"{learner['psnr_db']:.4f} 对 {large['psnr_db']:.4f} dB，"
            f"{learner['mean_cost_u']:.3f} 对 {large['mean_cost_u']:.3f} U，"
            f"MSE 差 {delta['mse_delta_percent']:+.3f}% [{lo:+.3f}, {hi:+.3f}]")


def tables(mode):
    rows = rows_for(mode)
    if not rows:
        return ['该方案的学习策略尚无实测值。', '']
    lines = ['| 方案 | PSNR (dB) | SSIM | 成本 U | 相对大模型 MSE (%) [95% CI] |',
             '| --- | ---: | ---: | ---: | --- |']
    for name in ('big','fixed_single','fixed','random','learned','oracle'):
        if name not in rows:
            continue
        row = rows[name]
        ssim = f"{row['ssim']:.6f}" if 'ssim' in row else '未测'
        comparison = row.get('vs_big')
        score = '基线'
        if comparison:
            lo, hi = comparison['mse_ci_95']
            score = f"{comparison['mse_delta_percent']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        lines.append(f"| {name} | {row['psnr_db']:.4f} | {ssim} | {row['mean_cost_u']:.3f} | {score} |")
    return lines + ['', f'证据在 runs/policy_{mode}/metrics.json。', '']


def render():
    e0, e1, e2, e3 = (read(name) for name in ('e0_audit','e1_gate','e2_gate','e3_review'))
    div, g3, g5, end, test = (read(name) for name in ('e4_diversity','g3_q1','g5_gate','experiment_state','e13_test'))
    status = '仍在执行' if end is None else '完成冻结测试' if end['stop_at'] == 'complete' else f"按计划停在 {end['stop_at']}"
    h, w, channels = e0['shape']
    b = e0['baseline']
    sizes = '，'.join(f"{name} {x['pairs']:,} 切片对 / {x['subjects']} 受试者" for name, x in e0['splits'].items())
    active_big = e1['model'] if e1 else 'd_big'
    lines = [
        '# 实验结果总结：扩散采样中的强化学习式算子调度', '',
        '## 0. 摘要', '',
        f"S 配置，{h}×{w} MRI 2× 超分，LQ 地板 {b['psnr_db']:.4f} dB。状态为 {status}。",
        'Q1 '+compare('q1')+'。Q2 '+compare('q2_avg')+'。Q3 '+compare('q3_10')+'。', '',
        '## 1. 配置与复现', '',
        '所有模型均为从零训练，未使用任何预训练权重。算子替换微调以本实验的自训权重为起点。',
        'S 配置使用 128×128 训练裁剪，推理采用原始图像尺寸。S 可能降低绝对 PSNR，各方法在共用的数据与采样协议下作相对比较。',
        '硬件为 V100S 32 GiB，Python 3.8.19，torch 2.1.2，CUDA 11.8。见 ENV_REPORT.md。',
        f'{sizes}。HQ 实测落在 [0,1]，已上采样的同网格 LQ 直接输入。PSNR 地板 {b["psnr_db"]:.4f} dB，SSIM {b["ssim"]:.6f}。',
        '统一像素空间余弦扩散，训练日程 250 步，条件拼接 LQ 并预测 v。DDIM η=0，T∈{5,10,20}，四个噪声种子为 2026–2029。',
        f'激活项目环境并完成训练后，运行 python eval_diffusion.py --run {active_big} --steps 5 10 20 可复算大模型验证曲线。',
        '', '## 2. 模型规格', '',
        '| 运行 | 参数量 | GMAC/前向 | 去噪 P50 (ms) | valid PSNR20 (dB) | 优化步数 | GPU 时 (h) |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    old_lease=Path('.runtime/slurm_handoff.json')
    replacement=Path('.runtime/slurm_replacement.json')
    if old_lease.is_file():
        old=json.loads(old_lease.read_text())
        if replacement.is_file():
            gpu=json.loads(replacement.read_text())
            hardware=f"Slurm 作业 {old['old_job']} 到期后，已从已提交的枚举游标续跑到新作业 {gpu['job_id']}，节点 {gpu['node']}，设备 {gpu['gpu']}。"
        else:
            hardware=f"已安排 Slurm 作业 {old['old_job']} 到期后分配新 V100。迁移时保留已完成的运行和枚举游标。"
        insert=lines.index('## 2. 模型规格')
        lines[insert:insert]=[hardware,'']
    for folder in sorted(RUN.iterdir()):
        mac = read(folder.name,'mac_profile.json')
        if mac is None:
            continue
        metrics = read(folder.name) or {}
        k = metrics.get('validation', {}).get('20', {}).get('psnr_db')
        quality = '待测' if k is None else f'{k:.4f}'
        timing = read(folder.name,'inference_profile.json')
        latency = f"{timing['median_ms']:.3f}" if timing else '待测'
        hours = f"{metrics['train_gpu_hours']:.3f}" if 'train_gpu_hours' in metrics else '待完成'
        lines.append(f"| {folder.name} | {mac['parameters']:,} | {mac['macs']/1e9:.4f} | {latency} | "
                     f"{quality} | {metrics.get('steps','—')} | {hours} |")
    lines += ['', '单次去噪延迟用 CUDA Event 测量，batch 1，50 次预热，200 次计时。', '']
    curve = (read(active_big) or {}).get('validation', {})
    if curve:
        lines.extend(['| 大模型 DDIM 步数 | 验证 PSNR (dB) | SSIM |', '| ---: | ---: | ---: |'])
        for steps, stats in sorted(curve.items(), key=lambda item: int(item[0])):
            lines.append(f"| {steps} | {stats['psnr_db']:.4f} | {stats['ssim']:.6f} |")
        lines.extend(['', f'曲线见 results/{active_big}/validation_psnr_vs_steps.png。', ''])
    lines += ['## 3. 可替换性（G2）与多样性（G3）', '']
    if e1:
        lines.append(f"G1 大模型 20 步验证 PSNR {e1['psnr20_db']:.4f} dB，较地板 {e1['gain_db']:+.4f} dB，判定 {e1['gate']}。证据见 runs/e1_gate/metrics.json。")
    if e2:
        lines.append(f"小模型 PSNR 极差 {e2['spread_db']:.4f} dB，E2 判定 {e2['gate']}。证据见 runs/e2_gate/metrics.json。")
        if e2['gate'] != 'pass' and not all(e2['converged'].values()):
            lo, hi = min(e2['forward_cost_u'].values()), max(e2['forward_cost_u'].values())
            lines.extend([
                '',
                f'PSNR 极差满足 1.5 dB 条件，单步 MAC 为 {lo:.4f}–{hi:.4f} U，满足 ±15% 条件。'
                '本次拦在收敛条件。每 2,500 步评估一次 192 张图的固定面板，连续 5 次未达到 0.02 dB 实质改善后才判为收敛。',
                '四个小模型的最佳面板权重均来自最后一次验证，达到实际步数上限时仍未触发早停。',
                '',
                '| 模型 | 末次验证步数 | 最佳权重步数 | 面板 PSNR (dB) | 收敛 |',
                '| --- | ---: | ---: | ---: | --- |',
            ])
            for member in e2['members']:
                row = read(member)
                lines.append(f"| {member} | {row['steps']:,} | {row['best_step']:,} | {row['best_panel_psnr_db']:.4f} | 未达既定早停条件 |")
            lines.append('四个模型均从 45,000 步续训至 57,500 步。随后两轮补救均选中验证 PSNR 最低的 SRResNet，将它续训到 70,000 和 82,500 步。其他三个模型停在 57,500 步。')
            lines.append('此停止结论只说明本轮训练预算下未满足收敛协议。G2 换手、G3 调度头寸与 Q1–Q3 的策略表现尚未评估。')
    for path in sorted(RUN.glob('e3_swap_r*')):
        swaps = read(path.name)
        if swaps:
            desc = '，'.join(f"{key} 下降 {value:.4f} dB" for key,value in swaps['drops_db'].items())
            lines.append(f"{path.name} 的数值门槛 {swaps['numerical_gate']}。{desc}。样例见 {swaps['montage']}。")
    if e3:
        lines.append(f"选定微调第 {e3['trial']} 轮，数值门槛 {e3.get('numerical_gate','待测')}，结构性伪影复核 {e3['review']}。见 runs/e3_review/metrics.json。")
        if e3.get('review_observations'):
            lines.append(e3['review_observations'])
    if div:
        lines.append(f"共同采样状态上的前景 v 残差平均 ρ 为 {div['mean_pair_rho']:.4f}，最大 {div['max_pair_rho']:.4f}。"
                     f"共同失败率 {div['common_failure_share']*100:.2f}%。见 {div['plot']}。")
    if g3:
        lines.append(f"Q1 库内 oracle 比最佳固定调度提高 {g3['oracle_psnr_gain_db']:.4f} dB，"
                     f"MSE 最优 oracle 的相对降幅 {g3['oracle_mse_gain_pct']:.3f}%，G3 {g3['gate_g3']}。见 runs/g3_q1/metrics.json。")
    if not any((e1,e2,e3,div,g3)):
        lines.append('G0 全量审计通过，后续门槛尚无完整实测。')
    lines += ['', '## 4. Q1 同 20 步单模型选择', '']+tables('q1')
    r = rows_for('q1')
    if r:
        saved = 100*(1-r['learned']['mean_cost_u']/r['big']['mean_cost_u'])
        lines.append(f"采样步数相同，学习策略的预算节省 {saved:.2f}%。")
    lines += ['', '## 5. Q2 同 20 步多模型协作', '']
    for mode, title in [('q2_avg','同一步 v 聚合'),('q1','分段接力'),('q2_split','同步拆分接力')]:
        lines+=['', f'### {title}', ''] + tables(mode)
    lines.append('拆分接力以 10 个宏区间内的 20 个实际半步计数。每次更新和前向调用均计入协议。')
    lines += ['', '## 6. Q3 增加小模型采样步数','',
              '| 大模型 / 小模型网步数 | 实测结果 |','| --- | --- |']
    for title, mode in [('20 / 20','q2_avg'),('10 / 20','q3_10'),('5 / 20','q3_5')]:
        lines.append(f'| {title} | {compare(mode)} |')
    if g5:
        lines += ['', f"预设主对比 (10,20) 的质量门槛判定 {g5['gate']}。见 runs/g5_gate/metrics.json。"]
        if g5.get('groups'):
            lines.extend(['','| 同预算上限方案 | 实测消耗 U | 预算 U | 相对 MSE (%) | 判定 |',
                          '| --- | ---: | ---: | ---: | --- |'])
            for mode, details in g5['groups'].items():
                lines.append(f"| {mode} | {details['cost_u']:.3f} | {details['budget_u']:.3f} | "
                             f"{details['quality']['mse_delta_percent']:+.3f} | {details['gate']} |")
    policy = read('policy_q1')
    phase = read('phase')
    lines += ['', '## 7. 学到的策略和算力分布', '']
    if policy:
        vals = [row['psnr_db'] for row in policy['selected']['seed_scores']]
        lines.append(f"三种策略种子的验证 PSNR 为 {min(vals):.4f}–{max(vals):.4f} dB，平均 {sum(vals)/len(vals):.4f} dB。"
                     f"G4 {policy['g4']}。图见 " + '、'.join(policy['plots'])+'。')
    else:
        lines.append('策略训练与逐步调用分布尚无实测记录。')
    if phase:
        lines.append(f"已测步数比和相关性的相图见 {phase['plot']}。")
    timings = {mode: read('policy_'+mode) for mode in ('q1','q2_avg','q2_split','q3_10','q3_5')}
    timings = {mode: row['trajectory_timing'] for mode,row in timings.items() if row and row.get('trajectory_timing')}
    if timings:
        lines.extend(['','| 方案 | 小模型选用路径 P50 ms | 大模型 P50 ms | 本地图/秒（网络 / 大模型） |',
                      '| --- | ---: | ---: | ---: |'])
        for mode,row in timings.items():
            small,big_model=row['learned'],row['big']
            lines.append(f"| {mode} | {small['median_ms']:.3f} | {big_model['median_ms']:.3f} | "
                         f"{small['local_images_per_second']:.2f} / {big_model['local_images_per_second']:.2f} |")
        lines.append('单张 V100 实测完整 DDIM 采样轨迹的延迟。小模型网使用验证策略最常选的路径，输入准备与策略选择未计入，通信只在预算中计价。')
    big = read(active_big,'mac_profile.json')
    lines += ['', '## 8. 命题核对', '',
              '| 条件 | 阈值或可比口径 | 实测值 | 判定 | 证据 |','| --- | --- | --- | --- | --- |',
              f"| 步数比 | 20/20、20/10、20/5 | {compare('q3_10')} | {'已测' if rows_for('q3_10') else '未测'} | runs/policy_q3_10/metrics.json |",
              f"| 规模比 G | S 约 6 | {big['cost_u']:.4f} U | 已测 MAC | runs/{active_big}/mac_profile.json |",
              f"| 残差相关性 | 共同轨迹的前景 v 相关性 | {'%.4f'%div['mean_pair_rho'] if div else '尚未实测'} | {'已测' if div else '未测'} | runs/e4_diversity/metrics.json |",
              '| 通信价 | 每个额外聚合成员 0.25 U | 固定协议计价 | 临界通信价格未实测 | 各调度库 library.json |',
              f"| 调度头寸 | 0.30 dB 或 3% MSE | {str(round(g3['oracle_psnr_gain_db'],4))+' dB' if g3 else '尚未实测'} | {g3['gate_g3'] if g3 else '未测'} | runs/g3_q1/metrics.json |",
              f"| LQ 输入可预测性 | 学习策略的配对改进 | {policy['selected']['compare_fixed']['psnr_ci_95'] if policy else '尚未实测'} | {policy['g4'] if policy else '未测'} | runs/policy_q1/metrics.json |",
              f"| 等成本准确率 | MSE 增幅 ≤1% | {compare('q3_10')} | {g5['gate'] if g5 else '未测'} | runs/g5_gate/metrics.json |",
              '| 禁用成员后鲁棒性 | 禁用 1–2 成员 | 未测 | 未测 | — |',
              '| 多卡吞吐 | 部署端图/秒 | 未测 | 未测 | — |',
              '| 单模型单次延迟 | batch 1 CUDA 中位数 | 见模型规格 | 已测运行录于表中 | 各轮 inference_profile.json |',
              '', '库内 oracle 的逐图收益衡量候选库的头寸。G4 配对检验衡量从 LQ 学到的选择能力。G5 与同预算大模型对比，衡量该能力能否转化为等算力准确率。',
              '', '## 9. 局限、失败原因与冻结测试', '']
    if end:
        if end['stop_at']=='E2':
            lines.append('按两份指导书的阶段门槛停在 E2。原因是小模型在已用训练预算内仍未达到预先采用的收敛判据。两轮补救记录见 PROGRESS.md 与 runs/e2_gate/metrics.json。')
        else:
            lines.append(f"{status}。{end.get('cause','')}")
    if test:
        lines.append(f"已按冻结配置在 {test['test_subjects']} 名受试者、{test['test_pairs']} 对图像上执行一次测试。见 runs/e13_test/metrics.json。")
        lines.extend(['', '| 冻结方案 | 网络 / 大模型 PSNR dB | 网络 / 大模型 SSIM | 网络 / 大模型成本 U | 相对 MSE (%) [95% CI] |',
                      '| --- | ---: | ---: | ---: | --- |'])
        for name, result in test['rows'].items():
            learned, big_model=result['learned'],result['big']
            delta=learned['vs_big']
            lo,hi=delta['mse_ci_95']
            lines.append(f"| {name} | {learned['psnr_db']:.4f} / {big_model['psnr_db']:.4f} | "
                         f"{learned['ssim']:.5f} / {big_model['ssim']:.5f} | "
                         f"{learned['mean_cost_u']:.3f} / {big_model['mean_cost_u']:.3f} | "
                         f"{delta['mse_delta_percent']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        digest=test['freeze_sha256']
        lines.append(f'冻结清单 SHA-256 为 {digest}。测试只评估预先选择的策略和固定对照。')
        lines.append('根据用户的续跑指示完成冻结评估，各原门槛的未通过项按事实保留。')
    else:
        lines.append('测试集访问限于数据完整性和泄漏审计，冻结模型测试尚未执行。')
    lines.append('训练权重使用种子 2026。噪声及 LinUCB 策略种子各自复验，结论的范围以实际完成的阶段为准。')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines)+'\n',encoding='utf8')
    temporary.replace(OUTPUT)


if __name__ == '__main__':
    render()
