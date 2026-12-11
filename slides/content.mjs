export function content(results) {
  const log = "Progress/experiment_log.md";
  const numbers = results.training
    ? [
        ["四网 PSNR", [..."ABCD"].map(name => results.training[name].psnr.toFixed(2)).join("、") + " dB"],
        ["一步回归", results.training.Regression.psnr.toFixed(2) + " dB"],
      ]
    : [["D 最佳", "36.02 dB"], ["同批 LQ", "30.98 dB"]];
  const slides = [
    { title: "小网络、共同错误", subtitle: "预算约束下 MRI 超分辨率的序列强化学习", cover: true, source: log },
    { title: "小网络何时值得接力", entries: [
      ["错误重合", "难点是否相同，逐像素误差是否同方向？"],
      ["逐块路由", "每个块有不同的路线时，重建能否优于固定顺序？"],
      ["规模对照", "质量、计算、通信和故障会怎样改变与大模型的比较？"],
    ], source: log },
    { title: "前期实验测量了识别专家的代价", subtitle: "E3 合成分类实验，20,000 轮，十个种子", entries: [
      ["能力差距", "δ = 0.1、0.2、0.3"],
      ["累计伪遗憾", "233.68、115.54、80.94"],
      ["迁移到 MRI", "上下文从题型改为图像块特征。每条路线由多步调用组成。"],
    ], source: "旧项目 results/e3_summary.csv" },
    { title: "强度校正提高了 LQ 基线", subtitle: "176 名 IXI 受试者，16,896 对 PD 加权切片", entries: [
      ["训练集", "101 人   27.82 到 32.74 dB"],
      ["验证集", "32 人   29.03 到 33.34 dB"],
      ["最终测试集", "43 人   28.55 到 33.71 dB"],
    ], source: log },
    { title: "逐块路由与整图评分", subtitle: "64 像素方块，每张 240×240 图取 25 块", flow: [
      "LQ 切块", "判断前景", "去噪与选择", "加权拼接",
    ], entries: [
      ["背景直通", "前景阈值仅根据 LQ 计算"],
      ["评分尺度", "拼接后乘回每名受试者的强度因子 k"],
    ], source: log },
    { title: "四个小网的单步计算量相差 6.7%", subtitle: "候选训练规模 12,000 步，调参集包含 16 名受试者", entries: [
      ["A / B", "深层注意力 / 浅层卷积，分别强调早期和晚期去噪"],
      ["C / D", "高频梯度损失 / 均匀采样"],
      ...numbers.slice(0, 2),
    ], source: log },
    { title: "选择与融合取决于两种误差相关", entries: [
      ["难度相关 r", "不同网络是否在相同的块上产生大误差"],
      ["方向相关 ρ", "不同网络的像素误差是否朝同一方向"],
      ["单步融合", "相同 MSE 为 e 时，平均预测的误差为 e(1 + ρ) / 2"],
    ], source: "theory/derivations.md" },
    { title: "切换需要抵消额外通信成本", entries: [
      ["单网动作", "每次调用为 1，切换增加一条消息"],
      ["双网动作", "向另一网络发图并取回预测，共两条消息"],
      ["预算控制", "根据平均花费更新 λ，切换门槛为 λc"],
    ], source: "theory/derivations.md" },
    { title: "表格 Q 在合成网格的 32 个点胜出", subtitle: "对最佳固定顺序和 LinUCB 分别比较，均为 32 / 42", image: "synthetic_regions.png",
      foot: "Q 与动态规划精确最优值的平均损失差为 0.0181。", source: "results/synthetic_routes.csv" },
  ];
  if (results.gate) {
    const gate = results.gate;
    slides.push({ title: "四步枚举检查点", subtitle: "20 人选择路线，12 人做配对比较", entries: [
      ["最佳固定顺序", gate.best_fixed + "，单网对照 " + gate.best_single],
      ["逐块选择", (gate.adaptive_vs_fixed.relative_reduction * 100).toFixed(2) + "% 的相对 MSE 降幅"],
      ["多步上限", (gate.oracle_all_vs_last.relative_reduction * 100).toFixed(2) + "% 的相对 MSE 降幅"],
    ], source: "results/gate.json" });
    slides.push({ title: "相同块上的误差高度相关", subtitle: "12 名验证受试者，768 个前景块",
      image: "error_correlations.png", foot: "难度相关为 0.982 至 0.999，方向相关为 0.832 至 0.941。",
      source: "results/error_correlations.csv" });
  } else {
    slides.push({ title: "四步枚举怎样检验动态选择", entries: [
      ["共享前缀", "256 条路线，每个块共 340 次调用"],
      ["训练受试者", "20 人选固定顺序和监督选择器"],
      ["验证受试者", "12 人对照，按受试者计算配对区间"],
    ], source: log });
  }
  if (results.fusion) {
    slides.push({ title: "验证集质量随平均成本变化", image: "quality_cost.png",
      foot: "选型和预算检查使用 12 名验证受试者。", source: "results/policy_validation.json" });
  }
  if (results.offline) {
    slides.push({ title: "单选 DQN 在验证集上落后", subtitle: "六档通信价，每档五个随机种子", entries: [
      ["对固定顺序", "30 次配对比较中，DQN 的 MSE 均显著较高"],
      ["对 LinUCB", "27 次 DQN 显著较差，3 次区间跨零"],
      ["成本", "通信价 0.25 时，DQN 平均成本 4.27，固定顺序为 4.75"],
    ], source: "results/offline_validation.csv" });
  }
  if (results.final) {
    const metrics = results.final.metrics;
    const label = metrics.adaptive ? "adaptive" : "adaptive_fusion";
    slides.push({ title: "冻结测试的整图质量", subtitle: "43 名受试者，每人权重相同", entries: [
      ["LQ 基线", metrics.lq.psnr.toFixed(2) + " dB"],
      ["自适应策略", metrics[label].psnr.toFixed(2) + " dB"],
      ["大模型", metrics.large.psnr.toFixed(2) + " dB"],
    ], source: "results/final_summary.json" });
    if (metrics.adaptive_fusion) {
      const pct = 100 * metrics.adaptive_fusion.cost / metrics.large.cost;
      slides.push({ title: "融合省计算费用，仍落后于大网", entries: [
        ["模拟总成本", "自适应融合使用大网 " + pct.toFixed(1) + "% 的每图成本"],
        ["单图延迟", metrics.adaptive_fusion.latency_ms_median.toFixed(1)
          + " ms 对 " + metrics.large.latency_ms_median.toFixed(1) + " ms"],
        ["模型失效", "随机停一或两台小网，PSNR 为 "
          + metrics.adaptive_fusion_down_1.psnr.toFixed(2) + " / "
          + metrics.adaptive_fusion_down_2.psnr.toFixed(2) + " dB"],
      ], source: "results/final_summary.json" });
    }
    if (results.examples) {
      slides.push({ title: "重建样例与误差极端", subtitle: "按自适应融合相对 LQ 的 MSE 改善选择",
        image: results.examples, foot: "每行依次为 LQ、自适应融合、大模型、HQ。",
        source: "冻结测试生成的 reconstruction_examples.png" });
    }
  }
  slides.push(
    { title: "并行度取决于任务粒度", entries: [
      ["跨块并行", "独立图像块可分给不同设备"],
      ["块内串行", "每次去噪依赖前一步输出"],
      ["十万台笔记本", "吞吐还取决于块数量、网络带宽和调度开销"],
    ], source: log },
    { title: "结果的适用范围", entries: [
      ["数据", "IXI PD 加权二维脑切片与指定的两倍退化"],
      ["强度", "以成对数据计算的 k 用于离线评分"],
      ["部署", "单 GPU 延迟与模拟通信成本，跨机时间需要另外测量"],
    ], source: log },
    { title: "参考资料", entries: [
      ["OMS-DPM", "去噪步的固定模型顺序，arXiv:2306.08860"],
      ["ResShift", "残差移位超分，arXiv:2307.12348"],
      ["Res-SRDiff", "快速 MRI 超分采样，arXiv:2503.01576"],
    ], source: "https://arxiv.org/abs/2306.08860\nhttps://arxiv.org/abs/2307.12348\nhttps://arxiv.org/abs/2503.01576" },
  );
  return slides;
}
