# 文献阅读笔记

## OMS-DPM

《OMS-DPM: Optimizing the Model Schedule for Diffusion Probabilistic Models》在模型库中按去噪步搜索固定模型顺序。论文的第 4 节用性能预测器、排序损失和进化搜索，按测得的模型延迟限定预算。第 5 节比较同预算的单模型采样，并讨论小模型多步和大模型少步的取舍。第 6 节指出，更换任务或数据集时需要重新收集预测器的训练数据。

本项目沿用同预算固定顺序对照，以及按模型记录耗时的方法。四步四选一只有 256 条路径，可以用前缀树共享中间结果并枚举。论文在自然图像生成上按数据集确定顺序，本项目用真实 LQ 块和部分去噪观测做动态选择，并纳入显式网络切换成本。 [论文](https://arxiv.org/abs/2306.08860)

## ResShift

《ResShift: Efficient Diffusion Model for Image Super-resolution by Residual Shifting》第 2 节的前向过程逐步从 HR 移向上采样后的 LR。反向后验均值用网络预测的干净图像参数化，最后一步的噪声方差为零。作者发现直接优化不加后验权重的干净图像回归误差有利于性能。论文将模型移入 VQGAN 潜空间，并对自然图像退化及采样步数做对比。

本项目使用相同的前向边缘分布和反向系数，在 MRI 像素空间直接预测统一尺度下的干净图像。先在 16 名调参受试者上用 D 比较噪声日程，再让四网共享日程和固定的逐块噪声。 [论文](https://arxiv.org/abs/2307.12348)

## Res-SRDiff

《MRI super-resolution reconstruction using efficient diffusion probabilistic model with residual shifting》第 2.3 节用 15 个训练时间点和 4 次采样，初始端噪声标准差取 0.04，终端残差权重取 0.9999，几何日程指数取 0.3。第 3.3 节比较 Swin Transformer 和 U-Net 主干，讨论部分结果中的数据依赖性。

本项目参考短采样链，并把 U-Net 及低分辨率注意力作为成本匹配的两种主干设计。训练和采样先采用计划定义的同一组四个离散时间点，噪声尺度通过 IXI 验证子集决定。论文的数据为前列腺 T2 加权图像与 7T 脑 T1 定量图，本项目的数据为 IXI PD 加权脑切片。 [论文](https://arxiv.org/abs/2503.01576)
