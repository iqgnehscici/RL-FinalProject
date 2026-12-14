# zac_RL_project_round1

本项目研究 **MRI 2× 超分辨率中的扩散算子调度**。以一个从零训练的条件扩散 UNet 为大模型基线，另训练四个计算量接近、结构不同的小模型。把这些小模型当作可替换的去噪算子，预先定义它们在 DDIM 时间轴上如何接力、聚合，再试验能否用低质量图像的特征为每张图选择路线，以更少的算力获得接近大模型的重建质量。

本轮完成了 E0–E13，包括四个小模型续训、换手验收、Q1–Q3、补充实验和单次冻结测试。完成状态记录于 2026 年 12 月 13 日，报告保留通过和未通过的门槛。 [实验状态](runs/experiment_state/metrics.json) · [运行时间线](docs/PROGRESS.md)

## GitHub 仓库内容

这里保存实验代码、配置、报告、汇总指标及统计图。IXISR 数据、带 MRI 切片的复核合图、逐图数组、权重、缓存和运行日志存放在集群。文档中标为「集群留存」的文件可在集群项目中查阅。保存的冻结清单用于追溯原实验，执行冻结校验所需的完整产物仍在集群。后面的启动示例适用于集群环境。

## 快速找到要看的内容

| 想看什么 | 文件 |
| --- | --- |
| 各项实验具体怎么做、结果怎样得到 | [完整结果和方法](docs/RESULTS_SUMMARY.md) |
| 只阅读大模型 20 步对照 | [20 步专题报告](docs/RESULTS_SUMMARY_20STEP.md) |
| 通信费用、模型规模、成员失效和 CUDA streams | [补充实验](docs/SUPPLEMENTARY_RESULTS.md) |
| 数据配对、数据范围、划分审计和 LQ 地板线 | [数据审计](DATA_REPORT.md) |
| GPU、软件版本和训练压测 | [环境记录](docs/ENV_REPORT.md) |
| 冻结了哪些产物，最终测试各项分数是多少 | [冻结清单](frozen.json) · [测试原始指标](runs/e13_test/metrics.json) |
| 最初的研究问题和门槛定义 | [V2 实验指导书](docs/实验指导书V2_扩散模型RL算子调度.md) · [一页纸执行说明](docs/一页纸Prompt_交给执行AI.md) |

## 数据与统一实验口径

数据位于集群 `/home_data/home/zhongach2024/IXISR`。读取目录结构为 `IXISR/{train,valid,test}/{HQ,LQ}/`。按文件名中的受试者 ID 和切片编号匹配 `HR_PD_<ID>_<slice>.nii.gz` 和 `LR_PD_B_2X_<ID>_<slice>.nii.gz`。本批数据都是 **2× 超分**，HQ 和已上采样的 LQ 均为 **240×240×1**，同网格的 LQ 直接作为条件图像。数据源只读，数据审计生成的训练、验证缓存写入项目内的 `.runtime/tensors/`。 [读取实现](data/audit.py) · [数据审计结果](DATA_REPORT.md)

| 划分 | 受试者 | 配对切片 | 用途 |
| --- | ---: | ---: | --- |
| train | 101 | 9,696 | 训练扩散模型及换手微调，另从每人取 5 张，共 505 张拟合路线选择策略 |
| valid | 32 | 3,072 | 监控训练、枚举及评估路线、选策略设置和固定路线 |
| test | 43 | 4,128 | 冻结前做数据完整性与重叠审计，冻结后做一次正式质量评估 |

三个划分按受试者、配对键、文件名、压缩文件哈希和规范化像素哈希检查，跨划分重叠均为零。直接把验证 LQ 与 HQ 比较，得到 28.9453 dB PSNR、0.940234 SSIM，作为输入基线。 [E0 指标](runs/e0_audit/metrics.json)

- **扩散协议。** 本轮使用 S 配置，训练随机裁剪 128×128，验证和测试在完整 240×240 网格执行。像素空间条件扩散采用 250 步余弦训练日程和 v 预测，网络在解析条件先验上学习残差。采样用 DDIM，η=0。整图质量评估复用 2026–2029 四个初始噪声种子。 [扩散实现](diffusion.py) · [训练代码](train_diffusion.py)
- **质量统计。** 逐切片计算 PSNR、MSE 和 SSIM，先平均该切片的四个种子，再平均同一受试者的切片，最后等权平均受试者。PSNR 使用动态范围 1，SSIM 使用 11×11 高斯窗口。差值区间来自 5,000 次受试者级配对自助抽样。相对 MSE 为 `(方案 MSE / 基线 MSE − 1) × 100%`。 [指标实现](metrics.py) · [配对区间实现](bandit.py)
- **算力与延迟。** 240×240 输入下，小 UNet 的一次前向约 1.9713 GMAC，定义为 1 U。大 UNet 一次前向约 6.2092 U。同一步聚合 `k` 个成员额外计 `(k−1) × 0.25 U`，总成本为这些费用与各次实际前向的和。预算列是允许的上限，平均成本是策略实际消耗。实际 GPU 延迟用 CUDA Event 另外测量。 [前向测量](experiments/measure.py) · [预算实现](schedules.py) · [大模型成本记录](runs/d_big/mac_profile.json)

## 模型和路线怎样组织

大模型及四个基本小模型从随机初始化开始训练。本轮的策略实验使用 E3 选出的第 1 轮换手微调小模型。每员从 E2 权重继续训练 4,000 步，以冻结的同伴扰动训练状态，重算 v 目标，再做有监督回归。

| 标识 | 模型 | 基础配置 | 20 步基础验证 PSNR | 单次前向 U |
| --- | --- | --- | ---: | ---: |
| 大模型 | 条件 UNet | [d_big](configs/d_big.yaml) | 34.7859 | 6.20924 |
| A | 小 UNet | [unet_s](configs/unet_s.yaml) | 34.0164 | 1.00000 |
| B | NAFNet | [nafnet_t](configs/nafnet_t.yaml) | 33.7442 | 0.94251 |
| C | Restormer | [restormer_t](configs/restormer_t.yaml) | 34.0726 | 1.03757 |
| D | SRResNet | [srresnet_t](configs/srresnet_t.yaml) | 32.9425 | 1.02243 |

微调运行名带 `_dropout_r1`。每个运行目录的 `best.pth` 是推理所取的最佳或选定 EMA 权重，`last.pth` 保存续训所需状态。小模型收敛和验证分数的最终记录在 E2 续跑产物中。 [E2 续训](runs/e2_resume/metrics.json) · [E3 选用权重和验收](runs/e3_review/metrics.json)

| 比较 | 大模型／小模型网实际更新数 | 候选条数 | 小模型网如何执行 |
| --- | --- | ---: | --- |
| Q1，`q1` | 20／20 | 238 | 每次更新由一个算子负责，通常在连续段的边界换手 |
| Q2 聚合，`q2_avg` | 20／20 | 224 | 同一步用 2–3 个算子预测同一个状态的 v，平均后作一次更新 |
| Q2 拆分，`q2_split` | 20／20 | 224 | 10 个宏区间各做两个连续半步，第二个算子继承第一个的输出 |
| Q2 分段 | 20／20 | 238 | 复用 Q1 的路线和评估，每个连续段交给一名成员 |
| Q3，`q3_10` | 10／20 | 666 | 小模型网保持 20 次更新，预算上限取 10 步大模型的 62.092 U |
| Q3，`q3_5` | 5／20 | 286 | 小模型网保持 20 次更新，预算上限取 5 步大模型的 31.046 U |

Q3 的 20 对 20 参照引用 Q2 聚合与 20 步大模型的验证结果。Q3 的候选集合可以包含同一步聚合，以及在指定位置只用解析先验更新的路线。 [路线生成与校验](schedules.py) · [完整路线实验](docs/RESULTS_SUMMARY.md)

### 逐图路线选择

1. **构建候选与评分。** 枚举路线，记录训练子集与完整验证集在四个种子下的逐图 PSNR 和 MSE。相同 DDIM 前缀可共享计算。
2. **拟合 LinUCB。** 从 LQ 提取强度统计、前景比例、梯度等特征，用训练分数表模拟动作和奖励反馈。动作是一整条候选路线。模型系数从训练切片的奖励估计，验证集用于奖励缩放和选择最终特征、探索与成本参数。
3. **验证对照。** 最佳固定路线取整套验证集平均 PSNR 最高的一条。随机对照逐图随机抽取。Oracle 按每张图的 HQ 分数从候选库挑路线，用来估计库内可利用空间。推理时逐图学习策略只看 LQ，在开始采样前选一次路线。
4. **冻结后测试。** 在验证结束时锁定模型、候选库、策略系数与固定路线。正式测试用冻结策略逐图选择路线，用冻结固定路线作对照，用测试 HQ 给重建结果评分。

[候选枚举](enumerate_schedules.py) · [LinUCB 与 Oracle](bandit.py) · [整图复评](evaluate_policies.py) · [测试实现](final_test.py)

## 关键结果

下表的学习路线与大模型均执行 20 次实际更新。测试 PSNR 差定义为学习路线减大模型。

| 比较 | 验证 PSNR，学习／大模型 dB | 冻结 PSNR，学习／大模型 dB | 冻结 PSNR 差 及 95% 区间 dB | 冻结成本，学习／大模型 U |
| --- | --- | --- | --- | --- |
| Q1／Q2 分段 | 34.7420／34.7859 | 34.6552／34.8363 | −0.1811 [−0.3214, −0.0465] | 20.005／124.185 |
| Q2 聚合 | 34.7514／34.7859 | 34.5036／34.8363 | −0.3328 [−0.5778, −0.0857] | 44.109／124.185 |
| Q2 拆分 | 34.7949／34.7859 | 34.6417／34.8363 | −0.1947 [−0.3759, −0.0127] | 19.830／124.185 |

- **换手与策略。** G2 的数值与结构复核通过。五个候选库的 Oracle 空间均达到 G3，学习策略相对最佳固定路线的验证配对区间均覆盖 0，G4 未通过。 [换手复核](runs/e3_review/metrics.json) · [各库的 G3/G4 对照](docs/RESULTS_SUMMARY.md)
- **预算比较。** Q2 拆分验证 PSNR 与大模型相差 +0.0090 dB，冻结测试差为 −0.1947 dB。Q3 对 10 步及 5 步大模型时，20 步小模型网的验证 MSE 分别高 7.728% 和 19.196%，两项均未通过 G5。 [G5 指标](runs/g5_gate/metrics.json) · [冻结测试](runs/e13_test/metrics.json)
- **执行性能。** 低 U 表示较少的计价算力。实测单卡延迟仍受算子结构、调用方式和串行依赖影响。单卡 streams 复测中，Q2 聚合 P50 为 269.90 ms，串行为 266.86 ms。 [本地计时](runs/e12_performance/metrics.json)

## 实验编号与产物索引

| 阶段 | 生成什么 | 已保存的记录 |
| --- | --- | --- |
| E0 | 配对、尺寸、划分审计及直接 LQ 评分 | [E0 审计 JSON](runs/e0_audit/metrics.json) |
| E1 | 大模型训练与采样步数基线 | [大模型训练和验证](runs/d_big/metrics.json) · [G1](runs/e1_gate/metrics.json) |
| E2 | 四个小模型训练、续跑与成本对齐 | [最终 E2](runs/e2_resume/metrics.json) |
| E3 | 微调前后固定路线验收，六张切片结构复核 | [微调前](runs/e3_swap_r0/metrics.json) · [微调后](runs/e3_swap_r1/metrics.json) · [结构复核](runs/e3_review/metrics.json) |
| E4 | 同一 DDIM 状态上的前景 v 残差相关性，以及各模型独立重建的共同高误差率 | [E4 指标](runs/e4_diversity/metrics.json) · [相关矩阵](results/e4_diversity/rho.png) |
| E5–E7 | 各路线家族的学习、固定、随机和 Oracle 验证对照 | [Q1](runs/policy_q1/metrics.json) · [Q2 聚合](runs/policy_q2_avg/metrics.json) · [Q2 拆分](runs/policy_q2_split/metrics.json) · [Q3 对 10 步](runs/policy_q3_10/metrics.json) · [Q3 对 5 步](runs/policy_q3_5/metrics.json) |
| E8 | 逐步成本、策略曲线、单卡延迟、步数比对照 | [Q1 逐步成本图](results/policy_q1/cost_by_slot.png) · [步数比数据](runs/phase/metrics.json) |
| E9 | 固定候选库下扫描聚合通信计价 | [费用敏感性数据](results/e9_communication/sensitivity.csv) |
| E10 | 对比 G≈4、6、8 的大模型与相应预算内的既有路线 | [规模对照](runs/e10_scale/metrics.json) |
| E11 | 枚举禁用一员或两员后的质量变化 | [成员故障结果](runs/e11_robustness/metrics.json) |
| E12 | V100S 串行与本地 CUDA streams 的 P50、P95、吞吐和显存 | [执行性能](runs/e12_performance/metrics.json) |
| E13 | 一次测试入口执行全部冻结比较 | [启动记录](runs/e13_test/execution_started.json) · [质量和成本](runs/e13_test/metrics.json) |

本轮的选路动作粒度为整条路径。逐步 MDP、策略梯度、M 配置整图重训以及跨卡或跨机吞吐实测仍属于后续研究范围。

## 目录结构和常用文件

~~~text
zac_RL_project_round1/
├── README.md                     项目导航与复现说明
├── DATA_REPORT.md                数据审计入口生成的报告
├── docs/                         指导书、进度、环境与结果报告
├── configs/                      基础模型和 E10 大模型配置
├── data/                         IXISR 配对、读取、缓存与审计代码
├── models/                       四种小模型和条件扩散封装
├── experiments/                  换手微调、残差诊断、算力测量和 E9–E12
├── reporting/                    自动生成主报告和补充报告
├── tests/                        候选路线与预算单测
├── diffusion.py                  扩散日程、初始噪声、DDIM 更新
├── train_diffusion.py            从零训练与检查点续训
├── eval_diffusion.py             单模型全验证评估
├── metrics.py                    图像质量指标
├── schedules.py                  候选路线生成与预算约束
├── enumerate_schedules.py        批量路线评分、前缀复用和续跑
├── bandit.py                     LinUCB 拟合、固定对照与 Oracle
├── evaluate_policies.py          复评选中的路线及轨迹计时
├── final_test.py / frozen.json   冻结入口、测试入口和冻结清单
├── runs/                         权重、逐图数值、门槛和测试指标
├── results/                      曲线、复核合图与可读结果表
└── .runtime/                     集群运行环境、缓存与历史日志
~~~

冻结清单按相对路径和 SHA-256 校验核心代码。相关 Python 文件保留在根目录，包括它们直接导入的 `eval_diffusion.py`。冻结审计入口仍将数据报告写入 `DATA_REPORT.md`。其余 Markdown 文档集中在 `docs/`，辅助脚本按用途集中在 `experiments/`、`reporting/` 和 `tests/`。

以下几类运行目录最常用。

| 路径模式 | 主要文件 |
| --- | --- |
| `runs/<模型>/` | `config.yaml`、`best.pth`、`last.pth`、`metrics.json`。部分运行还有 `valid_t20_scores.npy`、`mac_profile.json`、`inference_profile.json` |
| `runs/library_<mode>/` | `library.json` 记录动作、成本、步数、种子和权重指纹。`{train,valid}_keys.npy` 记录切片键，`{train,valid}_scores.npy` 保存种子×切片×路线×指标数组，末维顺序为 PSNR、MSE |
| `runs/library_<mode>/` | `{train,valid}_status.json` 记录枚举的 `next_image` 游标和 `complete` 状态 |
| `runs/policy_<mode>/` | `policy.npz` 保存线性系数与标准化参数，`metrics.json` 保存验证对照，`*_choices.npy` 保存选择的路线编号 |
| `runs/e13_test/` | `execution_started.json` 是单次启动记录，`metrics.json` 是正式测试指标 |
| `.runtime/` | `environment.sh` 为集群环境入口，`tensors/` 为 train/valid 缓存，`v2.done` 记录当前主实验完成时间 |

迁移项目时，从项目目录取需要的代码、配置与产物。当前 Git 提交用来固定 `frozen.json`，模型权重和多数运行文件由集群项目目录保存。

## 在集群上查看与复现

### 查看现有结果

在登录节点就可以阅读报告、查看原始 JSON 和运行路线合法性测试。项目根路径如下。

~~~bash
cd -- /public_bme2/bme-wangqian2/zhongach2024/zac_RL_project_round1
python3 -m json.tool runs/policy_q2_split/metrics.json
python3 -m json.tool runs/e13_test/metrics.json
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p "test_*.py" -q
~~~

路线单测覆盖五个候选库的预算上限、最多 20 次更新、终点与序列化，并检查非法的超预算路径。 [路线单测](tests/test_schedules.py)

### GPU 环境

原实验在单张 Tesla V100S 32 GiB 上运行，使用 Conda `MambaIR`，Python 3.8.19，PyTorch 2.1.2 和 CUDA 11.8。关键依赖包括 NumPy 1.24.3、nibabel 5.2.1、Pillow 10.4.0、Matplotlib 3.7.5、PyYAML 和 THOP。环境入口会回到本项目根目录，将缓存和临时目录指向项目内 `.runtime/`，并加入项目安装的本地包路径。 [环境与版本](docs/ENV_REPORT.md) · 环境脚本（集群留存）

需要执行 GPU 训练或复评时，在自己的 Slurm GPU 分配内进入计算节点。启用环境并核对设备。

~~~bash
cd -- /public_bme2/bme-wangqian2/zhongach2024/zac_RL_project_round1
source .runtime/environment.sh
nvidia-smi -L
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))'
~~~

新分配可使用本项目先前采用的 Slurm 命令 `salloc -N 1 --cpus-per-task=8 -t 120:00:00 -p bme_gpupub --gres=gpu`。计算节点内确认分到的型号。项目的历史接力脚本中有针对旧作业 ID、特定根路径和工件命名的检查，它们反映了原始执行环境。 [环境记录](docs/ENV_REPORT.md) · Slurm 接力配置（集群留存）

### 各阶段的运行入口

以下是复现实验的入口与依赖关系。命令根据工作目录下的相对路径读写 `runs/`、`results/` 和 `.runtime/`。已有运行保留完整记录。复算时可把所需代码、配置和输入产物复制到本项目内单独的工作目录，在启用环境后进入该目录，再执行对应命令。全量 E0 的训练与验证缓存约 5.5 GiB，复算还需要为模型状态及路线评分预留空间。

| 阶段 | 命令或入口 | 前置条件与输出 |
| --- | --- | --- |
| 数据审计 | `python -m data.audit` | 只读扫描 IXISR，写出审计报告以及 train/valid 的 NumPy 缓存。 |
| 模型训练 | `python -u train_diffusion.py --config configs/d_big.yaml` | 训练和验证缓存已就绪，使用 CUDA。训练小模型时分别使用 A–D 对应配置。已有同名检查点时按同一配置恢复。 |
| 模型评估 | `python -u eval_diffusion.py --run d_big --steps 5 10 20` | 加载对应 `best.pth` 并写入逐图验证分数。参数 `--steps` 决定重写后的 `metrics.json` 里保留哪些验证步数。小模型基础对照用 `--steps 20`。 |
| 单次前向计时 | `python -u -m experiments.measure --run d_big` | 对应运行须有 `config.yaml`、`best.pth` 和静态 `mac_profile.json`。生成 CUDA 延迟和显存记录。 |
| 换手对照 | `python -u -m experiments.operator_dropout --models unet_s nafnet_t restormer_t srresnet_t --trial 0 --check-only` | 用基础权重跑四条固定路线。 |
| 换手微调 | `python -u -m experiments.operator_dropout --models unet_s nafnet_t restormer_t srresnet_t --trial 1` | 从四个基础权重各追加 4,000 步并运行数值验收。合图需人工复核，复核后的模型和状态写入 E3 复核记录。 |
| 多样性 | `python -u -m experiments.diffusion_diversity` | 读取 E1 选定的大模型和 E3 已复核的小模型，生成残差与共同失败诊断。 |
| 候选评分 | `python -u enumerate_schedules.py --mode q1 --split valid --batch 12` | E1 选模、E3 复核及 MAC 记录就绪。对同一 mode 也运行 `--split train`。可用 `--pilot` 先做两批短测。 |
| 拟合策略 | `python -u bandit.py --mode q1` | 该 mode 的训练、验证候选评分均完成，对应步数的大模型验证分数已保存。 |
| 完整路线复评 | `python -u evaluate_policies.py --mode q1` | 拟合后的选择记录就绪，使用 CUDA 补齐 SSIM 和轨迹计时。上面三条中的 mode 可改为其他已定义的路线家族。 |
| 通信与规模 | `python -m experiments.e9_communication`，`python -m experiments.e10_scale configure`，`python -m experiments.e10_scale analyze` | E9 使用完整路线分数与策略。E10 的 analyze 需先完成 G≈4 和 G≈8 的训练及 5、10、20 步评估。 |
| 故障与性能 | `python -u -m experiments.e11_e12_gpu` | 已有验证路线策略和所需权重，在已验证的单卡计算节点上运行。 |
| 汇总脚本 | `python -m reporting.report_v2`，`python -m reporting.supplement_report` | 主报告生成器写入 `docs/RESULTS_SUMMARY_AUTO.md`，补充报告生成器写入 `docs/SUPPLEMENTARY_RESULTS.md`。按方法整理的完整结果和 20 步专题版位于同一文档目录。 |

### 从现有检查点续跑

- **训练中断。** 核对该运行目录的 `last.pth`、`config.yaml` 和历史日志。用同一模型配置运行训练入口，程序从检查点恢复模型、EMA、优化器、混合精度缩放器和监控状态。延长步数用 `--extend-to`，只有本轮实际小模型续训采用的额外退火才使用 `--anneal-from` 等参数。 [训练入口](train_diffusion.py) · [本轮续跑参数](runs/e2_resume/metrics.json)
- **枚举中断。** 核对 `library.json` 中的成员、权重指纹和噪声，以及该 split 的 `*_status.json`。用同一 mode 和 split 再运行枚举，程序从 `next_image` 继续向已有分数数组写入。训练和验证的 `complete` 都为 true 后可拟合路线策略。 [枚举入口](enumerate_schedules.py)
- **已有结果。** 各阶段成功与否以 JSON 和相应工件为准。历史日志保留了早期中断。当前收敛结论以 E2 最终记录为准，正式测试以 E13 为准。 [进度](docs/PROGRESS.md) · [当前状态](runs/experiment_state/metrics.json)

### 单次冻结测试

`final_test.py --freeze` 要求验证对照完成，并且项目里尚无冻结清单。它把已选模型、权重、配置、各 mode 候选库、策略、固定路线、关键代码和门槛记录写入 `frozen.json`。既有运行在提交 `baef6bc` 固定了该清单。`final_test.py --run` 会核对当前清单与 Git 中的 `HEAD:frozen.json`，校验其中的文件 SHA-256，再以独占方式创建 `runs/e13_test/execution_started.json`。原作业接力阶段还会核对 Slurm 分配状态及剩余时间。

当前项目的 E13 已执行完成。现有测试结果通过读取 `runs/e13_test/metrics.json` 复核。启动记录和冻结清单共同标识这次实验。 [冻结实现](final_test.py) · [冻结清单](frozen.json) · [启动记录](runs/e13_test/execution_started.json) · [正式结果](runs/e13_test/metrics.json)
