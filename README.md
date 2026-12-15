# Small Networks, Shared Mistakes

基于 IXI PD 脑 MRI 的 2 倍超分实验。执行顺序和验收标准见 [项目计划](MRI%20超分项目执行计划.md)，已运行的操作、作业与结果见 [实验日志](Progress/experiment_log.md)。

## 最新验证结果

- [完整 32 人验证组对照](results/raw_pool/valid32.csv)中，一步回归 36.70 dB，大模型 36.79 dB。只比较非路由模型，详见[两条路线的模型与评分差异](results/raw_pool/README.md)。

- [无亮度校正重训与 Shared Mistakes](results/raw_pool/README.md)复测了相同的 768 个图像块。逐块真值选路相对最佳固定路线的理论 MSE 降幅为 29.01%，按受试者用真值选一条路线为 25.28%。
- [加入受试者级 LQ 特征的 Double DQN](results/subject_dqn/README.md)在训练组比固定路线降低 16.56% 的 MSE，在 12 人验证组未观察到收益。整图平均 PSNR 从局部 DQN 的 36.44 dB 变为 36.31 dB。以上实验均未重新打开正式测试集。

## 两个分支的研究主线

[讨论短版](Progress/storyline.md) · [详细版与 Shared Mistakes 证据](Progress/storyline_explained.md) · [20 步整图实验](https://github.com/iqgnehscici/RL-FinalProject/blob/task-f-ensemble/zac_RL_project_round1/docs/RESULTS_SUMMARY.md)

两条路线的训练目标和评分尺度不同，不能直接比较绝对 PSNR。亮度对照使用 12 名路由验证受试者的全部 1,152 张切片，保留正式测试集。在代码目录运行以下命令，运行根目录需包含数据、模型和冻结的策略权重。

```bash
export IXI_RUN_ROOT="$(realpath ../data)/.."
bash cluster/submit_gpu.sh -m mri_sr.brightness_eval "$IXI_RUN_ROOT" ../logs/brightness.csv
sbatch -p bme_gpupub --gres=gpu:TeslaV100-SXM2-32GB:1 -c 4 --mem=20G -t 00:25:00 -o ../logs/refit-%j.out cluster/brightness_refit.sh
```

第一组复用第一轮权重。第二组只重训一步回归网络，改用原始 HQ 作为目标，汇总到 `../logs/raw-target/refit.csv`。两组均报告按受试者等权的 PSNR、MSE、SSIM。`raw_clipped` 对齐队友的输出范围，`raw` 保留原始预测，`hq_scaled` 仅用于检查乘以原受试者系数的影响。对重训网络，主指标看 `raw_clipped`。没有重训的 DQN 分数只表示旧权重移除输出校正后的表现。

## 集群环境

在服务器的项目目录保留四个子目录 `code/`、`data/`、`checkpoints/`、`logs/`。以下命令从 `code/` 执行。

```bash
conda create -n ixi-mri-sr --override-channels -c conda-forge python=3.11 pip
conda activate ixi-mri-sr
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --only-binary=:all: -r requirements.txt
bash cluster/submit_gpu.sh -m mri_sr.benchmark --output ../logs/benchmark.json
```

GPU 脚本默认选择 `bme_gpupub` 的 32 GB PCIe V100。可通过 `IXI_GPU_PARTITION` 和 `IXI_GPU_GRES` 改用两种许可的 V100 在 `bme_gpu` 或 `bme_gpupub` 提交。训练作业通过 Slurm 执行。

## 数据预处理

在被 Git 忽略的 `.ixi.local` 中设置 `IXI_SOURCE_ROOT`，指向包含 `train/`、`valid/` 和 `test/` 的原始数据目录。然后提交 CPU 作业。

```bash
sbatch --output=../logs/%x-%j.out cluster/preprocess.slurm
```

每位受试者保存为一个可按需读取的 `float32` 数组，轴顺序为通道、切片、高、宽，通道为原始 HQ 和 LQ。训练时从元数据取该受试者的 `k`，目标用 `HQ / k`；评分时将预测乘回 `k`。数据目录还保存随机种子和受试者分组、源文件 SHA-256、质量检查结果及 20 对训练或验证图像的检查图。

预处理验收后，以下命令筛选 D 的噪声日程，再将选中的 D 续训至 12,000 步。

```bash
sbatch --output=../logs/%x-%j.out cluster/train_d.slurm
```

D 的三组候选先各训练 4,000 步，按同批验证块上的受试者平均 MSE 选型，保存结果到 `../checkpoints/schedule.json`。

## 模型比较与路线选择

下列后续作业依次依赖前一阶段的结果。使用 `--output=../logs/%x-%j.out` 为每次提交设置独立日志。

| 条件 | 入口 | 输出 |
| --- | --- | --- |
| D 超过 LQ 基线 | `sbatch cluster/train_pool.slurm` | A/B/C、一步回归基线权重 |
| 四个小网就绪 | `sbatch cluster/cache_routes.slurm` | 训练与验证路线缓存、错误相关性、验证检查点 |
| 检查点要求重试 | `sbatch cluster/train_pool.slurm C_diverse`，之后 `sbatch cluster/cache_routes.slurm diverse` | 保留首轮缓存，另存重试结果 |
| 四步方案通过 | `sbatch cluster/train_large.slurm large` 和 `sbatch cluster/validate_rl.slurm main` | 大网的验证结果、单选和融合策略 |
| 选择保底方案 | `sbatch cluster/train_pool.slurm direct_A direct_B direct_C`，再运行 `sbatch cluster/train_large.slurm direct_large` 和 `sbatch cluster/validate_rl.slurm fallback` | 一步大网、固定组合、可停止的自适应策略 |

四步方案重试通过时，将第三项的数据和模型限定为重试版本，并给 `validate_rl.slurm main` 增加第二个参数 `diverse`。性能较弱的基线仍保留在结果中。

## 冻结测试

`mri_sr.protocol` 只用验证结果生成指定方案的测试协议。只有在训练、路线和比较指标全部确定后，才冻结权重指纹并提交测试。

```bash
python -m mri_sr.protocol --root .. --mode main --output ../logs/protocol.json
python -m mri_sr.freeze --root .. --protocol ../logs/protocol.json --output ../logs/frozen.json
sbatch --output=../logs/%x-%j.out cluster/final.slurm ../logs/frozen.json
```

模型、策略和受试者数据清单须匹配冻结记录。作业中断时使用相同协议和 GPU 型号续跑。先在每人内平均切片指标，再对受试者做配对 bootstrap。主要结果保存在 `../logs/final/summary.json`。

## 图表与报告

```bash
python -m mri_sr.synthetic --output results --episodes 20000
python -m mri_sr.result_figures --results results
python report/build_report.py --output report/研究报告.pdf
```

相关性热图由 `python -m mri_sr.correlations --cache <验证路线缓存> --output results` 生成。报告需 XeLaTeX、CTeX 和 Fandol。演示源位于 `slides/`，使用 Artifact Tool 构建，读取与报告相同的保存结果。

包含重建样例的版本使用最终作业生成的 `logs/final/reconstruction_examples.png`。报告构建时传入 `--examples logs/final/reconstruction_examples.png`。幻灯片脚本的位置参数依次为 Artifact Tool 包目录、演示技能目录、校验 Python、输出文件，以及可选的样例图路径。

## 第二轮补强实验

复用第一轮冻结模型和路线缓存。从 `code/` 执行，`RUN_ROOT` 指向含 `data/`、`checkpoints/` 和 `logs/routes/` 的目录。

```bash
python -m mri_sr.route_diagnostics --routes "$RUN_ROOT/logs/routes" --output results/round2/route_diagnostics.json
# 在 Slurm 的指定 V100 上运行以下缓存与训练入口。
python -m mri_sr.upgrade_cache --root "$RUN_ROOT" --routes "$RUN_ROOT/logs/routes" \
    --frozen results/frozen_protocol.json --output "$RUN_ROOT/logs/round2/upgrade"
python -m mri_sr.route_dqn_refit --routes "$RUN_ROOT/logs/routes" \
    --output "$RUN_ROOT/logs/round2/dqn-c0" --price 0
python -m mri_sr.upgrade_budget --cache "$RUN_ROOT/logs/round2/upgrade" \
    --output results/round2/upgrade_budget.json
python -m mri_sr.upgrade_budget --cache "$RUN_ROOT/logs/round2/upgrade" \
    --budgets 8 9 9.5 --output results/round2/upgrade_high_budgets.json
python -m mri_sr.round2_figures --results results/round2
```

六档通信价的曲线可从归档数据重绘，图中显示验证 MSE、实际成本和对偶变量 λ。

```bash
python -m mri_sr.round2_figures --results results/round2 \
    --learning results/round2/dqn_price_learning.csv
```

逐种子预算判断见 `results/round2/dqn_price_50000.csv`，统一使用第 50,000 次更新处的指标。

新版正通信价实验在 Slurm 的指定 V100 上将训练预算设为 4.9，验证仍按 5 判定。主比较使用在 DQN 实际平均成本下、由训练受试者选出的最优固定路线组合。每个种子报告匹配成本、MSE 差和受试者配对区间。

```bash
python -m mri_sr.route_dqn_refit --routes "$RUN_ROOT/logs/routes" \
    --output "$RUN_ROOT/logs/round4/refit-49" --price 1 0.1 0.25 0.5 2 \
    --budget 4.9 --evaluation-budget 5
python -m mri_sr.round2_figures --results results/round4 \
    --learning results/round4/dqn_budget49_learning.csv --matched-cost
```

异构选择以每块为单位，预算对同一批验证块取平均。监督选择器使用训练块拟合的收益预测，oracle 使用验证真值估算上限。第一轮冻结测试和报告独立归档。

逐片硬预算版本使用 `upgrade_cache --slices-per-subject 12`，默认切片抽样种子为 2031。按固定块 ID 顺序处理，每次只读当前块 LQ 特征、进度和余额。七档结果由 `python -m mri_sr.slice_budget --cache <缓存目录> --output <基线JSON>` 生成。训练作业以相同缓存和基线 JSON 调用 `mri_sr.slice_dqn`，产出逐种子权重和 `evaluation.json`。用 `python -m mri_sr.slice_figures --input <汇总JSON> --output <图路径>` 出图。统计单位为受试者，评价量为前景块平均 MSE。

完整验证见 `results/round3/slice_dqn.json`。图中额外标出与 DQN 平均成本匹配的梯度阈值策略，匹配通过两条阈值策略的概率混合完成。目标成本在阈值策略族可达范围外时，JSON 标记为无法匹配。

## 同预算逐片比较

整片监督使用与逐块监督价格规则相同的 LQ 收益预测，在每张切片内做精确预算分配。新版主表按同一硬预算展示 MSE、实际平均成本、未用预算，以及相对 DQN 的受试者配对差。默认比较旧版五份 DQN 权重。传入 `--long-weights <30,000 次更新的权重目录>` 时，同时评价新版，并以新版为配对参考。

```bash
python -m mri_sr.slice_same_budget --cache "$RUN_ROOT/logs/round3/slices" \
    --short-weights "$RUN_ROOT/logs/round3/slice-dqn" \
    --output results/round4/slice_same_budget_4k
```

正式长训使用 `mri_sr.slice_dqn --rounds 7500`，其余参数与原训练一致。以正式长训权重目录作为 `--long-weights`，并将输出设为 `results/round4/slice_same_budget`，可得到完整的七档主表和配对区间。主表同时列出离散动作成本允许达到的最大花费。

## 任务 D 合成对齐

使用已归档的 MRI 验证相关性和四步路由合成数据重跑。入口只需 CPU。

```bash
python -m mri_sr.synthetic_information --output results/round5
```

四联图的旧四步面板将 MRI 相关值投到专长代理轴，新信息时机面板使用合成误差的相关系数。输出 JSON 包含事前分配、付费动态规划、各 DQN 种子及提前知情上界。
