# Small Networks, Shared Mistakes

基于 IXI PD 脑 MRI 的 2 倍超分实验。执行顺序和验收标准见 [项目计划](MRI%20超分项目执行计划.md)，已运行的操作、作业与结果见 [实验日志](Progress/experiment_log.md)。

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
