# Small Networks, Shared Mistakes

基于 IXI PD 脑 MRI 的 2 倍超分实验。执行顺序和验收标准见 [项目计划](MRI%20超分项目执行计划.md)，已运行的操作、作业与结果见 [实验日志](Progress/experiment_log.md)。

## 集群环境

在服务器的项目目录保留四个子目录 `code/`、`data/`、`checkpoints/`、`logs/`。以下命令从 `code/` 执行。

```bash
conda create -n ixi-mri-sr --override-channels -c conda-forge python=3.11 pip
conda activate ixi-mri-sr
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
bash cluster/submit_gpu.sh -m mri_sr.benchmark --output ../logs/benchmark.json
```

GPU 脚本默认选择 `bme_gpupub` 的 32 GB PCIe V100。可通过 `IXI_GPU_PARTITION` 和 `IXI_GPU_GRES` 改用两种许可的 V100 在 `bme_gpu` 或 `bme_gpupub` 提交。训练作业通过 Slurm 执行。
