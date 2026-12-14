# V2 实验环境

检查时间 2026-12-11 20:23:18（北京时间）

本次实验所有模型均为从零训练，未使用任何预训练权重。S 配置第一轮，DDIM η=0，采样上限 20 个更新步。

## 硬件与存储

~~~text
bme_gpu01
/public_bme2/bme-wangqian2/zhongach2024/Reinforcement_Learning_Project_V2
index, name, uuid, memory.total [MiB], memory.used [MiB], utilization.gpu [%], driver_version
0, Tesla V100S-PCIE-32GB, GPU-3b2ee456-25d9-1582-5df7-268d5725f8ab, 32768 MiB, 0 MiB, 0 %, 550.54.15
pid, used_gpu_memory [MiB]
Filesystem                      Size  Used Avail Use% Mounted on
12.12.12.249:/mnt/bme2024/data   67T   65T  1.5T  98% /public_bme2
share                           740T   91T  650T  13% /home_data
quota exit=0
~~~

## MambaIR

~~~text
Python 3.8.19 (default, Mar 20 2024, 19:58:24) 
PyTorch 2.1.2 CUDA 11.8
numpy 1.24.3
scipy 1.8.1
pandas 2.0.3
matplotlib 3.7.5
skimage 0.20.0
nibabel 5.2.1
Pillow 10.4.0
thop True
GPU Tesla V100S-PCIE-32GB Memory bytes 34072559616
~~~

预算压测第 1 次使用 fused AdamW 时，PyTorch 2.1.2 报 channels-last 参数与优化器张量布局不一致。切换到同一 AdamW 优化规则的 foreach 路径，报错见 .runtime/e1.attempt1.log。

## S 配置预算压测

使用实际训练数据抽取一个批次，每次计时重复一批更新。表中的时长估算只含优化步，不含验证与后续调度枚举。

| 模型 | 批大小 | 训练裁剪 | 训练步中位数 ms | 目标步数 | 优化预计 h | GMAC | U |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| d_big | 8 | 128 | 18.157 | 50000 | 0.252 | 12.2405 | 6.2092 |
| unet_s | 16 | 128 | 15.150 | 30000 | 0.126 | 1.9713 | 1.0000 |
| nafnet_t | 16 | 128 | 55.390 | 30000 | 0.462 | 1.8580 | 0.9425 |
| restormer_t | 16 | 128 | 54.311 | 30000 | 0.453 | 2.0454 | 1.0376 |
| srresnet_t | 16 | 128 | 15.216 | 30000 | 0.127 | 2.0156 | 1.0224 |
