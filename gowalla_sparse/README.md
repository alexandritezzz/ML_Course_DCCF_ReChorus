# Gowalla 训练入口

在仓库根目录运行。脚本使用现有 `.venv` 和 `DCCF/data/gowalla` 中的官方切分。

## 当前任务 · 旧版 DCCF 初始嵌入正则（1 组）

[train_old.py](train_old.py) 直接使用 [ReChorus 的 DCCF_old.py](../ReChorus/src/models/general/DCCF_old.py)。保留指数式 InfoNCE、稀疏反向和大批量重算。固定官方采样，默认 seed 0、150 轮、每轮 40 批、批大小 10,240、每 5 轮全排序评估。共 6,000 次更新。

```bash
# 只核对参数，不用 GPU
.venv/bin/python -B gowalla_sparse/train_old.py --plan

# 正式运行，默认 --emb_reg_target initial
.venv/bin/python -B gowalla_sparse/train_old.py --gpu 0
```

默认输出 `results/gowalla-official40-old-initial-150-seed0/`。可选 `--emb_reg_target final` 调用历史传播后正则，默认输出名中 initial 改为 final。已存在的目录不会被覆盖，入口不支持断点续训。重跑请用 `--output gowalla_sparse/results/<新目录>`。

确认 `config.json` 的 model_name、emb_reg_target、official_sampling 和训练参数。只用 `metrics.json` 中第 150 轮的 `history[-1].full_test` 做论文对照，末轮训练权重为 `final.pt`。首轮及中间测试仅看趋势。参见[阶段记录](../研究阶段概述.md)中的历史目录。两版当前均从 ReChorus 加载，末轮采样评估沿用历史负例抽样算法。

## 新版 DCCF 官方每轮 40 批

```bash
.venv/bin/python -B gowalla_sparse/train.py --official-sampling --gpu 0 --epoch 30 \
  --eval-every 5 --eval-batch-size 2048 \
  --output gowalla_sparse/results/gowalla-official40-30-seed0-eval
```

此入口调用官方训练采样器。每轮有放回地均匀抽取用户，从其训练交互中随机选择正例，从未出现在其训练集里的物品中抽取负例，共 40 批、每批 10,240 个三元组。30 轮共 1,200 次优化器更新。模型、损失、默认种子和末轮的采样测试沿用此目录的逐交互入口。批内对比损失在反向时重算，以降低大批量显存占用。

旧版完整一轮耗时 38.30 秒，PyTorch 分配峰值 2,911 MiB。该耗时未含初始化及新增的阶段性评估。

## 逐交互训练

```bash
.venv/bin/python -B gowalla_sparse/train.py --gpu 0 --epoch 150 \
  --output gowalla_sparse/results/gowalla-150-seed0
```

输出目录需为新路径。默认种子为 0，使用 Adam、学习率 0.001、批大小 4096。每轮遍历全部 1,172,425 条训练交互，共 287 个批次，沿用 `implementation` 的单负样本训练、批内对比损失和原始嵌入正则。

新版入口复用 `ReChorus/src/models/general/DCCF.py` 的前向和损失，以及 ReChorus 的训练批次。自适应稀疏传播按非零边分块计算边权梯度，并通过转置稀疏矩阵回传节点梯度。边权在反向时重算以降低显存。小图核查中预测和损失相同，参数梯度最大绝对差为 `6.94e-18`。

旧版逐交互入口在 RTX 4060 Ti 8 GB 上完成一轮 287 批训练耗时 177.65 秒，PyTorch 分配峰值 2,967 MiB。该耗时未含阶段性评估。

## 过程评估与输出

两种入口均支持 `--eval-every`（默认 5）和 `--eval-batch-size`（默认 2048）。首轮、间隔的整数倍轮次及末轮各评估一次。设为 `--eval-every 1` 可逐轮评估。评估显存不足时可降低评估批大小。训练与评估使用官方切分，用户和物品 ID 均加 1。官方已将验证集合并入训练集，过程评估仅用于观察测试表现，固定保存末轮权重。

- 终端与 `train.log` 每轮打印总损失、BPR、嵌入正则、意图正则、对比损失、训练耗时和训练峰值显存。评估轮另打印 `Full test`。
- `metrics.json` 每轮更新。`history` 的分项为 `bpr`、`emb`、`cen` 和 `ssl`，取批次均值。`training_seconds` 累计各轮训练耗时，排除评估时间。
- 评估轮的 `history[].full_test` 使用全物品排序，剔除填充物品，屏蔽训练交互，按用户平均计算 Recall@20/40、NDCG@20/40。对照论文和 `gowalla_sample` 时使用这组结果。
- `config.json` 保存运行配置，`final.pt` 保存末轮模型。末轮另保留 `sampled_test`，每个测试正例搭配 99 个固定负例，计算 HR@20/40 和 NDCG@20/40。

## 核查记录

2026-12-16 增加过程全排序评估和分项日志。当时的共享损失函数拆出分项供两种入口读取。CPU 小图对照中，完整模型和四种消融模式的总损失及参数梯度均与改动前相同。GPU 合成数据两种入口各跑 4 轮，评估间隔为 3，第 1、3、4 轮均输出全排序结果，终端、日志及 JSON 核对通过。用已有 30 轮和 150 轮 Gowalla 权重在 CPU 上复测，新评估与官方评估器的四项指标绝对差均小于 10⁻¹²。
