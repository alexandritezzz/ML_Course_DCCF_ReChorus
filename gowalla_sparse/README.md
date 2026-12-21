# Gowalla 训练入口

请在仓库根目录运行 [train.py](train.py)，并按 [项目 README](../README.md) 准备环境和 `DCCF/data/gowalla` 的官方切分。训练使用 [ReChorus DCCF](../ReChorus/src/models/general/DCCF.md)。两种正则设置共用指数式 InfoNCE、稀疏反向、采样和评测流程。

```bash
# 检查默认参数，不占用 GPU 或写入结果
python -B gowalla_sparse/train.py --plan

# 初始查表向量正则（默认）和传播后向量正则
python -B gowalla_sparse/train.py --gpu 0 --emb_reg_target initial
python -B gowalla_sparse/train.py --gpu 0 --emb_reg_target final
```

默认输出为 `gowalla_sparse/results/gowalla-official40-<initial或final>-150-seed0/`。已有目录不会被覆盖，不支持断点续训。重跑时，请通过 `--output gowalla_sparse/results/<新目录>` 指定新目录。

## 训练口径

默认 seed 为 0，训练 150 轮，Adam 学习率为 0.001。官方采样器每轮均匀、有放回地抽取用户，再从被抽中用户的训练交互中抽取正例，并从该用户训练集中未出现的物品中抽取负例。每轮 40 批，每批 10,240 个三元组，共 6,000 次更新。可通过 `--plan` 和 `config.json` 核对 model_name、emb_reg_target、official_sampling 和训练参数。

[sparse_model.py](sparse_model.py) 继承 ReChorus 的模型，仅在已有边上分块计算边权梯度，再用转置稀疏矩阵回传节点梯度。反向传播时重新计算自适应边权和批内对比损失，以降低峰值显存占用。

## 过程评估与输出

支持 `--eval-every`（默认 5）和 `--eval-batch-size`（默认 2048）。在首轮、轮次为评估间隔整数倍时以及末轮各进行一次评估。设为 `--eval-every 1` 可逐轮评估。评估显存不足时，可降低评估批大小。训练与评估使用官方切分，用户和物品 ID 均加 1。官方已将验证集合并入训练集，过程评估仅用于观察测试表现，固定保存末轮权重。

- 终端与 `train.log` 每轮打印总损失、BPR、嵌入正则、意图正则、对比损失、训练耗时和训练峰值显存。在评估轮次还会打印 `Full test`。
- `metrics.json` 每轮更新。`history` 的分项为 `bpr`、`emb`、`cen` 和 `ssl`，取批次均值。`training_seconds` 累计各轮训练耗时，排除评估时间。
- 评估轮的 `history[].full_test` 使用全物品排序，剔除填充物品，屏蔽训练交互，按用户平均计算 Recall@20/40、NDCG@20/40。对照论文时取第 150 轮的 `history[-1].full_test`，中间评估仅用于观察趋势。
- `config.json` 保存运行配置，`final.pt` 保存末轮模型。末轮还保留 `sampled_test`，每个测试正例搭配 99 个固定负例，计算 HR@20/40 和 NDCG@20/40。
