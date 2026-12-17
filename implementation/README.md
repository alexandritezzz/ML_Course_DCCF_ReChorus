# DCCF 复现 —— Disentangled Contrastive Collaborative Filtering (SIGIR'23)

在 [ReChorus](https://github.com/THUwangcy/ReChorus) 框架上复现 DCCF 模型，
并与框架内置的 BPRMF、LightGCN 在两个数据集上进行对比实验。

## 论文

Xubin Ren, Lianghao Xia, Jiashu Zhao, Dawei Yin, Chao Huang.
*Disentangled Contrastive Collaborative Filtering*. SIGIR 2023.
官方实现：https://github.com/HKUDS/DCCF

## 环境

- Python 3.8
- PyTorch 1.11 (CUDA 11.3)
- numpy, pandas, scipy, tqdm

安装：

    conda create -n dccf python=3.8
    conda activate dccf
    pip install -r requirements.txt

## 数据

使用 ReChorus 内置的两个数据集，均为隐式反馈 Top-K 推荐任务：

| 数据集 | 用户 | 物品 | 交互数 | 人均交互 |
|---|---|---|---|---|
| Grocery_and_Gourmet_Food | 14681 | 8713 | 151254 | 10.3 |
| MovieLens-1M | 6034 | 3125 | 994338 | 164.8 |

- Grocery 的 `train/dev/test.csv` 仓库已提供，开箱可用。
- MovieLens-1M 仓库仅提供预处理 notebook，本文另附 `data/MovieLens_1M/gen_ml1m.py`
  生成 csv（rating≥4 视为正反馈，5-core 迭代过滤，leave-one-out 切分，
  并为 dev/test 采样 99 个未交互负样本）。

注意：需从 `src/` 目录运行，并通过 `--path ../data/` 指定数据路径。

## 代码结构

    src/models/general/DCCF.py          DCCF 模型实现（本文主要工作）
    src/models/general/DCCF_stage4.py   消融版本（去掉对比学习）
    data/MovieLens_1M/gen_ml1m.py       第二数据集生成脚本
    其余文件为 ReChorus 框架原始文件，未做修改

## 运行

    cd src

    # 1. DCCF（完整模型）
    python main.py --model_name DCCF --dataset Grocery_and_Gourmet_Food --path ../data/ \
      --gpu 0 --emb_size 32 --n_layers 2 --n_intents 128 --ssl_reg 0.1 --temp 1.0 \
      --batch_size 4096 --lr 1e-3 --epoch 100 --early_stop 10 \
      --test_all 0 --topk 20,40 --metric NDCG,HR

    # 2. 基线 BPRMF
    python main.py --model_name BPRMF --dataset Grocery_and_Gourmet_Food --path ../data/ \
      --gpu 0 --emb_size 32 --batch_size 4096 --lr 1e-3 \
      --epoch 100 --early_stop 10 --test_all 0 --topk 20,40 --metric NDCG,HR

    # 3. 基线 LightGCN
    python main.py --model_name LightGCN --dataset Grocery_and_Gourmet_Food --path ../data/ \
      --gpu 0 --emb_size 32 --n_layers 2 --batch_size 4096 --lr 1e-3 \
      --epoch 100 --early_stop 10 --test_all 0 --topk 20,40 --metric NDCG,HR

    # 4. 消融：去掉对比学习
    python main.py --model_name DCCF --ablation no_cl --dataset Grocery_and_Gourmet_Food \
      --path ../data/ --gpu 0 --emb_size 32 --n_layers 2 --n_intents 128 \
      --batch_size 4096 --lr 1e-3 --epoch 100 --early_stop 10 \
      --test_all 0 --topk 20,40 --metric NDCG,HR

运行 MovieLens-1M 时，将 `--dataset` 改为 `MovieLens_1M`，并建议将 `--epoch` 设为 50。

### 消融开关说明

`DCCF.py` 提供两个开关，用于重现报告中的消融实验：

| 参数 | 取值 | 含义 |
|---|---|---|
| `--ablation` | `full`（默认） | 完整 DCCF |
| | `no_cl` | 去掉对比学习 |
| | `no_aug` | 去掉自适应图增强与对比学习 |
| | `no_intent` | 仅保留图卷积（去掉意图、增强、对比学习） |
| `--agg` | `sum`（默认） | 官方逐层求和聚合 |
| | `mean` | LightGCN 式平均聚合 |

## 实验结果

### Grocery_and_Gourmet_Food（3 个随机种子，均值 ± 标准差）

| 模型 | HR@20 | NDCG@20 | HR@40* | NDCG@40* |
|---|---|---|---|---|
| BPRMF | 0.5248 ± 0.0061 | 0.2703 ± 0.0039 | 0.6750 | 0.3037 |
| LightGCN | **0.6064 ± 0.0012** | **0.3215 ± 0.0003** | **0.7581** | **0.3523** |
| DCCF w/o CL | 0.5414 ± 0.0055 | 0.2642 ± 0.0015 | 0.6840 | 0.2938 |
| DCCF (full) | 0.5462 ± 0.0065 | 0.2889 ± 0.0019 | 0.6948 | 0.3189 |

\* @40 为单种子（seed=0）结果。

### MovieLens-1M（单种子，seed=0）

| 模型 | HR@20 | NDCG@20 | HR@40 | NDCG@40 |
|---|---|---|---|---|
| BPRMF | **0.8210** | **0.4166** | **0.9380** | **0.4409** |
| LightGCN | 0.6337 | 0.2912 | 0.8305 | 0.3314 |
| DCCF w/o CL | 0.6202 | 0.2834 | 0.8285 | 0.3261 |
| DCCF (full) | 0.4748 | 0.2199 | 0.6622 | 0.2581 |

### 消融实验（Grocery_and_Gourmet_Food, seed=0）

| 变体 | HR@20 | NDCG@20 |
|---|---|---|
| DCCF (full) | 0.5446 | 0.2884 |
| 仅图卷积（w/o intent+aug+CL） | 0.5532 | 0.2750 |
| w/o CL | 0.5389 | 0.2642 |
| full, n_layers=1 | 0.5657 | 0.2898 |
| full, cen_reg=0 | 0.5447 | 0.2893 |
| full, agg=mean | 0.4333 | 0.2329 |

## 实现要点

1. **稀疏算子替换**：官方实现依赖 `torch_scatter` / `torch_sparse` 的 `spmm` 与
   `spspmm`，需按 CUDA 版本编译安装，可移植性差。本文改用 PyTorch 原生
   `torch.sparse.mm` 实现图传播，数学上等价，免除了对 PyG 生态的依赖。

2. **接口命名冲突**：官方 `DCCF.inference()` 语义为"执行全图传播"且不接受参数，
   而 ReChorus 的 `BaseRunner.predict()` 要求模型提供
   `inference(batch) -> {'prediction': ...}` 接口。二者同名不同义，直接搬运会抛出
   `TypeError: inference() takes 1 positional argument but 2 were given`。
   本文将前者重命名为 `_propagate()`，并新增 `inference(self, feed_dict)` 转发至
   `forward()`，在不修改框架代码的前提下完成适配。

3. **正样本列序保护**：`BaseRunner.fit()` 为缓解模型"记忆第 0 列为正样本"的退化
   行为，会在前向后随机打乱 `feed_dict['item_id']` 的列序。这对仅依赖 `prediction`
   的 BPR 损失无害，但对比学习需要精确的正样本索引。本文在自定义
   `Dataset._get_feed_dict()` 中额外写入 `feed_dict['pos_item']` 保留原始正样本，
   `loss()` 中使用该键而非 `item_id[:, 0]` 计算 InfoNCE。若遗漏此步，模型不会
   报错，但会以负样本作为正样本进行对比学习，导致指标异常。

4. **分阶段渐进验证**：实现过程拆分为 5 个阶段（纯 MF → 图卷积 → 意图解耦 →
   自适应增强 → 对比学习），每阶段独立运行并观测指标，确保各模块逐层生效。

## 复现验证

在 DCCF 官方代码与官方 Gowalla 数据上运行原生训练脚本 1 个 epoch：

| 指标 | 论文（150 轮） | 本文（1 轮） |
|---|---|---|
| Recall@20 | 0.1876 | 0.1265 |
| Recall@40 | — | 0.1838 |
| NDCG@20 | 0.1123 | 0.0739 |
| NDCG@40 | — | 0.0888 |

单轮结果为论文终值的约 67%，符合训练轮次严重不足（1/150）的预期，用于验证
数据管线与模型前向的正确性，不作为复现精度的结论。

## 评测口径说明

本文采用 ReChorus 的 **1 正样本 + 99 负样本固定候选集**协议进行评测（负样本由
数据预处理阶段生成，非事后采样）；训练阶段 `num_neg=1`，损失为
`softplus(neg_score - pos_score)`，与官方 `model.py` 一致，未使用 ReChorus
自带的多样本 softmax 加权 BPR。模型按验证集 NDCG@20 最优轮次选取。

该口径与 DCCF 论文的 leave-one-out 全量排序不同，故绝对值不与论文直接比较，
模型间横向对比在同一口径下有效。

评测实现正确性验证：未训练的 DCCF 在测试集上 HR@20 = 0.2350，接近 100 候选下
的随机水平（20/100 = 0.20）。
