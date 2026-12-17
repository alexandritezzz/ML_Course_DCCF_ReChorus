# DCCF 移植横向比较

2026-12-14 · 以本仓库 [DCCF/model.py](DCCF/model.py) 为计算参照，按[执行计划](DCCF大作业执行计划.md)第 4、5 节核对。仓库参考版已[改用原生稀疏算子](DCCF/CHANGELOG.md)，以下结论仅针对这个版本。

**建议以 sample_solution 为课程主结果，保留 implementation 的消融设计。** 两版在同权重下打分接近，训练时的嵌入正则与边权梯度有实质差异。两份原报告都得到 Grocery 上 LightGCN 第一、DCCF 第二，MovieLens 上 BPRMF 第一、DCCF 第三。原报告间的绝对分数不足以判断哪份代码训练得更好。

## 1. 移植核查

| 核查项 | [implementation](implementation/DCCF.py) | [sample_solution](sample_solution/DCCF.py) |
|---|---|---|
| 默认传播与打分 | 复用 LightGCN 建训练图，两层传播、意图聚合、两种增强、残差与层间求和、点积打分 | 自行构建等价训练图，采用同样的传播分支和打分方式 |
| 嵌入正则 | [传播后的批内表示](implementation/DCCF.py#L142)，惩罚随多层聚合而变 | [查表得到的原始嵌入](sample_solution/DCCF.py#L107)，与[参考版](DCCF/model.py#L205)一致 |
| 自适应边权 | [权重可反传](implementation/DCCF.py#L66)，逐批合并稀疏索引 | [边权停止梯度](sample_solution/DCCF.py#L64)，预排序索引，与[参考版](DCCF/model.py#L15)的梯度路径一致 |
| 对比损失 | 显式 exp、log 和微小常数，贴近参考公式 | 交叉熵形式，避免显式指数溢出。与带微小常数的公式有数值差异 |
| 接入方式 | 按说明将模型放入 ReChorus/src/models/general 后由原入口发现。当前目录未就位 | [独立入口](sample_solution/main.py#L64)复用 BaseReader、BaseRunner.train 和指标函数，改写批次采样、训练步和预测，另有原生 BaseRunner 测试 |
| 扩展与复查 | 提供 no_cl、no_aug、no_intent、no_gnn、mean 等开关和报告草稿 | 可设 ssl_reg=0 去掉对比项。提供小图测试、批跑、权重重载和逐行指标复算 |

两版都在训练时单独保留正例 ID。[BaseRunner.fit](ReChorus/src/helpers/BaseRunner.py#L187) 在前向计算前打乱候选，调用损失函数前只还原预测。另用原生 BaseRunner 分别对两版做了 CPU 小图训练和预测，损失均有限，预测形状均为 2×3。

### 同图同权重检验

固定小图 5 条训练边、4 个训练三元组、8 维嵌入、4 个意图、2 层、种子 1。四种情况对参考版的候选分数最大绝对误差均为 3.05×10⁻⁵。表中后两行是诊断脚本在内存中的替换，不改动原文件。

| 模型或诊断条件 | 嵌入正则项 | 总损失 | 参数梯度最大绝对误差 |
|---|---:|---:|---:|
| 仓库参考版 | 0.000523 | 1.0293124 | 0 |
| sample_solution | 0.000523 | 1.0293124 | 1.12×10⁻⁸ |
| implementation | 0.084647 | 1.1134362 | 2.67×10⁻² |
| implementation 改用原始嵌入正则 | 0.000523 | 1.0293125 | 8.55×10⁻³ |
| 再停止自适应边权梯度 | 0.000523 | 1.0293125 | 7.45×10⁻⁹ |

只改正则就能对齐这批数据的总损失，梯度仍有偏差。两项同时调整后，梯度误差降到浮点舍入量级。这能解释小图上的差异，无法单独量化各项对最终推荐指标的贡献。

## 2. 同条件短训

使用 [compare_dccf_ports.py](compare_dccf_ports.py)，两版共用 sample_solution 初始化的四个参数张量，核对邻接索引与归一化系数。统一使用 CourseRunner，适配器只转换正例字段。每次重置种子 0，共用训练顺序、负样本、候选置换和评测数据。Adam 学习率 0.001，批量 4096，32 维、2 层、128 个意图，其他参数沿用两版默认值。各训 5 轮，以验证 NDCG@20 最高轮评测测试集。

| 数据 | 版本 | 选中轮 | 验证 NDCG@20 | 测试 HR@20 | 测试 NDCG@20 | 测试 HR@40 | 测试 NDCG@40 | 显存峰值 MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Grocery | implementation | 5 | 0.28919 | 0.48137 | 0.24545 | 0.63667 | 0.27699 | 2768 |
| Grocery | sample_solution | 3 | 0.31607 | 0.51911 | 0.26656 | 0.67741 | 0.29869 | 547 |
| ML_1MTOPK | implementation | 1 | 0.12059 | 0.29228 | 0.11871 | 0.48434 | 0.15771 | 3105 |
| ML_1MTOPK | sample_solution | 5 | 0.29505 | 0.57133 | 0.26636 | 0.72338 | 0.29750 | 344 |

sample_solution 的测试 NDCG@20 分别高 0.02111 和 0.14766。Grocery 上 implementation 的验证分数从 0.23262 升至 0.28919，训练到第 5 轮仍在改善。ML_1MTOPK 上 implementation 从 0.12059 逐轮降至 0.09838，sample_solution 从 0.26513 升至 0.29505。单种子短训仅比较前 5 轮，不能推断充分训练后的优劣或统计显著性。GPU 稀疏运算可能导致复跑有波动。峰值按每次训练和评测期间 PyTorch 的 max_memory_allocated 记录，包含内存中的最佳权重副本。

## 3. 原报告及可复核性

下表为各自已报告的测试 HR@20 / NDCG@20，保留来源精度。详见 [implementation 总表](implementation/结果总表.md) 和 [sample_solution 汇总](sample_solution/results/comparison.md)。

| 数据与来源 | BPRMF | LightGCN | DCCF |
|---|---:|---:|---:|
| Grocery · implementation，3 种子 | 0.5248 / 0.2703 | 0.6064 / 0.3215 | 0.5462 / 0.2889 |
| Grocery · sample_solution，3 种子 | 0.51105 / 0.25892 | 0.59224 / 0.30756 | 0.52056 / 0.26927 |
| MovieLens 逐用户留出 · implementation，1 种子 | 0.8210 / 0.4166 | 0.6337 / 0.2912 | 0.4748 / 0.2199 |
| ML_1MTOPK 时间切分 · sample_solution，3 种子 | 0.74333 / 0.36565 | 0.69879 / 0.33749 | 0.56739 / 0.26245 |

- **Grocery**。两份材料均使用固定 1 正 99 负，按验证 NDCG@20 选模。implementation 最多 100 轮、早停参数 10，DCCF 最优轮为 53、42、54，@40 只有种子 0。sample_solution 最多 40 轮、早停参数 6，DCCF 最优轮为 3、3、4，六次基线均选第 40 轮。训练预算、初始化顺序和采样实现均有差异。两条基线的分数也同时变化。
- **MovieLens**。在本地 ratings.dat 上重跑 [gen_ml1m.py](implementation/gen_ml1m.py#L29) 的处理逻辑，只映射输入路径并拦截 CSV 写出。1,000,209 条评分中有 575,281 条至少 4 分，5-core 后为 **574,376** 条，人均约 95.2 条。训练、验证、测试分别为 562,308、6,034、6,034，每人一条测试记录。[原报告](implementation/报告正文3-6节.md#L193)的 994,338 条正反馈和人均 164.8 条与脚本不符。原实验实际用了哪些文件仍需原日志确认。[ML_1MTOPK](ReChorus/prepare_movielens.py#L49) 按时间切分，三个划分分别为 568,761、2,562、2,874 条，测试只覆盖 226 人。两者的测试用户、权重和候选均不同。
- **证据**。从 [exp.csv](implementation/exp.csv) 复算了 Grocery 三个主模型的三种子 @20 均值，与总表一致。该 CSV 中 no_cl 只有两行，目录没有对应的完整训练日志、权重和逐行预测。对 sample_solution 调用 [summarize](sample_solution/summarize.py#L38) 的只读部分，核对 18 次运行的配置、数据摘要、选模轮次和 36 份 dev/test 预测，按原顺序复算四项指标，与 [runs.csv](sample_solution/results/runs.csv) 一致。当前根目录 .gitignore 忽略 results 目录，以上证据依赖本地文件，提交时应单独保留可公开的配置、日志和汇总。

## 4. 报告取舍与复跑

- 可以借用 implementation 的消融方案。在统一主版本上重跑对照，避免将不同训练目标下的数值并入一张消融表。仅凭三种子均值和标准差区间无法判定统计显著性。
- [仅图卷积与 LightGCN 的对比](implementation/报告正文3-6节.md#L320) 同时改变了残差、初始化和正则。设归一化邻接矩阵为 A，两层 no_intent 的输出为 (3I + 3A + A²)X，[LightGCN](ReChorus/src/models/general/LightGCN.py#L137) 为 (I + A + A²)X / 3，差距无法只归于 sum 与 mean。
- [批大小除以物品数](implementation/报告正文3-6节.md#L363) 没有去重，不能作为覆盖率。按种子 0 的 torch.randperm 打乱首轮训练记录，统计完整批次内不同正物品数占目录的平均比例。Grocery 批量 4096、8192 分别为 27.5%、43.6%，逐用户留出的 MovieLens 批量 4096 为 45.6%。这是重新抽样的核查值，历史批次未保存。

在仓库根目录用现有 CUDA 环境执行。数据检查与 sample_solution 的 5 项测试均已通过。对照脚本只向终端输出，传入 `--epochs 0` 可仅核对小图。

```bash
.venv/bin/python -B ReChorus/check_topk.py
.venv/bin/python -B sample_solution/test_dccf.py -v
.venv/bin/python -B compare_dccf_ports.py --seed 0 --epochs 5
```
