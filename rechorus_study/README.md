# ReChorus 对比实验

## 当前任务 · 旧版 DCCF 初始嵌入正则（6 组）

从仓库根目录使用 [run_initial.py](run_initial.py)。只运行 [DCCF_old.py](../ReChorus/src/models/general/DCCF_old.py) 完整模型，显式传入 `--emb_reg_target initial`。运行名为 `DCCF_old_initial`，与历史 `DCCF_old` 区分。

```bash
.venv/bin/python -B rechorus_study/run_initial.py plan
.venv/bin/python -B rechorus_study/run_initial.py all --gpu 0
.venv/bin/python -B rechorus_study/run_initial.py status
.venv/bin/python -B rechorus_study/run_initial.py report
```

- `all` 完成准备、训练、核验和汇总，中断后重发同一命令。默认 Grocery、ML1M 各跑 seed 0、1、2，可用 `--datasets Grocery --seeds 0` 分块。沿用下文的正式超参数、100 轮上限、早停和验证选模。
- 输出在 `results/old-initial/main/`。另开批次用 `--tag <名称>`，后续命令沿用同一 tag。短测位于 `results/old-initial/.pilots/<名称>/<轮数>/`。
- 查看 `report/summary.json` 的 `completed=6`、`complete=true`、`pilot=null`。每组 `job.json` 的 options 与 `evaluation.json` 的 parsed 应记录 initial。单模型报告不产生模型间配对表或四模型交互表。
- 将新报告 `runs.csv` 与 `results/main/report/runs.csv` 中的 `DCCF_old` 按 dataset、seed 配对，分别计算同一测试指标的 initial 减 final。对照 `DCCF` 可考察其余实现差异。`reference.csv` 中的 regularizer_change 对照队友历史表，仅覆盖历史有值的项。
- 无训练自检命令为 `.venv/bin/python -B rechorus_study/test_initial.py`。详见[阶段记录](../研究阶段概述.md)。

## 历史六模型矩阵（36 组）

原 `results/main/` 已完成。旧版两项由 `run.py` 显式传入 `--emb_reg_target final`。当前源码与历史指纹不同，复跑使用新 tag，保留旧目录供对照。以下示例使用 `replay`。

```bash
.venv/bin/python -B rechorus_study/run.py all --tag replay
```

使用仓库现有环境、两套本地 CSV 和单张 CUDA GPU。默认 GPU 0，按种子、数据集、模型串行运行，每组一个独立 Python 进程。本例输出位于 `rechorus_study/results/replay/`，不改原始数据缓存、模型、ReChorus 源码和以往训练结果。训练耗时可能达到数小时。按本机产物大小，建议预留约 6 GB 磁盘空间。

## 1. 运行与恢复

```bash
# 仅查看正式矩阵和参数，或单独准备两套数据
.venv/bin/python -B rechorus_study/run.py plan
.venv/bin/python -B rechorus_study/run.py prepare --tag replay

# 按数据集、模型或种子分块。省略某个筛选项会选中该维度的全部取值
.venv/bin/python -B rechorus_study/run.py train --tag replay --datasets Grocery --seeds 0
.venv/bin/python -B rechorus_study/run.py train --tag replay --models BPRMF LightGCN
.venv/bin/python -B rechorus_study/run.py train --tag replay --models DCCF_old DCCF_old_no_cl
.venv/bin/python -B rechorus_study/run.py train --tag replay --models DCCF DCCF_no_cl

# 训练期间可查看进度。队列结束后可单独汇总现有成果
.venv/bin/python -B rechorus_study/run.py status --tag replay
.venv/bin/python -B rechorus_study/run.py report --tag replay

# 独立试跑，仅验证入口，不参与正式复现
.venv/bin/python -B rechorus_study/run.py all --pilot 1 --tag replay --datasets Grocery --seeds 0
```

- `all` 串联准备、训练、核验和汇总。执行带筛选条件的 `all` 只训练选中的组，报告覆盖同目录全部已验收组。先分块运行再执行无筛选的 `all` 可以补齐缺口。检查 `report/summary.json` 的 `complete`、`pilot` 和 `report/status.csv`，避免误用部分结果。
- `--tag run2` 启用独立目录，后续命令沿用同一 tag。短测额外按轮数隔离在 `results/.pilots/<tag>/<轮数>/`，不生成历史复现表。训练时固定 `--gpu`。同目录只允许一个写入队列。
- 每轮验证结束后原子替换 `last.pt`，保留当前模型、Adam、Python/NumPy/PyTorch CPU 与 CUDA 随机状态、逐轮指标和排名、最优权重和早停状态。中途按 Ctrl+C，重跑相同命令将从最后一个完整轮次继续。计划暂停可加 `--pause-at 5`，首次到达该轮且尚未停止时退出队列，继续时去掉此选项。它是绝对轮次。
- 若在回载或输出阶段中断，下次直接使用已完成的训练快照。已有 `evaluation.json` 但没有 `done.json` 时只重做核验。每组的 `native.txt` 和 `console.log` 追加保留重启过程，统计使用断点中的连续历史，避免重复计数。
- 数据、训练脚本、框架、模型、包版本与任务参数有变动时停止复用旧任务。输出损坏或切换实验条件时用新 tag 保留旧现场。只恢复自己生成的可信检查点。GPU 稀疏算子可能存在浮点非确定性，恢复全部状态也不能保证跨环境逐位一致。
- 2026-12-17 的两次预测复用修复仅允许 [run.py](run.py) 列出的两个旧版指纹过渡到当前指定版本。原任务的 job.json 保留训练版本，修复后生成的 evaluation.json 另记 evaluation_worker。其他源码、参数、数据和环境仍须一致。
- `results/` 由仓库规则忽略。迁移或归档时保留整个实验目录。单独的 `best.pt` 缺少优化器与随机状态，不能用于继续训练。

## 2. 与历史结果对齐

两个数据集均使用 seed 0、1、2。每组最大 **100 轮**，`early_stop=10`。依据[最终结果表](../implementation/最终结果表.csv)、[种子命令](../implementation/exp.csv)和[结果总表](../implementation/结果总表.md)。[参考 README](../implementation/README.md)建议 ML-1M 设 50 轮，但历史 BPRMF 取第 100 轮。其余 ML-1M 模型只记录了最优轮，无法从中反推出每组原始上限，因此统一预算。早停仍按框架原规则执行，达到 100 轮上限也不等于已经收敛。

| 运行名 | 实际入口 | 用途 |
|---|---|---|
| BPRMF | BPRMF | 矩阵分解基线 |
| LightGCN | LightGCN | 两层图卷积基线，即 LGCN |
| DCCF_old | DCCF_old，full | 历史完整模型，传播后嵌入正则、指数式 InfoNCE |
| DCCF_old_no_cl | DCCF_old，no_cl | 历史消融，保留意图和增强 |
| DCCF | DCCF，full | 新版，初始嵌入正则、交叉熵式 InfoNCE |
| DCCF_no_cl | DCCF，no_cl | 新版消融，保留意图和增强 |

统一 Adam、学习率 0.001、嵌入维数 32、训练批量 4096、评估批量 256、5 个加载进程、单负例、dropout 和优化器权重衰减为 0。图模型两层。两版 DCCF 均为 128 个意图、sum 聚合、温度 1、对比权重 0.1、意图正则 0.005、嵌入正则 0.000025。no_cl 在模型内部关闭对比项。完整模型跨版本同时涉及两项实现变化，不能把全部差异归于正则。no_cl 跨版本对比更适合观察正则对象的影响。

### 数据与评估

| 数据集 | 用户 | 物品 | 训练 | 验证 | 测试 | 每轮更新 |
|---|---:|---:|---:|---:|---:|---:|
| Grocery_and_Gourmet_Food | 14,681 | 8,713 | 121,892 | 14,681 | 14,681 | 30 |
| MovieLens_1M | 6,034 | 3,125 | 562,308 | 6,034 | 6,034 | 138 |

- 根据本地 CSV 构造实验专用 [BaseReader](../ReChorus/src/helpers/BaseReader.py) 缓存，核对 ID、规模、正例互斥、时间顺序和候选。ML1M 对应 [gen_ml1m.py](../implementation/gen_ml1m.py) 的评分至少 4 分、5-core、按用户留出流程，正例共 574,376 条。历史文档中的 994,338 与生成流程不符。勿混用时间窗口切分的 ML_1MTOPK。
- 每轮遍历全部训练交互，使用原生负采样及候选打乱与还原。训练负例只排除训练正例，留出碰撞仅计数。评测为 1 正例加 99 个固定负例，Grocery 验证及测试分别有 6,336 和 6,363 行含重复负例，保留原始位置。并列时按分数大于等于正例的位置数确定排名。
- 按未舍入的 dev NDCG@20 选模。调用原生 `eval_termination`，保留框架的窗口比较和最优轮距离判定。并列最优时日志 `best` 为首次，实际保存权重 `selected` 为最后一次。原入口评估训练前测试集，训练期间仅做验证，回载后再做最终验证和测试。没有逐轮测试选优。
- 历史主表的 Grocery DCCF seed 0 取 0.5449 / 0.2885。另一份[消融表](../implementation/消融与诊断表.csv)的 0.5446 / 0.2884 属于另一次运行。Grocery 的 @40 只对比 seed 0，三种子历史均值只对比 @20。ML-1M 只有 seed 0 历史值。未提供的历史值保持缺失。

## 3. 分析入口

先看 `report/README.md` 和 `report/averages.csv`。CSV 默认保留未按论文格式舍入的值，原始精度见各组 JSON。仅有 1 个种子时标准差留空。

| 文件（相对 report/） | 分析内容 |
|---|---|
| status.csv、summary.json | 36 组清单、完成数、短测标志和参考表指纹 |
| datasets.csv | 数据规模、密度、度数分位数、冷物品、替代路径、留出正例路径、重复负例和时间并列 |
| runs.csv、averages.csv | 各组初始测试、选模、最终验证与测试、训练成本、推荐覆盖率及三种子均值和样本标准差 |
| reference.csv | 按历史精度将当前值保留四位小数后再比较。replication 为历史复现，version_change 为新版相对历史的变化。delta 为当前减历史，relative_pct 以历史为分母 |
| epochs.csv | 原生训练总损失、各项贡献、训练正负分差、验证四指标、样本和更新次数、显存、耗时 |
| slices.csv | 各轮 dev 和最终 test 的分组指标。按用户度、目标物品度、三跳路径数、路径有无、重复候选、与末次训练交互同时间分组 |
| paired.csv、paired_mean.csv | 六种模型两两同种子、同用户测试差值，正值表示左侧更优。wins、losses、ties 为用户数。先在用户间求均值，再沿种子求均值及样本标准差 |
| effects.csv | 新旧完整模型及 no_cl 的交叉对照。dev 只保留四组共同训练过的轮次，test 用各自选中权重，epoch=0 表示不对齐轮次 |
| user_ranks.csv.gz | 用户及目标物品特征、首轮/选中/末轮验证排名和最终测试排名。数值越小越好，pandas 可直接读取 |

分组与对照表只在有相应数据时生成。报告不把三个种子的同一用户视为三个独立用户。分组差异同时受物品热度、用户活跃度和候选难度影响，不能单独用于因果推断。

### 两个分析例子

**Grocery 在峰值后退化的是哪类用户？** 在 `slices.csv` 选取 dev、field=supported，比较 offset=0 与正偏移轮次。ndcg_delta 为组内 NDCG@20 相对该模型全体验证最优权重的变化，contribution 为该变化乘组内人数占比。同一 field 内各组贡献之和等于总变化。不要跨 field 求和。

```python
import pandas as pd

report = "rechorus_study/results/main/report/"
s = pd.read_csv(report + "slices.csv")
g = s.query("dataset == 'Grocery' and split == 'dev' and field == 'supported'")
print(g.groupby(["model", "group", "offset"]).contribution.agg(["mean", "count"]))
```

早停会改变长程均值中的种子组成，同时查看 count。若要检查任意两个轮次的用户排名转移，可读取每组 `validation.npy`，形状为实跑轮数 × 用户数，行号为 epoch−1，列号为 user_id−1。

**对比学习的收益是否随版本变化？** 在 `effects.csv` 选取 field=all、metric=NDCG@20。cl_new 和 cl_old 分别为同版本 full 减 no_cl，interaction 为前者减后者。version_full、version_no_cl 为各模式新版减旧版。对比同轮 dev 与各自选模后的 test，可以区分相同更新预算的差异与最终选模差异。跨数据集比较训练速度时优先使用 updates、samples 和训练耗时。

## 4. 实现与复核

- [protocol.py](protocol.py) 声明统一参数，[run.py](run.py) 调度任务。[graph.py](graph.py) 使用训练交互矩阵 R 分块计算 R Rᵀ R。留出正例直接查询对应位置。训练边扣除用户度与物品度之和再加 1，去掉必然存在的折返游走。supported 表示至少一条替代路径。
- [worker.py](worker.py) 在独立进程中执行原生 [main.py](../ReChorus/src/main.py)。为类名仍为 DCCF 的旧文件添加进程内别名。仅扩展 [BaseRunner](../ReChorus/src/helpers/BaseRunner.py) 的轮次管理以保存断点、逐轮排名及分项，复用原生 fit、优化器、预测、评测、早停判定、回载与推荐文件输出。验证 @40 使用同一次预测。
- [observer.py](observer.py) 保留原损失的返回值和梯度。当前两版均读取同次计算的 loss_components。历史 36 组中的旧版在无梯度模式下计算排序和两项正则，对比项取总损失余量。ranking、emb、cen、ssl 已加权，按批等权，包含末尾短批。基线仅报告原生 ranking。pair_win 为训练正例严格胜出比例，margin 为正分减负分。DCCF 的 user_norm、item_norm 为传播后向量平均范数，coverage 来自每批实际去重的用户或正例物品数量。
- train_s、dev_s 分别为原生单轮训练及验证段时间，不含落盘、最终测试和初始化，观测本身有开销。peak_mib 记录训练段 PyTorch 峰值分配量。覆盖率、热度、曝光熵和重复位置基于原生候选前 20，不能解读为全库推荐多样性。
- 训练前测试和逐轮验证均独立预测。更新最优权重时，将同轮验证分数写入 last.pt 的 best_dev_scores。回载后逐项核对参数和缓冲区，用选中轮分数复算验证指标并导出，避免 GPU 重复推理改变近似并列的排名。测试集使用回载权重独立预测一次，导出复用该次分数。
- evaluation.json 的 dev_source 为 selected_epoch 时使用选中轮验证分数。旧断点若没有这些分数且恢复后未再更新最优权重，则回载后重新预测验证集，标为 reloaded_model。两条路径都要求逐用户排名与选中轮完全一致。
- [audit.py](audit.py) 复算逐轮指标，核对回载后的验证排名，逐用户检查原生推荐文件中的候选多重集、分数和正例排名。通过后写入带结果指纹的 done.json。[analysis.py](analysis.py) 只汇总核验成功的组。各组目录为 `<数据集>/seed<种子>/<模型>/`，job.json 为配置和输入指纹，evaluation.json 含实际解析参数、设备及指标。
- 在仓库根目录执行 `.venv/bin/python -B rechorus_study/test_study.py` 运行 CPU 自检。实测记录见[核查记录](核查记录.md)。
