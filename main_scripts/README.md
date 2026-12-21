# ReChorus 对比实验

从仓库根目录运行 [run.py](run.py)。Grocery 和 ML1M 分别使用 seed 0、1、2 运行。默认共 36 组，包含两个基线和 [DCCF](../ReChorus/src/models/general/DCCF.md) 的四种配置。训练需要一张 CUDA GPU，默认使用 GPU 0。每组使用独立的 Python 进程，按种子、数据集和配置串行执行。

| `--models` 运行名 | `--model_name` | `--emb_reg_target` | `--ablation` |
|---|---|---|---|
| BPRMF | BPRMF | — | — |
| LightGCN | LightGCN | — | — |
| DCCF | DCCF | initial | full |
| DCCF_no_cl | DCCF | initial | no_cl |
| DCCF_final | DCCF | final | full |
| DCCF_final_no_cl | DCCF | final | no_cl |

```bash
# 查看计划。仅运行对初始嵌入施加正则的完整模型时，第二条命令会执行六组实验
python -B main_scripts/run.py plan
python -B main_scripts/run.py all --models DCCF --gpu 0

# 运行全部组合，自动跳过同一批次已核验的组
python -B main_scripts/run.py all --gpu 0
```

输出写入 `main_scripts/results/regularization/<tag>/`，默认 tag 为 `main`。环境配置与数据获取方法见 [项目 README](../README.md)。

## 1. 运行与恢复

```bash
# 仅查看正式实验矩阵和参数，或单独准备两套数据
python -B main_scripts/run.py plan
python -B main_scripts/run.py prepare --tag replay

# 按数据集、模型或种子分块。省略某个筛选项会选中该维度的全部取值
python -B main_scripts/run.py train --tag replay --datasets Grocery --seeds 0
python -B main_scripts/run.py train --tag replay --models BPRMF LightGCN
python -B main_scripts/run.py train --tag replay --models DCCF_final DCCF_final_no_cl
python -B main_scripts/run.py train --tag replay --models DCCF DCCF_no_cl

# 训练期间可查看进度。队列结束后可单独汇总已有结果
python -B main_scripts/run.py status --tag replay
python -B main_scripts/run.py report --tag replay

# 独立试跑，仅验证入口，不参与正式复现
python -B main_scripts/run.py all --pilot 1 --tag smoke --datasets Grocery --seeds 0
```

- `all` 串联准备、训练、核验和汇总。执行带筛选条件的 `all` 时，只训练选中的组；报告则覆盖同一目录下所有已验收的组。仅运行 DCCF 时，完成后会显示 6/36。先分块运行，再执行无筛选的 `all`，即可补齐缺口。检查 `report/summary.json` 的 `complete`、`pilot` 和 `report/status.csv`，避免误用部分结果。
- `--tag run2` 启用独立目录，后续命令沿用同一 tag。短测结果还会按轮数隔离，存放在 `results/regularization/.pilots/<tag>/<轮数>/`。训练时固定使用 `--gpu` 指定的 GPU。同目录只允许一个写入队列。
- 每轮验证结束后，以原子方式替换 `last.pt`，保留当前模型、Adam、Python/NumPy/PyTorch CPU 与 CUDA 随机状态、逐轮指标和排名、最优权重和早停状态。若中途按 Ctrl+C 中断，重新运行相同命令即可从最后一个完整轮次继续。如需按计划暂停，可添加 `--pause-at 5`；首次到达该轮且尚未停止时，程序会退出队列，继续运行时需去掉此选项。该参数表示绝对轮次。
- 若在回载或输出阶段中断，下次会直接使用已完成的训练快照。已有 `evaluation.json` 但没有 `done.json` 时，只重做核验。每组的 `native.txt` 和 `console.log` 会追加记录重启过程，统计时使用断点中连续的历史记录，避免重复计数。
- 当数据、训练脚本、框架、模型、包版本或任务参数发生变动时，应停止复用旧任务。输出损坏或需要切换实验条件时，请使用新 tag，并保留旧现场。只恢复自己生成的可信检查点。GPU 稀疏算子可能存在浮点非确定性，即使恢复全部状态，也不能保证跨环境逐位一致。
- `results/` 由仓库规则忽略。迁移或归档时，请保留整个实验目录。单独的 `best.pt` 缺少优化器与随机状态，不能用于继续训练。

## 2. 训练与评估口径

两个数据集均使用 seed 0、1、2。每组最大 **100 轮**，早停耐心为 10。

所有实验统一使用 Adam，学习率为 0.001，嵌入维数为 32，训练批量为 4096，评估批量为 256，加载进程数为 5，采用单负例，dropout 和优化器权重衰减均为 0。图模型均使用两层。DCCF 的四组实验均使用 128 个意图、sum 聚合、温度 1、对比权重 0.1、意图正则 0.005、嵌入正则 0.000025。no_cl 在模型内部关闭对比项。固定消融设置后，两组仅切换正则对象。

### 数据与评估

| 数据集 | 用户 | 物品 | 训练 | 验证 | 测试 | 每轮更新 |
|---|---:|---:|---:|---:|---:|---:|
| Grocery_and_Gourmet_Food | 14,681 | 8,713 | 121,892 | 14,681 | 14,681 | 30 |
| MovieLens_1M | 6,034 | 3,125 | 562,308 | 6,034 | 6,034 | 138 |

- 根据本地 CSV 构造实验专用 [BaseReader](../ReChorus/src/helpers/BaseReader.py) 缓存，并核对 ID、数据规模、正例互斥性、时间顺序和候选集。ML1M 采用 [gen_ml1m.py](../ReChorus/data/MovieLens_1M/gen_ml1m.py) 中的处理流程：保留评分至少为 4 分的交互，进行 5-core 过滤，并按用户留出，正例共 574,376 条。时间窗口切分的 ML_1MTOPK 属于另一数据协议。
- 每轮遍历全部训练交互，采用原生负采样，并沿用候选打乱与还原流程。训练负例只排除训练正例，留出碰撞仅计数。评测时，每个正例搭配 99 个固定负例；Grocery 的验证集和测试集分别有 6,336 和 6,363 行包含重复负例，并保留候选的原始位置。并列时按分数大于等于正例的位置数确定排名。
- 按未舍入的 dev NDCG@20 选模。调用原生 `eval_termination`，沿用框架的窗口比较与最优轮次距离判定逻辑。出现并列最优时，日志中的 `best` 记录首次达到最优的轮次，实际保存权重对应的 `selected` 则记录最后一次。原入口会在训练前评估测试集，训练期间仅做验证，回载后再进行最终验证和测试，不会根据逐轮测试结果选优。

## 3. 分析入口

先看 `report/README.md` 和 `report/averages.csv`。CSV 默认保留未按论文格式舍入的数值，原始精度见各组 JSON。仅有 1 个种子时标准差留空。

| 文件（相对 report/） | 分析内容 |
|---|---|
| status.csv、summary.json | 36 组清单、完成数、完整标志和短测轮数 |
| datasets.csv | 数据规模、密度、度数分位数、冷物品、替代路径、留出正例路径、重复负例和时间并列 |
| runs.csv、averages.csv | 各组初始测试、选模、最终验证与测试、训练成本、推荐覆盖率及三个种子的均值和样本标准差 |
| epochs.csv | 原生训练总损失、各项贡献、训练正负分差、验证四指标、样本和更新次数、显存、耗时 |
| slices.csv | 各轮 dev 和最终 test 的分组指标。按用户度、目标物品度、三跳路径数、路径有无、重复候选、与末次训练交互同时间分组 |
| paired.csv、paired_mean.csv | 六种配置在相同种子、相同用户上的两两测试差值，正值表示左侧更优。wins、losses、ties 为用户数。先对用户求均值，再对种子求均值及样本标准差 |
| effects.csv | 两种正则对象下 full 及 no_cl 的交叉对照。dev 仅保留四组共同经历的训练轮次，test 使用各组选中的权重，epoch=0 表示不对齐轮次 |
| user_ranks.csv.gz | 用户及目标物品特征、首轮、选中轮次和末轮的验证排名及最终测试排名。数值越小越好，pandas 可直接读取 |

分组与对照表只在有相应数据时生成。报告不把三个种子的同一用户视为三个独立用户。分组差异同时受物品热度、用户活跃度和候选难度影响，不能单独用于因果推断。

### 两个分析例子

**Grocery 在峰值后退化的是哪类用户？** 在 `slices.csv` 中选取 dev、field=supported，比较 offset=0 与正偏移轮次。ndcg_delta 表示组内 NDCG@20 与该模型在全体验证集上选出的最优权重所对应数值之差，contribution 为该差值乘以组内人数占比。同一 field 内各组贡献之和等于总变化。不要跨 field 求和。

```python
import pandas as pd

report = "main_scripts/results/regularization/main/report/"
s = pd.read_csv(report + "slices.csv")
g = s.query("dataset == 'Grocery' and split == 'dev' and field == 'supported'")
print(g.groupby(["model", "group", "offset"]).contribution.agg(["mean", "count"]))
```

早停会改变长程均值所包含的种子，因此还需同时查看 count。若要检查任意两个轮次的用户排名转移，可读取每组 `validation.npy`，形状为实际运行轮数 × 用户数，行号为 epoch−1，列号为 user_id−1。

**对比学习的收益是否随正则对象变化？** 在 `effects.csv` 中选取 field=all、metric=NDCG@20。cl_initial 和 cl_final 分别表示在同一正则对象下 full 减去 no_cl 的差值，interaction 为前者减后者。reg_full、reg_no_cl 分别表示在对应模式下 initial 减去 final 的差值。对比同轮 dev 与各自选模后的 test，可以区分相同更新预算下的差异与最终选模差异。跨数据集比较训练速度时，优先使用 updates、samples 和训练耗时。

## 4. 实现与复核

- [protocol.py](protocol.py) 声明统一参数，[run.py](run.py) 调度任务。[graph.py](graph.py) 使用训练交互矩阵 R 分块计算 R Rᵀ R。留出正例直接查询对应位置。对于训练边，扣除用户度与物品度之和后再加 1，以去掉必然存在的折返游走。supported 表示至少存在一条替代路径。
- [worker.py](worker.py) 在独立进程中执行原生 [main.py](../ReChorus/src/main.py)。仅扩展 [BaseRunner](../ReChorus/src/helpers/BaseRunner.py) 的轮次管理功能，以保存断点、逐轮排名及分项，复用原生 fit、优化器、预测、评测、早停判定、回载与推荐文件输出。验证 @40 使用同一次预测。
- [observer.py](observer.py) 保留原损失的返回值和梯度。DCCF 读取同一次计算得到的 loss_components。ranking、emb、cen、ssl 已加权，按批次等权汇总，包含末尾短批。基线仅报告原生 ranking。pair_win 为训练正例严格胜出的比例，margin 为正分减负分。DCCF 的 user_norm、item_norm 为传播后向量的平均范数，coverage 来自每批实际去重的用户或正例物品数量。
- train_s、dev_s 分别表示原生单轮训练与验证阶段的耗时，不包括落盘、最终测试和初始化；观测本身也会产生开销。peak_mib 记录训练阶段 PyTorch 的峰值分配量。覆盖率、热度、曝光熵和重复位置均基于原生候选的前 20 项计算，不能解读为全库推荐多样性。
- 训练前测试和逐轮验证均分别独立预测。更新最优权重时，将同轮验证分数写入 last.pt 的 best_dev_scores。回载后逐项核对参数和缓冲区，使用选中轮次的分数复算并导出验证指标，避免 GPU 重复推理改变近似并列结果的排名。测试集使用回载权重独立预测一次，导出时复用该次分数。
- `evaluation.json` 的 dev_source 记录的是 selected_epoch。断点必须包含选中轮次的验证分数，回载后的逐用户排名须与选中轮次完全一致。
- [audit.py](audit.py) 复算逐轮指标，核对回载后的验证排名，逐用户检查原生推荐文件中的候选多重集、分数和正例排名。核验通过后，写入带结果指纹的 done.json。[analysis.py](analysis.py) 只汇总核验成功的组。各组目录为 `<数据集>/seed<种子>/<模型>/`，job.json 保存配置和输入指纹，evaluation.json 包含实际解析参数、设备及指标。
- 在仓库根目录执行 `python -B main_scripts/test_study.py` 运行 CPU 自检。用 `python -B main_scripts/test_initial.py` 复核正则切换和 Gowalla 稀疏反向。
