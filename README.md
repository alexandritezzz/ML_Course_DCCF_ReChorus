# DCCF 复现与嵌入正则对照

本项目用 ReChorus 复现 DCCF，并比较对传播后向量和初始查表嵌入施加正则时的效果。原论文为 Xubin Ren 等人的 *Disentangled Contrastive Collaborative Filtering*（SIGIR 2023）。[论文](https://arxiv.org/abs/2305.02759) · [DCCF 上游实现](DCCF/README.md) · [ReChorus 框架](ReChorus/README.md)

## 报告实验索引

| 报告内容 | 运行与统计入口 |
|---|---|
| Grocery、MovieLens-1M 主表 | [课程实验调度](main_scripts/README.md) |
| Gowalla 全物品排序对照 | [Gowalla 稀疏训练](gowalla_sparse/README.md) |
| 配对差、验证曲线、损失与覆盖率 | [读取结果](#读取结果) |
| 初版消融、批大小短测、移植阶段检查 | [补充实验](#补充实验) |

报告实现章节的 `DCCF_old.py` 对应现行统一模型的 `--emb_reg_target final`。修正版使用 `--emb_reg_target initial`。两项实验均加载同一份模型源码。[DCCF 正则开关](ReChorus/src/models/general/DCCF.md)

## 环境

使用 Linux 或 WSL，课程实验的调度锁依赖 `fcntl`。参考环境为 Python 3.10、PyTorch 2.14.0+cu132。先按驱动版本安装支持 Python 3.10 的 PyTorch 构建，可在官方页面选用对应版本。正式训练需要 CUDA GPU，计划和 CPU 自检可以使用 CPU 构建。[PyTorch 安装指南](https://pytorch.org/get-started/locally/) · [历代版本安装命令](https://pytorch.org/get-started/previous-versions/)

在新建的 Python 3.10 环境中先更新 pip，再安装对应的 PyTorch。随后从仓库根目录执行以下命令。正式训练前确认最后一项为 `True`。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## 数据

按需要准备对应实验的数据。Git 忽略下载数据、缓存和训练产物。

| 数据集 | 获取方式与落盘位置 | 检查 |
|---|---|---|
| Grocery | 从 [ReChorus 的 Grocery 切分](https://github.com/THUwangcy/ReChorus/tree/42ac0c6f2486556f42631380db9d00ad3ecf894b/data/Grocery_and_Gourmet_Food) 取得 `train.csv`、`dev.csv`、`test.csv`，放入 `ReChorus/data/Grocery_and_Gourmet_Food/`。保留候选顺序及重复位置 | 训练 121,892 行，验证、测试各 14,681 行 |
| MovieLens-1M | 用 [生成脚本](ReChorus/data/MovieLens_1M/gen_ml1m.py) 处理 [GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)。自动下载需要 `curl`，也可先将 `ml-1m.zip` 放在 `ReChorus/data/MovieLens_1M/` | 训练 562,308 行，验证、测试各 6,034 行 |
| Gowalla | 从 [DCCF 官方切分](https://github.com/HKUDS/DCCF/tree/c9bcac4fee2e15d1a02a1396470b3ec29b5177d1/data/gowalla) 取得 `train_index.pkl`、`test_index.pkl`，放入 `DCCF/data/gowalla/`。参考环境的 SciPy 1.7.3 用这对索引重建矩阵 | 训练交互 1,172,425 条，测试用户 38,234 名 |

若 GroupLens 下载失败，可从镜像取得 `ratings.dat`，放到 `ReChorus/data/MovieLens_1M/ml-1m/ratings.dat`。脚本会直接使用该文件。[Python for Data Analysis 数据镜像](https://github.com/pydata/pydata-book/tree/3rd-edition/datasets/movielens)

在脚本目录生成 MovieLens-1M，再从仓库根目录检查两套课程数据。

```bash
(cd ReChorus/data/MovieLens_1M && python -B gen_ml1m.py)
python -B main_scripts/run.py prepare --tag paper
```

仅准备 Grocery 时为第二条命令加 `--datasets Grocery`，仅准备 MovieLens-1M 时加 `--datasets ML1M`。MovieLens 使用评分至少 4、迭代 5-core、按用户时间留出和固定 99 个负例。时间窗口切分的 `ML_1MTOPK` 属于另一数据协议。

## 快速自检

以下命令可在下载数据前运行。空目录报告应显示 0/36，完整计划应显示 36 组。

```bash
python -B main_scripts/test_study.py
python -B main_scripts/test_initial.py
python -B main_scripts/run.py report --tag empty
python -B main_scripts/run.py plan
python -B gowalla_sparse/train.py --plan
```

## 正式运行

### Grocery 和 MovieLens-1M

```bash
python -B main_scripts/run.py all --tag paper --gpu 0
python -B main_scripts/run.py status --tag paper
python -B main_scripts/run.py report --tag paper
```

`all` 执行准备、训练、核验和汇总。中断后用相同命令续跑。更换数据、环境或源码后使用新 tag。默认两套数据 × 六个配置 × 三个种子（0、1、2），共 36 组。加 `--models DCCF` 可只运行修正版完整模型的六组。

| 报告配置 | `--models` 运行名 | 正则对象 | 对比学习 |
|---|---|---|---|
| 基线 | `BPRMF`、`LightGCN` | — | — |
| 初版 full / w/o CL | `DCCF_final`、`DCCF_final_no_cl` | 传播后向量 | 开 / 关 |
| 修正版 full / w/o CL | `DCCF`、`DCCF_no_cl` | 初始嵌入 | 开 / 关 |

每组最多 100 轮，早停耐心为 10，按验证 NDCG@20 选模。固定候选含 1 个正例和 99 个负例。

### Gowalla

```bash
python -B gowalla_sparse/train.py --emb_reg_target final --gpu 0
python -B gowalla_sparse/train.py --emb_reg_target initial --gpu 0
```

两次均使用官方切分与采样，种子 0，150 轮，每轮 40 批，每批 10,240 个三元组。输出目录为 `gowalla_sparse/results/gowalla-official40-<final或initial>-150-seed0/`。程序从头训练，重跑用 `--output` 指定新目录。报告中的论文指标取自原论文表 2。[论文表 2](https://arxiv.org/pdf/2305.02759#page=7)

## 读取结果

课程实验查看 `main_scripts/results/regularization/paper/report/`。完整主表要求 `summary.json` 中 `completed=36`、`complete=true`、`pilot=null`。从 `averages.csv` 读取测试 HR、NDCG 的 @20、@40 均值和样本标准差，用 `runs.csv` 核对各个种子的选中轮次和测试指标。

Gowalla 查看每份 `metrics.json` 的 `history[-1].full_test`，取第 150 轮的 Recall@20/40、NDCG@20/40。全物品评估屏蔽训练交互，再按用户平均。`sampled_test` 为固定候选评估，论文对照使用 `full_test`。

| 报告讨论 | 用本次运行生成统计 |
|---|---|
| 测试 NDCG@20 配对差 | 在 `runs.csv` 按数据集、种子配对。分别计算修正版 full 减初版 full、初版 full 减初版 w/o CL、修正版 full 减修正版 w/o CL。先逐种子作差，再求均值和样本标准差，最后舍入 |
| 验证曲线 | 在 `epochs.csv` 按数据集、配置和轮次汇总验证 NDCG@20。保留每组的三个种子共同记录的轮次，横轴截到该数据集修正版 full 三个种子的共同末轮 |
| 同轮损失及覆盖率 | 在 `epochs.csv` 按轮次和更新数核对 `ranking`、验证 NDCG@20、`item_coverage`。`item_coverage` 是批内不同正例物品占物品总数的比例，报告值对批次取平均 |

## 补充实验

从仓库根目录执行以下 Bash 命令。原生入口支持独立配置，每次用新的输出目录。

```bash
run_grocery_variant() {
    local out="main_scripts/results/extra/$1"
    shift
    mkdir -p "$(dirname "$out")" && mkdir "$out" || return 1
    python -B ReChorus/src/main.py --model_name DCCF --emb_reg_target final \
        --path ReChorus/data --dataset Grocery_and_Gourmet_Food --random_seed 0 \
        --gpu 0 --topk 20,40 --metric NDCG,HR --main_metric NDCG@20 \
        --log_file "$out/train.txt" --model_path "$out/model.pt" \
        --save_final_results 0 "$@"
}

run_grocery_variant full      --epoch 100 --batch_size 4096
run_grocery_variant graph     --epoch 100 --batch_size 4096 --ablation no_intent
run_grocery_variant no_cl     --epoch 100 --batch_size 4096 --ablation no_cl
run_grocery_variant one_layer --epoch 100 --batch_size 4096 --n_layers 1
run_grocery_variant no_cen    --epoch 100 --batch_size 4096 --cen_reg 0
run_grocery_variant mean      --epoch 100 --batch_size 4096 --agg mean

run_grocery_variant batch4096 --epoch 5 --batch_size 4096
run_grocery_variant batch8192 --epoch 5 --batch_size 8192
```

- 初版消融读取各组 `train.txt` 的 `Test After Training`，并以同批 full 为参照比较 HR@20、NDCG@20。`no_intent` 同时关闭意图、图增强和对比学习，保留图卷积。
- 批大小短测从两份日志读取 `Epoch 5` 的 dev NDCG@20。
- 分阶段检查使用上面的函数，另取运行名，指定 `--batch_size 4096 --early_stop 0`。令 `--ablation` 依次为 `no_gnn`、`no_intent`、`no_aug`、`no_cl`、`full`。前四组分别跑 2、5、5、5 轮，full 分别跑 3、30、60 轮。要读取指定轮次的测试值可加 `--test_epoch 1`，仍按验证集选模。
- 官方实现的单轮检查可独立执行 `(cd DCCF && python -B DCCF_PyTorch.py --dataset gowalla --epoch 1 --seed 2022)`。

补充命令使用现行模型重做检查，修正版 w/o CL 也由统一实现运行。早期逐版源码与独立的交叉熵式 InfoNCE 对照实现已退出交付范围，原始开发轨迹和跨实现梯度比较无法重做。浮点运算及稀疏 GPU 算子可能带来数值差异。
