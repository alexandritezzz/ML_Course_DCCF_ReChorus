# DCCF 嵌入正则开关

[模型源码](DCCF.py) 由原生入口通过 `--model_name DCCF` 加载。

| 参数 | 正则对象 | 用途 |
|---|---|---|
| `--emb_reg_target initial`（默认） | 用户和物品初始嵌入表的查表结果 | 修正版正则行为 |
| `--emb_reg_target final` | 传播并聚合后的用户和物品向量 | 初版正则行为 |

模型始终用传播后的表示打分。正则项仍按批次计算用户与所有候选物品向量的二范数平方之和，保留重复 ID，系数仍为 2.5e-5。两种模式使用相同的 BPR、原型正则、指数式 InfoNCE、图传播、增强与聚合。

前向传播额外返回候选 ID，避免按打乱后的列位置推断正例。正例去重仍读取 pos_item。loss_components 返回已加权的排序、嵌入、原型和对比四个损失项，loss 仍按原顺序相加。ReChorus 和 Gowalla 共用此模型。

运行命令见 [ReChorus 对照实验](../../../../main_scripts/README.md) 与 [Gowalla 入口](../../../../gowalla_sparse/README.md)。
