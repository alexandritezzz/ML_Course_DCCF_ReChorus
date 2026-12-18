# DCCF_old 嵌入正则开关

[模型源码](DCCF_old.py) 保留类名 DCCF，同时提供原生入口需要的同名别名 DCCF_old。命令行模型名为 `--model_name DCCF_old`。

| 参数 | 正则对象 | 用途 |
|---|---|---|
| `--emb_reg_target initial`（默认） | 初始用户和物品嵌入表的查表结果 | 本阶段单变量对照 |
| `--emb_reg_target final` | 传播并聚合后的用户和物品向量 | 历史旧版行为 |

模型始终用传播后的表示打分。正则项仍按批次计算用户和所有候选物品的二范数平方之和，保留重复 ID，系数仍为 2.5e-5。两种模式使用相同的 BPR、原型正则、指数式 InfoNCE、图传播、增强与聚合。

前向额外返回候选 ID，避免按打乱后的列位置推断正例。正例去重仍读取 pos_item。loss_components 返回已加权的排序、嵌入、原型和对比四项，loss 沿原顺序相加。ReChorus 和 Gowalla 共用此模型，备份文件不参与训练。

正式命令见 [ReChorus 六组入口](../../../../rechorus_study/README.md) 与 [Gowalla 入口](../../../../gowalla_sparse/README.md)。历史六模型运行器为旧模型显式传入 final。新模型文件 DCCF.py 使用交叉熵式 InfoNCE，本开关仅适用于 DCCF_old.py。
