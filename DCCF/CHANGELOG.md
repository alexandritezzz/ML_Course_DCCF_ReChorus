# 变更记录

## 2026-12-09 · 移除对 `torch_sparse` 的依赖（`model.py`）

### 背景

运行环境为 `Python 3.10 + torch 2.14.0+cu132 + CUDA 13.2（RTX 4060 Ti, 8 GB）`。
执行 `python DCCF_PyTorch.py --dataset gowalla` 时报错：

```
File "/home/alexandrite/DCCF/model.py", line 3, in <module>
    import torch_sparse
ModuleNotFoundError: No module named 'torch_sparse'
```

### 原因

PyG 官方索引 `https://data.pyg.org/whl/torch-2.14.0+cu132.html` 中**只提供 `pyg_lib`**，
不再提供 `torch_sparse` / `torch_scatter` 的预编译 wheel（新版本 PyG 已弃用这两个扩展包）；
源码编译在 gcc 15.2 + CUDA 13.2 下不可行。项目实际只用到其 4 个 API，故改为原生 `torch.sparse`。

### 改动内容

| 原实现 | 现实现 |
| --- | --- |
| `torch_sparse.SparseTensor(row, col, value, sparse_sizes=n).cuda()` | `_to_sparse(indices, values, shape)` |
| `SparseTensor(...).sum(dim=1)` | `_spmm_row_sum(indices, values, height, width)` → `torch.sparse.sum(..., dim=1).to_dense()` |
| `torch_sparse.spmm(idx, val, m, n, x)` | `_spmm(idx, val, height, width, x)` → `torch.sparse.mm(coo.coalesce(), x)` |
| `torch_sparse.spspmm(D, A)` 两次（`_cal_sparse_adj`） | 直接消去：`D` 为对角阵，`G = D·A·D` 等价于按行/列缩放非零值 |

`_cal_sparse_adj()` 的数学推导：

```
A_values = 1,  D = diag(rowsum(A) ** -0.5)
G = D · A · D
  ⇒ G_values = D[h] * A_values * D[t],  G_indices = A_indices
```

与 `_adaptive_mask()` 中原有的行缩放写法一致，仅多了左侧的列缩放。

### 关键坑：稀疏值必须 detach

`torch.sparse.mm` 的 backward 会对**稀疏值**求导，从而物化一个 `(N, N)` 稠密梯度矩阵：

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 43.66 GiB.
```

（gowalla：`N = 108261`，`N² × 4 Byte ≈ 43.66 GiB`）

原 `torch_sparse.spmm` 是不对邻接权重求导的，因此在 `_to_sparse()` 中对 `values` 调用 `.detach()`，
以保持与原实现一致的梯度语义（梯度只经由稠密输入 `x` 回传）。

### 验证

1. **数值等价性**：合成二部图，与 scipy 参考实现 `D^-1/2 · A · D^-1/2 · X` 比对，
   最大绝对误差 `1.19e-07`，相对误差 `6.9e-08`（float32 精度级）。
2. **端到端**：`python DCCF_PyTorch.py --dataset gowalla --epoch 1`，40/40 batch 全跑通：

```
Epoch 0 [22.2s + 5.3s]: train==[10.86425=0.34166 + 0.00506 + 0.44785 + 10.06968]
                        test-recall=[0.1263, 0.1832], test-ndcg=[0.0737, 0.0885]
```

约 2.3 it/s，显存占用 < 3 GB。

### 运行提示

- `torch_sparse` 相关告警 `Sparse invariant checks are implicitly disabled` 为无害提示，
  如需消除可调用 `torch.sparse.check_sparse_tensor_invariants.disable()`。
- 8 GB 显存建议加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 降低碎片化风险。

---

