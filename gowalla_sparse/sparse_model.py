"""两版 ReChorus DCCF 共用非零边反向和大批量对比损失重算。"""

import torch
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from models.general.DCCF import DCCF
from models.general.DCCF_old import DCCF as OldDCCF


class SparsePropagation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, indices, values, embeddings):
        n_nodes = embeddings.shape[0]
        adjacency = torch.sparse_coo_tensor(indices, values, (n_nodes, n_nodes)).coalesce()
        ctx.save_for_backward(indices, adjacency, embeddings)
        return torch.sparse.mm(adjacency, embeddings)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        indices, adjacency, embeddings = ctx.saved_tensors
        rows, cols = indices
        grad_values = embeddings.new_empty(rows.numel())
        # 只在已有边上计算 (dL/dY) @ X.T，分块限制临时张量的大小。
        edge_chunk = 262_144
        for start in range(0, rows.numel(), edge_chunk):
            edges = slice(start, start + edge_chunk)
            grad_values[edges] = (
                grad_output[rows[edges]] * embeddings[cols[edges]]
            ).sum(dim=1)
        grad_embeddings = torch.sparse.mm(
            adjacency.transpose(0, 1).coalesce(), grad_output.contiguous()
        )
        return None, grad_values, grad_embeddings


class SparseMixin:
    batch_components = None

    def loss_components(self, out_dict):
        parts = super().loss_components(out_dict)
        if self.batch_components is not None:
            # 两种训练循环共用此处，只保留标量，轮末一次性同步到 CPU。
            self.batch_components.append(torch.stack([part.detach() for part in parts]))
        return parts

    def _adaptive_mask_values(self, node_emb):
        if torch.is_grad_enabled() and node_emb.requires_grad:
            # 反向时重算边权，避免在两层传播间长期持有边端点张量。
            return checkpoint(
                super()._adaptive_mask_values, node_emb,
                use_reentrant=False, preserve_rng_state=False,
            )
        return super()._adaptive_mask_values(node_emb)

    def _prop_with_values(self, values, X):
        if torch.is_grad_enabled() and values.requires_grad:
            return SparsePropagation.apply(self.adj_idx, values, X)
        return super()._prop_with_values(values, X)


class OfficialBatchMixin:
    def _info_nce(self, v1, v2, idx):
        # 10,240 个样本时，各视图的成对分数在反向时逐个重算。
        return checkpoint(
            super()._info_nce, v1, v2, idx,
            use_reentrant=False, preserve_rng_state=False,
        )


class GowallaDCCF(SparseMixin, DCCF):
    pass


class OfficialBatchDCCF(OfficialBatchMixin, GowallaDCCF):
    pass


class OfficialBatchOldDCCF(OfficialBatchMixin, SparseMixin, OldDCCF):
    """沿用旧版指数式 InfoNCE，正则对象由模型参数指定。"""
