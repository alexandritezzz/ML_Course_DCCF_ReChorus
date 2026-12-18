# ReChorus/src/models/general/DCCF_old.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.BaseModel import GeneralModel
from models.general.LightGCN import LightGCNBase


class DCCF(GeneralModel):
    reader = "BaseReader"
    runner = "BaseRunner"
    extra_log_args = ["emb_size", "n_layers", "n_intents", "ssl_reg", "ablation", "agg", "emb_reg_target"]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument("--emb_size", type=int, default=32)
        parser.add_argument("--n_layers", type=int, default=2)
        parser.add_argument("--n_intents", type=int, default=128)
        parser.add_argument("--temp", type=float, default=1.0)
        parser.add_argument("--ssl_reg", type=float, default=0.1)
        parser.add_argument("--cen_reg", type=float, default=0.005)
        parser.add_argument("--emb_reg", type=float, default=2.5e-5)
        parser.add_argument("--emb_reg_target", choices=("initial", "final"), default="initial",
                            help="嵌入正则对象：初始查表向量或历史传播后向量")
        parser.add_argument("--agg", type=str, default="sum", help="sum | mean")
        parser.add_argument(
            "--ablation",
            type=str,
            default="full",
            help="full | no_cl | no_aug | no_intent | no_gnn",
        )
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.n_intents = args.n_intents
        self.temp = args.temp
        self.ssl_reg = args.ssl_reg
        self.cen_reg = args.cen_reg
        self.emb_reg = args.emb_reg
        self.emb_reg_target = getattr(args, "emb_reg_target", "initial")
        self.agg = args.agg

        self.ablation = args.ablation
        self.use_gnn = self.ablation != "no_gnn"
        self.use_intent = self.ablation in ("full", "no_cl", "no_aug")
        self.use_aug = self.ablation in ("full", "no_cl")
        self.use_cl = self.ablation == "full"

        self.user_embedding = nn.Embedding(self.user_num, self.emb_size)
        self.item_embedding = nn.Embedding(self.item_num, self.emb_size)
        self.user_intent = nn.Parameter(torch.empty(self.emb_size, self.n_intents))
        self.item_intent = nn.Parameter(torch.empty(self.emb_size, self.n_intents))
        nn.init.xavier_normal_(self.user_embedding.weight)
        nn.init.xavier_normal_(self.item_embedding.weight)
        nn.init.xavier_normal_(self.user_intent)
        nn.init.xavier_normal_(self.item_intent)

        norm_adj = LightGCNBase.build_adjmat(
            self.user_num, self.item_num, corpus.train_clicked_set
        ).tocoo()
        self.n_nodes = self.user_num + self.item_num
        self.register_buffer(
            "adj_idx", torch.LongTensor(np.vstack([norm_adj.row, norm_adj.col]))
        )
        self.register_buffer("adj_val", torch.from_numpy(norm_adj.data).float())

    def _sparse_adj(self):
        return torch.sparse_coo_tensor(
            self.adj_idx, self.adj_val, (self.n_nodes, self.n_nodes)
        ).coalesce()

    def _adaptive_mask_values(self, node_emb):
        h, t = self.adj_idx[0], self.adj_idx[1]
        head = F.normalize(node_emb[h], dim=1)
        tail = F.normalize(node_emb[t], dim=1)
        alpha = ((head * tail).sum(dim=1) + 1) / 2
        deg = torch.zeros(self.n_nodes, device=alpha.device, dtype=alpha.dtype)
        deg.index_add_(0, h, alpha)
        return alpha / deg[h].clamp(min=1e-8)

    def _prop_with_values(self, values, X):
        adj = torch.sparse_coo_tensor(
            self.adj_idx, values, (self.n_nodes, self.n_nodes)
        ).coalesce()
        return torch.sparse.mm(adj, X)

    def _propagate(self):
        ego = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        all_emb = [ego]
        views = {"gnn": [], "int": [], "gaa": [], "iaa": []}
        adj = self._sparse_adj()
        n_loops = self.n_layers if self.use_gnn else 0
        for _ in range(n_loops):
            gnn_emb = torch.sparse.mm(adj, ego)
            int_emb = gaa_emb = iaa_emb = None
            if self.use_intent:
                u_emb, i_emb = torch.split(ego, [self.user_num, self.item_num], dim=0)
                u_int = (
                    torch.softmax(u_emb @ self.user_intent, dim=1)
                    @ self.user_intent.t()
                )
                i_int = (
                    torch.softmax(i_emb @ self.item_intent, dim=1)
                    @ self.item_intent.t()
                )
                int_emb = torch.cat([u_int, i_int], dim=0)
            if self.use_aug:
                gaa_emb = self._prop_with_values(
                    self._adaptive_mask_values(gnn_emb), ego
                )
                iaa_emb = self._prop_with_values(
                    self._adaptive_mask_values(int_emb), ego
                )

            ego = ego + gnn_emb
            if int_emb is not None:
                ego = ego + int_emb
            if gaa_emb is not None:
                ego = ego + gaa_emb + iaa_emb

            if self.use_cl:
                views["gnn"].append(gnn_emb)
                views["int"].append(int_emb)
                views["gaa"].append(gaa_emb)
                views["iaa"].append(iaa_emb)
            all_emb.append(ego)

        stacked = torch.stack(all_emb, dim=1)
        final = stacked.sum(dim=1) if self.agg == "sum" else stacked.mean(dim=1)
        u_all, i_all = torch.split(final, [self.user_num, self.item_num], dim=0)
        return u_all, i_all, views

    def _info_nce(self, v1, v2, idx):
        v1 = F.normalize(v1[idx], dim=1)
        v2 = F.normalize(v2[idx], dim=1)
        pos_score = torch.exp((v1 * v2).sum(dim=1) / self.temp)
        neg_score = torch.exp(v1 @ v2.t() / self.temp).sum(dim=1)
        return (-torch.log(pos_score / (neg_score + 1e-8) + 1e-8)).mean()

    def forward(self, feed_dict):
        u_all, i_all, views = self._propagate()
        users, items = feed_dict["user_id"], feed_dict["item_id"]
        u_emb = u_all[users]
        i_emb = i_all[items]
        prediction = torch.bmm(i_emb, u_emb.unsqueeze(-1)).squeeze(-1)
        return {
            "prediction": prediction,
            "u_emb": u_emb,
            "i_emb": i_emb,
            "item_id": items,
            "views": views,
            "users": users,
            "pos_items": feed_dict["pos_item"],
        }

    def inference(self, feed_dict):
        return self.forward(feed_dict)

    def loss(self, out_dict):
        mf_loss, emb_loss, cen_loss, cl_loss = self.loss_components(out_dict)
        return mf_loss + emb_loss + cen_loss + cl_loss

    def loss_components(self, out_dict):
        # 两个实验入口记录同一次计算的分项，保持原有运算和加法顺序。
        prediction = out_dict["prediction"]
        pos_score, neg_score = prediction[:, 0], prediction[:, 1:]
        mf_loss = F.softplus(neg_score - pos_score[:, None]).mean()

        if self.emb_reg_target == "initial":
            # 仅切换正则输入，重复 ID 按出现次数计入，物品包括正例和全部负例。
            u_e = self.user_embedding(out_dict["users"])
            i_e = self.item_embedding(out_dict["item_id"])
        else:
            u_e, i_e = out_dict["u_emb"], out_dict["i_emb"]
        emb_loss = self.emb_reg * (u_e.norm(2).pow(2) + i_e.norm(2).pow(2))

        cen_loss = prediction.new_zeros(())
        if self.use_intent:
            cen_loss = self.cen_reg * (
                self.user_intent.norm(2).pow(2) + self.item_intent.norm(2).pow(2)
            )

        cl_loss = 0.0
        if self.use_cl and out_dict["views"]["gnn"]:
            users = torch.unique(out_dict["users"])
            pos_items = torch.unique(out_dict["pos_items"])
            for l in range(len(out_dict["views"]["gnn"])):
                base_u, base_i = torch.split(
                    out_dict["views"]["gnn"][l], [self.user_num, self.item_num], dim=0
                )
                for key in ["int", "gaa", "iaa"]:
                    vu, vi = torch.split(
                        out_dict["views"][key][l], [self.user_num, self.item_num], dim=0
                    )
                    cl_loss = (
                        cl_loss
                        + self._info_nce(base_u, vu, users)
                        + self._info_nce(base_i, vi, pos_items)
                    )
            cl_loss = self.ssl_reg * cl_loss
        else:
            cl_loss = prediction.new_zeros(())
        return mf_loss, emb_loss, cen_loss, cl_loss

    class Dataset(GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            feed_dict = super()._get_feed_dict(index)
            feed_dict["pos_item"] = self.data["item_id"][index]
            return feed_dict


# 原生 main.py 按模块同名类加载，保留旧的 DCCF 类名供已有调用方使用。
DCCF_old = DCCF
