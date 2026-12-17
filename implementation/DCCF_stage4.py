# ReChorus/src/models/general/DCCF.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.BaseModel import GeneralModel
from models.general.LightGCN import LightGCNBase


class DCCF_stage4(GeneralModel):
	reader = 'BaseReader'
	runner = 'BaseRunner'
	extra_log_args = ['emb_size', 'n_layers', 'n_intents', 'ssl_reg']

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=32)
		parser.add_argument('--n_layers', type=int, default=2)
		parser.add_argument('--n_intents', type=int, default=128)
		parser.add_argument('--temp', type=float, default=1.0)
		parser.add_argument('--ssl_reg', type=float, default=0.1)
		parser.add_argument('--cen_reg', type=float, default=0.005)
		parser.add_argument('--emb_reg', type=float, default=2.5e-5)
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

		self.user_embedding = nn.Embedding(self.user_num, self.emb_size)
		self.item_embedding = nn.Embedding(self.item_num, self.emb_size)
		self.user_intent = nn.Parameter(torch.empty(self.emb_size, self.n_intents))
		self.item_intent = nn.Parameter(torch.empty(self.emb_size, self.n_intents))
		nn.init.xavier_normal_(self.user_embedding.weight)
		nn.init.xavier_normal_(self.item_embedding.weight)
		nn.init.xavier_normal_(self.user_intent)
		nn.init.xavier_normal_(self.item_intent)

		norm_adj = LightGCNBase.build_adjmat(
			self.user_num, self.item_num, corpus.train_clicked_set).tocoo()
		self.n_nodes = self.user_num + self.item_num
		self.register_buffer('adj_idx', torch.LongTensor(np.vstack([norm_adj.row, norm_adj.col])))
		self.register_buffer('adj_val', torch.from_numpy(norm_adj.data).float())

	def _sparse_adj(self):
		return torch.sparse_coo_tensor(
			self.adj_idx, self.adj_val, (self.n_nodes, self.n_nodes)).coalesce()

	# ===== 阶段4 新增：对应官方 _adaptive_mask =====
	def _adaptive_mask_values(self, node_emb):
		h, t = self.adj_idx[0], self.adj_idx[1]
		head = F.normalize(node_emb[h], dim=1)
		tail = F.normalize(node_emb[t], dim=1)
		alpha = ((head * tail).sum(dim=1) + 1) / 2                    # cos -> (0,1)
		deg = torch.zeros(self.n_nodes, device=alpha.device, dtype=alpha.dtype)
		deg.index_add_(0, h, alpha)                                    # 行求和 = 度
		return alpha / deg[h].clamp(min=1e-8)                          # D^-1 A 行归一化

	def _prop_with_values(self, values, X):
		adj = torch.sparse_coo_tensor(
			self.adj_idx, values, (self.n_nodes, self.n_nodes)).coalesce()
		return torch.sparse.mm(adj, X)
	# =============================================

	def _propagate(self):
		ego = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
		all_emb = [ego]
		adj = self._sparse_adj()
		for _ in range(self.n_layers):
			gnn_emb = torch.sparse.mm(adj, ego)

			u_emb, i_emb = torch.split(ego, [self.user_num, self.item_num], dim=0)
			u_int = torch.softmax(u_emb @ self.user_intent, dim=1) @ self.user_intent.t()
			i_int = torch.softmax(i_emb @ self.item_intent, dim=1) @ self.item_intent.t()
			int_emb = torch.cat([u_int, i_int], dim=0)

			# ===== 阶段4 新增：两条自适应增强边 =====
			gaa_emb = self._prop_with_values(self._adaptive_mask_values(gnn_emb), ego)
			iaa_emb = self._prop_with_values(self._adaptive_mask_values(int_emb), ego)
			# ====================================

			ego = ego + gnn_emb + int_emb + gaa_emb + iaa_emb          # 官方五项相加
			all_emb.append(ego)
		final = torch.stack(all_emb, dim=1).sum(dim=1)
		return torch.split(final, [self.user_num, self.item_num], dim=0)

	def forward(self, feed_dict):
		u_all, i_all = self._propagate()
		users, items = feed_dict['user_id'], feed_dict['item_id']
		u_emb = u_all[users]
		i_emb = i_all[items]
		prediction = torch.bmm(i_emb, u_emb.unsqueeze(-1)).squeeze(-1)
		return {'prediction': prediction, 'u_emb': u_emb, 'i_emb': i_emb}

	def inference(self, feed_dict):
		return self.forward(feed_dict)

	def loss(self, out_dict):
		prediction = out_dict['prediction']
		pos_score, neg_score = prediction[:, 0], prediction[:, 1:]
		mf_loss = F.softplus(neg_score - pos_score[:, None]).mean()
		u_e, i_e = out_dict['u_emb'], out_dict['i_emb']
		emb_loss = self.emb_reg * (u_e.norm(2).pow(2) + i_e.norm(2).pow(2))
		cen_loss = self.cen_reg * (self.user_intent.norm(2).pow(2) + self.item_intent.norm(2).pow(2))
		return mf_loss + emb_loss + cen_loss