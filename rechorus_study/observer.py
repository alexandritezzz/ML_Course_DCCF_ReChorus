"""只观察原生 forward / loss 的结果，不替换训练目标，也不增加随机采样。"""
import numpy as np
import torch
from torch.nn import functional as F


class BatchObserver:
    def __init__(self, model):
        self.model = model
        self.batches = []
        self.parts = None
        # 新版能直接给出四项损失。捕获同一次计算，避免重复构建 InfoNCE 大矩阵。
        if hasattr(model, 'loss_components'):
            components = model.loss_components

            def capture(output):
                parts = components(output)
                self.parts = [value.detach() for value in parts]
                return parts

            model.loss_components = capture
        original_loss = model.loss

        def observe(output):
            loss = original_loss(output)
            self.record(output, loss.detach())
            return loss

        model.loss = observe

    @torch.no_grad()
    def record(self, output, loss):
        # BaseRunner 已将预测还原为正例在前。item embedding 仍按打乱顺序，只取整体范数。
        pred = output['prediction']
        margin = pred[:, 0] - pred[:, 1]
        values = dict(pair_win=(margin > 0).float().mean(), margin=margin.mean(),
                      pos_score=pred[:, 0].mean(), neg_score=pred[:, 1].mean())
        if 'views' in output:
            model = self.model
            if self.parts is not None:
                ranking, emb, cen, ssl = self.parts
            else:
                # 旧版没有分项接口。按旧公式复算前三项，余量为已加权的 CL。
                ranking = F.softplus(-margin).mean()
                emb = model.emb_reg * (output['u_emb'].norm().square() + output['i_emb'].norm().square())
                cen = model.cen_reg * (model.user_intent.norm().square() + model.item_intent.norm().square())
                ssl = loss - (ranking + emb + cen) if model.use_cl else loss.new_zeros(())
            values.update(ranking=ranking, emb=emb, cen=cen, ssl=ssl,
                          user_norm=output['u_emb'].norm(dim=-1).mean(),
                          item_norm=output['i_emb'].norm(dim=-1).mean(),
                          distinct_users=loss.new_tensor(output['users'].unique().numel()),
                          distinct_items=loss.new_tensor(output['pos_items'].unique().numel()))
        else:
            values['ranking'] = loss
        self.batches.append(values)

    def finish(self, dataset, loss):
        # 与 BaseRunner 的 epoch loss 一致，末尾短批与其他批等权。
        keys = list(self.batches[0])
        matrix = torch.stack([torch.stack(list(row.values())) for row in self.batches])
        stats = dict(zip(keys, matrix.double().mean(0).cpu().tolist()))
        stats['batches'] = len(self.batches)
        self.batches.clear()
        if 'distinct_items' in stats:
            stats['item_coverage'] = stats['distinct_items'] / (self.model.item_num - 1)
            stats['user_coverage'] = stats['distinct_users'] / (self.model.user_num - 1)
        # 原生训练只排除 train 正例。观察留出碰撞，不利用它干预负采样。
        uid = np.asarray(dataset.data['user_id']) - 1
        neg = dataset.data['neg_items'][:, 0]
        for phase in ('dev', 'test'):
            pos = dataset.corpus.data_df[phase].item_id.to_numpy()
            stats[f'neg_equal_{phase}'] = int(np.sum(neg == pos[uid]))
        parts = sum(stats.get(name, 0.) for name in ('ranking', 'emb', 'cen', 'ssl'))
        if not np.isfinite(list(stats.values())).all() or not np.isclose(loss, parts, atol=1e-5):
            raise ValueError('损失分项与原生损失不符或出现非有限值')
        return stats
