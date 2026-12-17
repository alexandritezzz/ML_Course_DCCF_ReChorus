"""同权重小图核查与同批次短训。仅输出对照结果，不写入原实验目录。"""

import argparse
import copy
import gc
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

from sample_solution.main import BaseReader, CourseRunner, DATASETS, DCCF, parse_args, utils
from implementation.DCCF import DCCF as Implementation
from DCCF.model import DCCF as Reference


class Adapter(Implementation):
    def forward(self, feed_dict):
        # CourseRunner 的原始正例键为 positive，评测时正例始终在首列。
        positive = feed_dict.get('positive', feed_dict['item_id'][:, 0])
        return super().forward(dict(feed_dict, pos_item=positive))


class FrozenEdges(Adapter):
    """仅用于小图诊断，保留边权值并切断其梯度。"""

    def _prop_with_values(self, values, X):
        return super()._prop_with_values(values.detach(), X)


def port_name(model):
    return 'implementation' if isinstance(model, Adapter) else 'sample_solution'


def build_pair(args, corpus):
    args.agg, args.ablation = 'sum', 'full'
    sample = DCCF(args, corpus)
    impl = Adapter(args, corpus)
    missing, extra = impl.load_state_dict(sample.state_dict(), strict=False)
    assert set(missing) == {'adj_idx', 'adj_val'} and not extra
    assert torch.equal(impl.adj_idx, sample.indices)
    torch.testing.assert_close(impl.adj_val, sample.norm)
    return sample, impl


def small_graph():
    torch.manual_seed(1)
    args = parse_args(['--emb_size', '8', '--n_intents', '4'])
    args.embed_size = args.emb_size
    corpus = SimpleNamespace(n_users=4, n_items=6,
                             train_clicked_set={1: {1, 2}, 2: {2, 3}, 3: {4}})
    sample, impl = build_pair(args, corpus)
    row, col = sample.indices.tolist()
    ref = Reference(dict(n_users=4, n_items=6, all_h_list=row, all_t_list=col,
                         plain_adj=sp.coo_matrix((10, 10))), args).cuda()
    ref.load_state_dict(sample.state_dict())
    users, pos, neg = [1, 1, 2, 3], [1, 2, 2, 4], [3, 4, 1, 2]
    feed = dict(user_id=torch.tensor(users, device='cuda'), positive=torch.tensor(pos, device='cuda'),
                item_id=torch.tensor([pos, neg], device='cuda').T, phase='train')
    parts = ref(users, pos, neg)
    scores = ref.predict(users).gather(1, feed['item_id']).detach()
    total = sum(parts)
    total.backward()
    print('reference', 'loss', total.item(), 'emb', parts[1].item())
    # 逐项替换训练逻辑，检查两处差异是否足以解释梯度偏差。
    frozen = FrozenEdges(args, corpus)
    frozen.load_state_dict(impl.state_dict())
    for model, raw in ((sample, False), (impl, False), (impl, True), (frozen, True)):
        model.cuda().zero_grad(set_to_none=True)
        out = model(feed)
        label = port_name(model)
        if raw:
            # 这两个字段只供 loss 的嵌入正则项使用，不改变候选分数和对比视图。
            out['u_emb'] = model.user_embedding(feed['user_id'])
            out['i_emb'] = model.item_embedding(feed['item_id'])
            label += '+raw_emb'
        if isinstance(model, FrozenEdges):
            label += '+frozen_edges'
        loss = model.loss(out)
        emb = out['emb'] if 'emb' in out else model.emb_reg * (
            out['u_emb'].norm().square() + out['i_emb'].norm().square())
        loss.backward()
        grad_diff = max((param.grad - model.get_parameter(name).grad).abs().max().item()
                        for name, param in ref.named_parameters())
        print(label, 'loss', loss.item(), 'emb', emb.item(),
              'max_score_diff', (scores - out['prediction']).abs().max().item(),
              'max_grad_diff', grad_diff)


def train(model, args, corpus, epochs):
    # 重置采样和候选置换随机序列，两版共用初始参数及相同的训练三元组。
    utils.init_seed(args.random_seed)
    runner = CourseRunner(args)
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    model.to(args.device)
    data = {p: model.Dataset(model, corpus, p) for p in ('train', 'dev', 'test')}
    best = -np.inf
    for epoch in range(1, epochs + 1):
        loss = runner.fit(data['train'], epoch)
        dev = runner.evaluate(data['dev'], [20], ['HR', 'NDCG'])['NDCG@20']
        print(args.dataset, port_name(model), epoch, 'loss', loss, 'dev', dev, flush=True)
        if dev >= best:
            best, best_epoch = dev, epoch
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    metrics = runner.evaluate(data['test'], [20, 40], ['HR', 'NDCG'])
    print('best', best_epoch, 'test', metrics, 'peak MiB',
          round(torch.cuda.max_memory_allocated() / 2**20), flush=True)
    model.optimizer = None
    model.cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=5, help='0 仅核查小图')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dataset', choices=DATASETS)
    options = parser.parse_args()
    if options.epochs < 0:
        parser.error('--epochs 应为非负整数')
    if not torch.cuda.is_available():
        parser.error('仓库 DCCF/model.py 依赖 CUDA，请在 GPU 环境运行')
    small_graph()
    if options.epochs > 0:
        for dataset in ([options.dataset] if options.dataset else DATASETS):
            args = parse_args(['--dataset', dataset, '--random_seed', str(options.seed)])
            args.log_file = 'compare.txt'  # BaseRunner 解析文件名，此处不启用文件日志。
            utils.init_seed(args.random_seed)
            corpus = BaseReader(args)
            for model in build_pair(args, corpus):
                train(model, args, corpus, options.epochs)


if __name__ == '__main__':
    main()
