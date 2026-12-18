"""在 Gowalla 上使用 ReChorus DCCF 和稀疏反向。"""

import argparse
import gc
import json
import logging
import pickle
import sys
from itertools import chain
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'ReChorus' / 'src')]

from helpers.BaseRunner import BaseRunner
from DCCF.utility.batch_test import test_one_batch as score_topk
from DCCF.utility.load_data import Data as OfficialGowalla
from utils import utils
from gowalla_sparse.sparse_model import GowallaDCCF, OfficialBatchDCCF, OfficialBatchOldDCCF

OFFICIAL_BATCH_SIZE = 10_240
OFFICIAL_BATCHES = 40


def parse_args(old=False):
    parser = argparse.ArgumentParser(description='Gowalla 旧版 DCCF 正则对照，固定官方采样。' if old else __doc__)
    parser.add_argument('--plan', action='store_true', help='仅显示运行参数，不需要 GPU，不写入文件')
    if old:
        parser.add_argument('--emb_reg_target', choices=('initial', 'final'), default='initial',
                            help='初始嵌入正则或历史传播后正则')
    parser.add_argument('--epoch', type=int, default=150)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--random-seed', type=int, default=0)
    parser.add_argument('--batch-size', type=int, help='逐交互训练默认 4096')
    parser.add_argument('--eval-every', type=int, default=5,
                        help='每隔多少轮做全物品评估，默认 5，首末轮始终评估')
    parser.add_argument('--eval-batch-size', type=int, default=2048, help='评估批大小，默认 2048')
    parser.add_argument('--official-sampling', action='store_true', default=old,
                        help='使用官方均匀用户采样，每轮 40 批，每批 10240 个三元组')
    parser.add_argument('--num-workers', type=int, default=5)
    parser.add_argument('--data', type=Path, default=ROOT / 'DCCF' / 'data' / 'gowalla')
    parser.add_argument('--output', type=Path)
    options = parser.parse_args()
    if options.batch_size is None:
        options.batch_size = OFFICIAL_BATCH_SIZE if options.official_sampling else 4096
    if options.official_sampling and options.batch_size != OFFICIAL_BATCH_SIZE:
        parser.error('--official-sampling 的批大小必须为 10240。')
    if min(options.epoch, options.batch_size, options.eval_every, options.eval_batch_size) < 1:
        parser.error('轮数、训练和评估批大小、评估间隔必须为正。')
    if options.num_workers < 0:
        parser.error('worker 数必须非负。')
    if options.gpu < 0 or (not options.plan and options.gpu >= torch.cuda.device_count()):
        parser.error('指定的 CUDA GPU 不可用。')

    defaults = argparse.ArgumentParser(add_help=False)
    BaseRunner.parse_runner_args(defaults)
    model = OfficialBatchOldDCCF if old else GowallaDCCF
    model.parse_model_args(defaults)
    args = defaults.parse_args([], namespace=options)
    args.dataset = 'gowalla'
    args.model_name = 'DCCF_old' if old else 'DCCF'
    args.device = torch.device('cuda', args.gpu)
    args.topk = '20,40'
    args.main_metric = 'NDCG@20'
    args.early_stop = 0
    args.buffer = 0
    args.train = 1
    if args.output is None:
        name = 'gowalla-official40' if args.official_sampling else 'gowalla'
        if old:
            name += f'-old-{args.emb_reg_target}'
        args.output = HERE / 'results' / f'{name}-{args.epoch}-seed{args.random_seed}'
    args.output = args.output.resolve()
    args.log_file = str(args.output / 'train.log')
    args.model_path = str(args.output / 'final.pt')
    return args


def read_gowalla(data_path):
    data = {}
    for split in ('train', 'test'):
        with (data_path / f'{split}_index.pkl').open('rb') as source:
            users, items = np.asarray(pickle.load(source), dtype=np.int64)
        # ReChorus 将 0 留作填充位，负采样从 1 开始。
        data[split] = pd.DataFrame({'user_id': users + 1, 'item_id': items + 1})
    return build_corpus(
        data,
        1 + max(int(split.user_id.max()) for split in data.values()),
        1 + max(int(split.item_id.max()) for split in data.values()),
    )


def build_corpus(data, n_users, n_items):
    train = data['train']
    return SimpleNamespace(
        data_df=data,
        n_users=n_users,
        n_items=n_items,
        train_clicked_set=train.groupby('user_id', sort=False).item_id.agg(set).to_dict(),
    )


def read_official_gowalla(args):
    path = args.data.resolve()
    sampler = OfficialGowalla(SimpleNamespace(
        data_path=str(path.parent) + '/', dataset=path.name,
        batch_size=args.batch_size, n_batch=OFFICIAL_BATCHES, train_num=10_000, sample_num=40,
    ))
    data = {}
    for split, interactions in (('train', sampler.train_items), ('test', sampler.test_set)):
        users = np.repeat(list(interactions), [len(items) for items in interactions.values()])
        items = np.fromiter(chain.from_iterable(interactions.values()), dtype=np.int64)
        data[split] = pd.DataFrame({'user_id': users + 1, 'item_id': items + 1})
    corpus = build_corpus(data, sampler.n_users + 1, sampler.n_items + 1)
    return sampler, corpus


def fit_official(model, sampler, epoch):
    model.train()
    sample_count = sampler.uniform_sample()
    if sample_count != sampler.n_batch * sampler.batch_size:
        raise ValueError(f'官方采样返回了 {sample_count} 个三元组。')
    losses = []
    for index in tqdm(range(sampler.n_batch), desc=f'Epoch {epoch}', leave=False):
        # 训练图和 ReChorus 测试集的 ID 均右移一位。
        users, pos, neg = (
            torch.as_tensor(ids, dtype=torch.long, device=model.device) + 1
            for ids in sampler.mini_batch(index)
        )
        batch = dict(user_id=users, item_id=torch.stack((pos, neg), dim=1), pos_item=pos)
        model.optimizer.zero_grad()
        loss = model.loss(model(batch))
        loss.backward()
        model.optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


@torch.no_grad()
def evaluate_full(model, train_items, test_set, batch_size):
    # 用户与正例保留语料中的 1 起始 ID。去掉填充物品后，评分列号比物品 ID 小 1。
    was_training = model.training
    model.eval()
    try:
        users, items, _ = model._propagate()
        items = items[1:]
        test_users = list(test_set)
        ks = [20, 40]
        totals = {'recall': np.zeros(len(ks)), 'ndcg': np.zeros(len(ks))}
        for start in range(0, len(test_users), batch_size):
            batch = test_users[start:start + batch_size]
            scores = users[batch] @ items.T
            rows, cols = [], []
            for row, uid in enumerate(batch):
                seen = train_items[uid]
                rows.extend([row] * len(seen))
                cols.extend(seen)
            scores[rows, torch.as_tensor(cols, device=scores.device) - 1] = -torch.inf
            top = scores.topk(max(ks)).indices.cpu() + 1
            # 官方评估器返回批内用户指标之和，最后按全部测试用户取平均。
            result = score_topk((top, [test_set[uid] for uid in batch]), ks)
            for key in totals:
                totals[key] += result[key]
        return {f'{label}@{k}': float(value / len(test_users))
                for key, label in (('recall', 'Recall'), ('ndcg', 'NDCG'))
                for k, value in zip(ks, totals[key])}
    finally:
        model.train(was_training)


def write_metrics(output, result):
    staging = output / 'metrics.tmp'
    staging.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    staging.replace(output / 'metrics.json')


@torch.no_grad()
def evaluate(model, runner, corpus):
    # 沿用 implementation 的固定 1 正 99 负测试协议。
    positives = pd.concat(corpus.data_df.values()).groupby('user_id', sort=False)
    positives = positives.item_id.agg(set).to_dict()
    test = corpus.data_df['test']
    items = np.arange(1, corpus.n_items)
    test['neg_items'] = sample(test.user_id, items, positives, seed=0)
    dataset = model.Dataset(model, corpus, 'test')
    dataset.prepare()
    scores = runner.evaluate(dataset, runner.topk, runner.metrics)
    return {metric: float(value) for metric, value in scores.items()}


def sample(users, items, positives, seed):
    """沿用原 prepare_movielens.sample 的抽样顺序，避免依赖已移走的预处理脚本。"""
    rng = np.random.RandomState(seed)
    rows = rng.choice(items, (len(users), 99))
    for uid, row in zip(users, rows):
        seen = positives[uid].copy()
        for j, item in enumerate(row):
            while item in seen:
                item = rng.choice(items)
            row[j] = item
            seen.add(item)
    return rows.tolist()


def main(old=False):
    args = parse_args(old)
    if args.plan:
        print(json.dumps(vars(args), default=str, ensure_ascii=False, indent=2))
        return
    sampler = None
    if args.official_sampling:
        sampler, corpus = read_official_gowalla(args)
        n_batches = OFFICIAL_BATCHES
        n_samples = n_batches * args.batch_size
    else:
        corpus = read_gowalla(args.data)
        n_samples = len(corpus.data_df['train'])
        n_batches = (n_samples + args.batch_size - 1) // args.batch_size
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(message)s',
        handlers=[logging.FileHandler(args.log_file, encoding='utf-8'), logging.StreamHandler()],
    )
    torch.cuda.set_device(args.device)
    utils.init_seed(args.random_seed)
    gpu = torch.cuda.get_device_name(args.device)
    config = dict(vars(args), device=str(args.device), torch=str(torch.__version__),
                  cuda=torch.version.cuda, gpu_name=gpu, id_offset=1,
                  batches_per_epoch=n_batches, samples_per_epoch=n_samples,
                  train_count=len(corpus.data_df['train']), test_count=len(corpus.data_df['test']))
    (args.output / 'config.json').write_text(
        json.dumps(config, default=str, ensure_ascii=False, indent=2) + '\n', encoding='utf-8',
    )
    logging.info('Gowalla on %s, train=%d, test=%d, samples/epoch=%d, batches/epoch=%d, output=%s',
                 gpu, config['train_count'], config['test_count'], n_samples, n_batches, args.output)

    runner = BaseRunner(args)
    if sampler is None:
        model = GowallaDCCF(args, corpus).to(args.device)
        dataset = model.Dataset(model, corpus, 'train')
        dataset.prepare()
    else:
        model_class = OfficialBatchOldDCCF if old else OfficialBatchDCCF
        model = model_class(args, corpus).to(args.device)
        model.optimizer = runner._build_optimizer(model)

    test_set = corpus.data_df['test'].groupby('user_id', sort=False).item_id.agg(list).to_dict()
    result = dict(epoch=0, training_seconds=0., history=[])
    for epoch in range(1, args.epoch + 1):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        epoch_start = perf_counter()
        model.batch_components = []
        loss = (runner.fit(dataset, epoch=epoch) if sampler is None
                else fit_official(model, sampler, epoch))
        components = torch.stack(model.batch_components).mean(0).tolist()
        model.batch_components = None
        if not np.isfinite(loss):
            raise FloatingPointError(f'Epoch {epoch}: loss={loss}')
        row = dict(epoch=epoch, loss=loss, train_seconds=perf_counter() - epoch_start,
                   train_peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        row.update(zip(('bpr', 'emb', 'cen', 'ssl'), components))
        logging.info('Epoch %d/%d loss=%.6f bpr=%.6f emb=%.6f cen=%.6f ssl=%.6f '
                     'time=%.2fs peak=%.0f MiB', epoch, args.epoch, loss, *components,
                     row['train_seconds'], row['train_peak_mib'])

        if epoch == args.epoch:
            checkpoint_path = Path(args.model_path)
            staging = checkpoint_path.with_suffix('.tmp')
            torch.save(model.state_dict(), staging)
            staging.replace(checkpoint_path)
            logging.info('Saved final checkpoint to %s', checkpoint_path)

        if epoch == 1 or epoch == args.epoch or epoch % args.eval_every == 0:
            row['full_test'] = evaluate_full(model, corpus.train_clicked_set, test_set,
                                             args.eval_batch_size)
            logging.info('Epoch %d/%d Full test %s', epoch, args.epoch, row['full_test'])
        result['epoch'] = epoch
        result['training_seconds'] += row['train_seconds']
        result['history'].append(row)
        write_metrics(args.output, result)

    result['sampled_test'] = evaluate(model, runner, corpus)
    write_metrics(args.output, result)
    logging.info('Sampled test %s', utils.format_metric(result['sampled_test']))


if __name__ == '__main__':
    main()
