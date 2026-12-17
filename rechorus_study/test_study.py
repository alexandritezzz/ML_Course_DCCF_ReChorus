"""CPU 自检。无需训练大图或访问既有输出。"""
import argparse
import copy
import sys
import unittest
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from analysis import aggregate, paired_rows, reference_rows, slice_rows, version_effects
from audit import values
from graph import graph_features
from observer import BatchObserver
from protocol import DATASETS, METRICS, MODELS, SEEDS, SRC, options

sys.path.insert(0, str(SRC))
from helpers.BaseRunner import BaseRunner
from helpers.BaseReader import BaseReader
from main import parse_global_args
from models.general import BPRMF, DCCF, DCCF_old, LightGCN


class StudyTest(unittest.TestCase):
    def test_native_parser(self):
        classes = {'BPRMF': BPRMF.BPRMF, 'DCCF': DCCF.DCCF,
                   'DCCF_old': DCCF_old.DCCF, 'LightGCN': LightGCN.LightGCN}
        matrix = list(product(DATASETS, MODELS, SEEDS))
        self.assertEqual(len(matrix), 36)
        for ds, name, seed in matrix:
            opts = options(ds, name, seed, '0')
            model = classes[opts.pop('model_name')]
            parser = parse_global_args(argparse.ArgumentParser())
            BaseReader.parse_data_args(parser)
            BaseRunner.parse_runner_args(parser)
            model.parse_model_args(parser)
            args = parser.parse_args([s for k, v in opts.items() for s in ('--' + k, str(v))])
            self.assertEqual((args.epoch, args.early_stop, args.random_seed), (100, 10, seed))
            self.assertEqual((args.num_neg, args.test_all, args.main_metric), (1, 0, 'NDCG@20'))
            self.assertEqual(getattr(args, 'ablation', None), MODELS[name][1])

    def test_graph(self):
        # 前两个用户构成四环，第三个仅连物品 2。最后一个物品只有留出交互。
        train = pd.DataFrame(dict(user_id=[1, 1, 2, 2, 3], item_id=[1, 2, 1, 2, 2]))
        _, _, alt, paths = graph_features(train, {'dev': np.array([3, 3, 1])}, (3, 3), block=2)
        np.testing.assert_array_equal(alt, [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(paths['dev'], [0, 0, 2])

    def test_rank_and_groups(self):
        predictions = np.zeros((3, 100))
        predictions[:, 0] = 1
        predictions[1, :21] = 1
        predictions[2, :40] = 1
        native = BaseRunner.evaluate_method(predictions, [20, 40], ['HR', 'NDCG'])
        ranks = np.array([1, 21, 40], dtype=np.uint8)
        for k, array in values(ranks).items():
            self.assertAlmostEqual(native[k], array.mean())
        frame = pd.DataFrame(dict(paths=[0, 1, 5], user_degree=[1, 6, 3], item_degree=[0, 2, 8],
                                  duplicate_slots=[0, 1, 0], time=[2]*3, last_train_time=[1]*3))
        dev = np.stack([ranks, np.array([3, 4, 5])])
        rows = pd.DataFrame(slice_rows({}, 'dev', frame, dev, 2))
        first = rows[rows.epoch == 1]
        for _, group in first.groupby('field'):
            self.assertEqual(group.users.sum(), 3)
            self.assertAlmostEqual(group.contribution.sum(), native['NDCG@20'] -
                                   values(dev[1])['NDCG@20'].mean())
        pair = next(paired_rows('Grocery', 0, {'DCCF': ranks, 'BPRMF': dev[1]}, frame))
        self.assertEqual((pair['wins'], pair['losses'], pair['ties']), (0, 2, 1))

    def test_reference_scope(self):
        runs = [dict(dataset='Grocery', model='DCCF_old', seed=s, best=4,
                     **{k: s / 10 for k in METRICS}) for s in SEEDS]
        average = list(aggregate(runs, ['dataset', 'model'], [*METRICS, 'best']))
        self.assertAlmostEqual(average[0]['HR@20_std'], 0.1)
        refs = list(reference_rows(runs, average))
        self.assertEqual(len(refs), 10)  # 4 + 2 + 2 个单种子指标，2 个均值
        self.assertTrue(all(r['metric'].endswith('@20') or r['seed'] == '0' for r in refs))
        self.assertEqual(refs[0]['reference'], 0.5449)

    def test_matching_epochs(self):
        # 只有首轮共同可比。测试权重允许各自选轮，差中之差为 (0.4−0.3)−(0.2−0.15)。
        rows = []
        for name, epoch, score in [('DCCF', 1, .4), ('DCCF_no_cl', 2, .3),
                                  ('DCCF_old', 5, .2), ('DCCF_old_no_cl', 6, .15)]:
            for split, step in [('dev', 1), ('test', epoch)]:
                rows.append(dict(dataset='Grocery', seed=0, model=name, split=split, epoch=step,
                                 field='all', group='all', users=5, **{m: score for m in METRICS}))
        rows.append(dict(rows[0], epoch=2))
        effects = list(version_effects(rows))
        self.assertEqual(len(effects), 8)
        for effect in effects:
            self.assertEqual(effect['epoch'], int(effect['split'] == 'dev'))
            self.assertAlmostEqual(effect['interaction'], .05)

    def test_observation_keeps_gradients(self):
        torch.manual_seed(0)
        corpus = SimpleNamespace(n_users=4, n_items=5, train_clicked_set={1:{1, 2}, 2:{2}, 3:{3}})
        batch = dict(user_id=torch.tensor([1, 2, 1]), item_id=torch.tensor([[1, 3], [2, 4], [2, 4]]),
                     pos_item=torch.tensor([1, 2, 2]))
        for cls, mode in product([DCCF.DCCF, DCCF_old.DCCF], ['full', 'no_cl']):
            args = cls.parse_model_args(argparse.ArgumentParser()).parse_args(['--ablation', mode])
            args.device = torch.device('cpu')
            control = cls(args, corpus)
            monitored = copy.deepcopy(control)
            observer = BatchObserver(monitored)
            raw = control.loss(control(batch))
            actual = monitored.loss(monitored(batch))
            self.assertEqual(raw.item(), actual.item())
            raw.backward()
            actual.backward()
            for a, b in zip(control.parameters(), monitored.parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
            parts = observer.batches[0]
            total = sum(parts[k] for k in ['ranking', 'emb', 'cen', 'ssl'])
            torch.testing.assert_close(total, actual.detach())


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
