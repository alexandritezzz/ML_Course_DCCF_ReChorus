"""CPU 自检。无需训练大图或访问既有输出。"""
import argparse
import copy
import sys
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from analysis import aggregate, paired_rows, regularization_effects, slice_rows
from audit import values
from graph import graph_features
from observer import BatchObserver
from protocol import DATASETS, METRICS, MODELS, SEEDS, SRC, options, write_json
from run import check_existing, specification
from worker import StudyRunner

sys.path.insert(0, str(SRC))
from helpers.BaseRunner import BaseRunner
from helpers.BaseReader import BaseReader
from main import parse_global_args
from models.general import BPRMF, DCCF, LightGCN


class StudyTest(unittest.TestCase):
    class Dataset:
        def __init__(self, phase):
            self.phase = phase

        def __len__(self):
            return 1

    def test_final_export_reuses_scores(self):
        dev, test = self.Dataset('dev'), self.Dataset('test')
        runner = StudyRunner.__new__(StudyRunner)
        runner.finalized = False
        runner.final_scores = {}
        runner.observations = {}
        # 模拟原生顺序。最终 dev 在第 20、21 名并列，test 仅第 20 名命中。
        predictions = [np.zeros((1, 100), dtype=np.float32) for _ in range(5)]
        for scores, rank in zip(predictions, (1, 2, 3, 21, 20)):
            scores[0, :rank] = 1
        with TemporaryDirectory() as directory, patch.object(
                BaseRunner, 'predict', side_effect=predictions) as predict:
            runner.folder = Path(directory)
            for dataset in (test, dev, dev):
                runner.evaluate(dataset, [20], ['HR'])
            self.assertFalse(runner.final_scores)
            runner.finalized = True
            self.assertEqual(runner.evaluate(dev, [20], ['HR'])['HR@20'], 0)
            self.assertEqual(runner.evaluate(test, [20], ['HR'])['HR@20'], 1)
            for dataset, scores in zip((dev, test), predictions[-2:]):
                self.assertIs(runner.predict(dataset), scores)
                np.testing.assert_array_equal(runner.ranks, np.load(runner.folder / f'{dataset.phase}_ranks.npy'))
            self.assertEqual(predict.call_count, 5)

    def test_selected_scores_after_reload(self):
        dev, test = self.Dataset('dev'), self.Dataset('test')
        runner = StudyRunner.__new__(StudyRunner)
        runner.finalized = False
        runner.final_scores = {}
        # 同一正例在选中轮排 51，末轮和再次推理时可能排 52。
        selected = np.arange(100, dtype=np.float32).reshape(1, -1)
        selected[0, 0] = 49.5
        later = selected.copy()
        later[0, 0] = 49
        weights = {'weight': torch.tensor([1.])}
        model = SimpleNamespace(load_model=lambda: None, state_dict=lambda: weights)
        with patch.object(BaseRunner, 'predict', side_effect=[selected, later, later]) as predict:
            runner.predict(dev)
            scores, expected = runner.dev_scores.copy(), runner.ranks.copy()
            runner.predict(dev)
            with self.assertRaisesRegex(ValueError, '回载权重'):
                runner.reload_best(model, dev, {'weight': torch.tensor([2.])}, scores, expected)
            with self.assertRaisesRegex(ValueError, '验证分数'):
                runner.reload_best(model, dev, weights, later, expected)
            self.assertFalse(runner.finalized)
            runner.reload_best(model, dev, weights, scores, expected)
            self.assertIs(runner.predict(dev), scores)
            self.assertEqual(runner.ranks[0], 51)
            self.assertIs(runner.predict(test), later)
            self.assertIs(runner.predict(dev), scores)
            self.assertEqual(predict.call_count, 3)

        # 当前任务的断点必须含选中轮验证分数。
        with self.assertRaisesRegex(ValueError, '验证分数'):
            runner.reload_best(model, dev, weights, None, expected)

    def test_resume_requires_matching_job(self):
        args = SimpleNamespace(gpu='0', pilot=None)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / 'input' / DATASETS['Grocery']
            inputs.mkdir(parents=True)
            write_json(inputs / 'ready.json', {})
            folder = root / 'Grocery/seed0/DCCF'
            folder.mkdir(parents=True)
            job = specification(args, inputs, 'Grocery', 'DCCF', 0)
            write_json(folder / 'job.json', job)
            check_existing(root, args)
            for key, field in [('sources', 'worker.py'), ('sources', 'DCCF.py'),
                               ('options', 'emb_reg_target')]:
                changed = copy.deepcopy(job)
                changed[key][field] = 'changed'
                write_json(folder / 'job.json', changed)
                with self.assertRaisesRegex(ValueError, '--tag'):
                    check_existing(root, args)

    def test_native_parser(self):
        classes = {'BPRMF': BPRMF.BPRMF, 'DCCF': DCCF.DCCF,
                   'LightGCN': LightGCN.LightGCN}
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
            self.assertEqual(getattr(args, 'emb_reg_target', None), MODELS[name][2])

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

    def test_run_statistics(self):
        runs = [dict(dataset='Grocery', model='DCCF_final', seed=s, best=4,
                     **{k: s / 10 for k in METRICS}) for s in SEEDS]
        average, = aggregate(runs, ['dataset', 'model'], [*METRICS, 'best'])
        self.assertEqual(average['n'], 3)
        self.assertAlmostEqual(average['HR@20'], 0.1)
        self.assertAlmostEqual(average['HR@20_std'], 0.1)
        single, = aggregate(runs[:1], ['dataset', 'model'], METRICS)
        self.assertTrue(np.isnan(single['HR@20_std']))

        features = pd.DataFrame(dict(paths=[0], user_degree=[1], item_degree=[1],
                                     duplicate_slots=[0], time=[2], last_train_time=[1]))
        pairs = []
        for seed, initial, final in [(0, 1, 21), (1, 1, 21), (2, 21, 1)]:
            ranks = {'DCCF_final': np.array([final]), 'DCCF': np.array([initial])}
            pairs.extend(row for row in paired_rows('Grocery', seed, ranks, features)
                         if row['field'] == 'all' and row['metric'] == 'HR@20')
        self.assertEqual([(p['left'], p['right'], p['delta']) for p in pairs],
                         [('DCCF', 'DCCF_final', delta) for delta in (1, 1, -1)])
        paired, = aggregate(pairs, ['dataset', 'left', 'right', 'field', 'group', 'metric'], ['delta'])
        self.assertAlmostEqual(paired['delta'], 1 / 3)
        self.assertAlmostEqual(paired['delta_std'], 2 / np.sqrt(3))

    def test_matching_epochs(self):
        # 只有首轮共同可比。测试权重允许各自选轮，差中之差为 (0.4−0.3)−(0.2−0.15)。
        rows = []
        for name, epoch, score in [('DCCF', 1, .4), ('DCCF_no_cl', 2, .3),
                                  ('DCCF_final', 5, .2), ('DCCF_final_no_cl', 6, .15)]:
            for split, step in [('dev', 1), ('test', epoch)]:
                rows.append(dict(dataset='Grocery', seed=0, model=name, split=split, epoch=step,
                                 field='all', group='all', users=5, **{m: score for m in METRICS}))
        rows.append(dict(rows[0], epoch=2))
        effects = list(regularization_effects(rows))
        self.assertEqual(len(effects), 8)
        for effect in effects:
            self.assertEqual(effect['epoch'], int(effect['split'] == 'dev'))
            self.assertAlmostEqual(effect['interaction'], .05)

    def test_observation_keeps_gradients(self):
        torch.manual_seed(0)
        corpus = SimpleNamespace(n_users=4, n_items=5, train_clicked_set={1:{1, 2}, 2:{2}, 3:{3}})
        batch = dict(user_id=torch.tensor([1, 2, 1]), item_id=torch.tensor([[1, 3], [2, 4], [2, 4]]),
                     pos_item=torch.tensor([1, 2, 2]))
        cls = DCCF.DCCF
        for target, mode in product(['initial', 'final'], ['full', 'no_cl']):
            args = cls.parse_model_args(argparse.ArgumentParser()).parse_args(['--ablation', mode, '--emb_reg_target', target])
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
