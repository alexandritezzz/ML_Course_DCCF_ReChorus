"""单变量对照的 CPU 自检。不加载实验权重，不执行训练或优化器更新。"""
import argparse
import sys
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from analysis import summarize
from observer import BatchObserver
from protocol import DATASETS, ROOT, SEEDS, SRC, options, read_json
from run import parse_args

sys.path[:0] = [str(ROOT), str(SRC)]
from gowalla_sparse import train
from gowalla_sparse.sparse_model import OfficialBatchDCCF
from models.general.DCCF import DCCF


class InitialTest(unittest.TestCase):
    def test_matrix(self):
        with patch.object(sys, 'argv', ['run.py', 'plan', '--models', 'DCCF']):
            args = parse_args()
        self.assertEqual(args.models, ['DCCF'])
        self.assertEqual(len(list(product(args.datasets, args.seeds, args.models))), 6)
        for dataset, seed in product(DATASETS, SEEDS):
            for suffix in ('', '_no_cl'):
                original = options(dataset, 'DCCF_final' + suffix, seed, '0')
                self.assertEqual((original['model_name'], original['emb_reg_target']), ('DCCF', 'final'))
                self.assertEqual(options(dataset, 'DCCF' + suffix, seed, '0'),
                                 dict(original, emb_reg_target='initial'))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            summarize(root)
            self.assertIn('0 / 36', (root / 'report/README.md').read_text())
            self.assertEqual(read_json(root / 'report/summary.json'),
                             dict(completed=0, complete=False, pilot=None))

    def test_gowalla_plan(self):
        self.assertTrue(issubclass(OfficialBatchDCCF, DCCF))
        for target, flags in [('initial', []), ('final', ['--emb_reg_target', 'final'])]:
            with patch.object(sys, 'argv', ['train.py', '--plan', *flags]):
                args = train.parse_args()
            self.assertEqual((args.model_name, args.emb_reg_target), ('DCCF', target))
            self.assertEqual((args.official_sampling, args.batch_size, args.epoch, args.random_seed),
                             (True, 10240, 150, 0))
            self.assertIn(f'official40-{target}-', args.output.name)

    def test_exponential_info_nce(self):
        # 取不连续的行，独立核对温度、批内分母和两个稳定项。
        corpus = SimpleNamespace(n_users=3, n_items=3, train_clicked_set={1:{1}, 2:{2}})
        args = DCCF.parse_model_args(argparse.ArgumentParser()).parse_args(['--temp', '0.7'])
        args.device = torch.device('cpu')
        model = DCCF(args, corpus)
        a = torch.tensor([[3., 4.], [1., 0.], [0., 2.]], dtype=torch.double)
        b = a.flip(0)
        idx = torch.tensor([0, 2])
        scores = (torch.tensor([[0.8, 1.], [1., 0.8]], dtype=torch.double) / args.temp).exp()
        expected = -(scores.diagonal() / (scores.sum(1) + 1e-8) + 1e-8).log().mean()
        torch.testing.assert_close(model._info_nce(a, b, idx), expected, atol=1e-14, rtol=0)

    def test_only_embedding_target_changes(self):
        torch.manual_seed(2)
        corpus = SimpleNamespace(n_users=4, n_items=6, train_clicked_set={1:{1,2}, 2:{2}, 3:{3}})
        # 同一用户及物品多次出现，正例位于打乱后的第 2 列。
        batch = dict(user_id=torch.tensor([1, 2, 1]), pos_item=torch.tensor([1, 2, 2]),
                     item_id=torch.tensor([[4, 1, 5], [3, 2, 4], [3, 2, 4]]))
        for mode in ('full', 'no_cl', 'no_aug', 'no_intent', 'no_gnn'):
            args = DCCF.parse_model_args(argparse.ArgumentParser()).parse_args(['--ablation', mode])
            self.assertEqual(args.emb_reg_target, 'initial')
            args.device = torch.device('cpu')
            args.emb_reg_target = 'final'
            control = DCCF(args, corpus).double()
            for target in ('initial', 'final'):
                args.emb_reg_target = target
                control.zero_grad(set_to_none=True)
                ref = control(batch)
                ref['prediction'] = ref['prediction'][:, [1, 0, 2]]
                if target == 'initial':
                    # 以 final 为对照，仅替换正则输入，预测和视图不变。
                    ref['u_emb'] = control.user_embedding(batch['user_id'])
                    ref['i_emb'] = control.item_embedding(batch['item_id'])
                expected = control.loss(ref)
                expected.backward()
                for cls in (DCCF, OfficialBatchDCCF):
                    with self.subTest(mode=mode, target=target, cls=cls):
                        model = cls(args, corpus).double()
                        model.load_state_dict(control.state_dict())
                        if cls == DCCF:
                            observer = BatchObserver(model)
                        else:
                            model.batch_components = []
                        out = model(batch)
                        out['prediction'] = out['prediction'][:, [1, 0, 2]]
                        torch.testing.assert_close(out['prediction'], ref['prediction'], atol=0, rtol=0)
                        actual = model.loss(out)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        actual.backward()
                        emb = (observer.batches[0]['emb'] if cls == DCCF
                               else model.batch_components[0][1])
                        reg = args.emb_reg * (ref['u_emb'].norm().square() + ref['i_emb'].norm().square())
                        torch.testing.assert_close(emb, reg, atol=0, rtol=0)
                        tol = 0 if cls == DCCF else 1e-12
                        for p, q in zip(model.parameters(), control.parameters()):
                            torch.testing.assert_close(p.grad, q.grad, atol=tol, rtol=0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
