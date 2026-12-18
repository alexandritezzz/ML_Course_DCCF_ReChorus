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
from protocol import DATASETS, INITIAL, ROOT, SEEDS, SRC, options, read_json
from run import parse_args

sys.path[:0] = [str(ROOT), str(SRC)]
from gowalla_sparse import train
from gowalla_sparse.sparse_model import OfficialBatchOldDCCF
from implementation.DCCF_old import DCCF as Backup
from models.general.DCCF_old import DCCF, DCCF_old


class InitialTest(unittest.TestCase):
    def test_matrix(self):
        with patch.object(sys, 'argv', ['run_initial.py', 'plan']):
            args = parse_args(initial=True)
        self.assertEqual(args.models, [INITIAL])
        self.assertEqual(len(list(product(args.datasets, args.seeds, args.models))), 6)
        for dataset, seed in product(DATASETS, SEEDS):
            original = options(dataset, 'DCCF_old', seed, '0')
            self.assertEqual(original['emb_reg_target'], 'final')
            self.assertEqual(options(dataset, INITIAL, seed, '0'),
                             dict(original, emb_reg_target='initial'))
            self.assertEqual(options(dataset, 'DCCF_old_no_cl', seed, '0')['emb_reg_target'], 'final')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            summarize(root, models=(INITIAL,))
            self.assertIn('0 / 6', (root / 'report/README.md').read_text())
            self.assertFalse(read_json(root / 'report/summary.json')['complete'])

    def test_gowalla_plan(self):
        self.assertIs(DCCF_old, DCCF)
        self.assertTrue(issubclass(OfficialBatchOldDCCF, DCCF))
        for target, flags in [('initial', []), ('final', ['--emb_reg_target', 'final'])]:
            with patch.object(sys, 'argv', ['train_old.py', '--plan', *flags]):
                args = train.parse_args(old=True)
            self.assertEqual((args.model_name, args.emb_reg_target), ('DCCF_old', target))
            self.assertEqual((args.official_sampling, args.batch_size, args.epoch, args.random_seed),
                             (True, 10240, 150, 0))
            self.assertIn(f'old-{target}', args.output.name)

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
            backup = Backup(args, corpus).double()
            for target in ('initial', 'final'):
                args.emb_reg_target = target
                backup.zero_grad(set_to_none=True)
                ref = backup(batch)
                ref['prediction'] = ref['prediction'][:, [1, 0, 2]]
                if target == 'initial':
                    # 手工对照仅替换原版 loss 的两个输入，预测和视图不变。
                    ref['u_emb'] = backup.user_embedding(batch['user_id'])
                    ref['i_emb'] = backup.item_embedding(batch['item_id'])
                expected = backup.loss(ref)
                expected.backward()
                for cls in (DCCF, OfficialBatchOldDCCF):
                    with self.subTest(mode=mode, target=target, cls=cls):
                        model = cls(args, corpus).double()
                        model.load_state_dict(backup.state_dict())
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
                        for p, q in zip(model.parameters(), backup.parameters()):
                            torch.testing.assert_close(p.grad, q.grad, atol=tol, rtol=0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
