"""在独立进程内适配 ReChorus main.py。训练批次、损失、指标和早停判定沿用框架。"""
import gc
import logging
import os
import random
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import torch

from observer import BatchObserver
from protocol import SRC, atomic, check, digest, read_json, write_json

sys.path.insert(0, str(SRC))
from helpers import BaseRunner
from models.general import DCCF_old
from utils import utils


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])


class StudyRunner(BaseRunner.BaseRunner):
    def __init__(self, args):
        super().__init__(args)
        self.folder = Path(self.log_path)
        self.observations = {}
        self.finalized = False
        self.fingerprint = digest(self.folder / 'job.json')
        check(args.device.type == 'cuda', '正式口径要求 CUDA，未检测到 GPU')
        self.device = torch.cuda.get_device_name(args.device)
        self.last = self.folder / 'last.pt'
        self.params = {k: str(v) for k, v in vars(args).items()}

    def predict(self, dataset, *args, **kwargs):
        scores = super().predict(dataset, *args, **kwargs)
        check(scores.shape == (len(dataset), 100) and np.isfinite(scores).all(), '预测维度或数值异常')
        # 与 evaluate_method 使用完全相同的并列规则，正例在第 0 列。
        self.ranks = (scores >= scores[:, :1]).sum(axis=1).astype(np.uint8)
        return scores

    def evaluate(self, dataset, topks, metrics):
        result = super().evaluate(dataset, topks, metrics)
        if dataset.phase == 'test' or self.finalized:
            key = dataset.phase if self.finalized else 'before'
            self.observations[key] = result
            with atomic(self.folder / f'{key}_ranks.npy') as tmp, tmp.open('wb') as f:
                np.save(f, self.ranks)
        return result

    def train(self, data_dict):
        """仅扩展原生外层循环，保留原生 fit、evaluate、eval_termination 和验证选模规则。"""
        model = data_dict['train'].model
        observer = BatchObserver(model)
        history, ranks = [], []
        best_weights = None
        stop = False
        if self.last.exists():
            # 仅从本实验目录恢复可信的本地模型、Adam 状态和 Python/NumPy 随机状态。
            state = torch.load(self.last, map_location='cpu', weights_only=False)
            check(state['job'] == self.fingerprint and state['device'] == self.device, '断点与任务或设备不符')
            model.load_state_dict(state['weights'])
            model.optimizer = self._build_optimizer(model)
            model.optimizer.load_state_dict(state['optimizer'])
            history, ranks = state['history'], state['ranks']
            best_weights, stop = state['best'], state['stop']
            restore_rng(state['rng'])
            logging.info('Resumed after epoch %s', len(history))
            del state

        criterion = [row[self.main_metric] for row in history]
        for epoch in range(len(history) + 1, self.epoch + 1):
            if stop:
                break
            start = time.monotonic()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            loss = self.fit(data_dict['train'], epoch=epoch)
            fit_seconds = time.monotonic() - start
            stats = observer.finish(data_dict['train'], loss)
            peak = torch.cuda.max_memory_allocated() / 2**20
            start = time.monotonic()
            # 只预测一次验证集。同一份分数额外报告 @40，不改变选模、测试频率或随机数消耗。
            dev = self.evaluate(data_dict['dev'], self.topk, self.metrics)
            dev_seconds = time.monotonic() - start
            ranks.append(self.ranks)
            criterion.append(dev[self.main_metric])
            improved = bool(criterion[-1] == max(criterion))
            if improved:
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stop = self.eval_termination(criterion)
            history.append(dict(epoch=epoch, loss=loss, **stats, **dev, saved=improved,
                                train_s=fit_seconds, dev_s=dev_seconds, peak_mib=peak))
            # 将最优权重也纳入同一份快照，避免中断时 best 与最新进度分属不同轮次。
            state = dict(job=self.fingerprint, device=self.device, weights=model.state_dict(),
                         optimizer=model.optimizer.state_dict(), rng=rng_state(), history=history,
                         ranks=ranks, best=best_weights, stop=stop)
            with atomic(self.last) as tmp:
                torch.save(state, tmp)
            del state
            write_json(self.folder / 'progress.json', history[-1])
            logging.info('Epoch %-5d loss=%.4f [%.1f s]\tdev=(%s) [%.1f s]%s',
                         epoch, loss, fit_seconds, utils.format_metric(dev), dev_seconds,
                         ' *' if improved else '')
            if stop:
                logging.info('Early stop at %d based on dev result.', epoch)
            # 可在长任务中主动暂停，当前快照已经完整落盘。
            if PAUSE_AT == epoch and not stop and epoch < self.epoch:
                raise SystemExit(75)

        # 原生 Best Iter 报告首次最大值，并列时实际回载最后一次保存的权重。
        first = criterion.index(max(criterion)) + 1
        selected = max(row['epoch'] for row in history if row['saved'])
        best_dev = {k: history[first - 1][k] for k in self.observations['before']}
        logging.info('\nBest Iter(dev)=%5d\t dev=(%s) [%.1f s]', first, utils.format_metric(best_dev),
                     sum(r['train_s'] + r['dev_s'] for r in history))
        with atomic(Path(model.model_path)) as tmp:
            torch.save(best_weights, tmp)
        model.load_model()
        self.finalized = True
        with atomic(self.folder / 'validation.npy') as tmp, tmp.open('wb') as f:
            np.save(f, np.stack(ranks))
        write_json(self.folder / 'epochs.json', history)
        self.report = dict(best=first, selected=selected, epochs=len(history), early_stop=stop,
                           params=model.count_variables(), device=self.device, cuda=torch.version.cuda,
                           parsed=self.params, scores=self.observations)
        # main.py 负责回载后的验证、测试和原始推荐列表输出。
        global RUNNER
        RUNNER = self


def run(folder):
    job = read_json(folder / 'job.json')
    options = job['options']
    os.environ['CUDA_VISIBLE_DEVICES'] = options['gpu']
    check(torch.cuda.is_available(), '没有可用 CUDA 设备')
    # 旧文件名为 DCCF_old.py，类名仍为 DCCF。别名只存在于本进程。
    DCCF_old.DCCF_old = DCCF_old.DCCF
    BaseRunner.BaseRunner = StudyRunner
    opts = dict(options, path=str(folder.parents[2] / 'input'),
                log_file=str(folder / 'native.txt'), model_path=str(folder / 'best.pt'))
    os.chdir(SRC)
    sys.argv = ['main.py', *(x for k, v in opts.items() for x in ('--' + k, str(v)))]
    namespace = runpy.run_path(str(SRC / 'main.py'), run_name='__main__')
    # main.py 第一阶段解析模型名，第二阶段解析余下参数，extras 中仍包含模型名。
    check(namespace['init_args'].model_name == options['model_name'] and
          namespace['extras'] == ['--model_name', options['model_name']],
          f"未识别参数 {namespace['extras']}")
    write_json(folder / 'evaluation.json', RUNNER.report)


if __name__ == '__main__':
    PAUSE_AT = int(sys.argv[2])
    run(Path(sys.argv[1]).resolve())
