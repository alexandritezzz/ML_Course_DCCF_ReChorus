"""从原生推荐列表独立复算排名。通过审计后才允许该组进入汇总。"""
import csv

import numpy as np

from protocol import METRICS, check, digest, read_json, write_json


def values(rank):
    """支持单个用户向量或多轮排名矩阵，最后一维为用户。"""
    gain = 1 / np.log2(rank.astype(np.float64) + 1)
    return {f'{metric}@{k}': (rank <= k) * multiplier
            for k in (20, 40) for metric, multiplier in [('HR', 1), ('NDCG', gain)]}


def verify_csv(path, candidates, expected):
    with path.open(encoding='utf-8', newline='') as f:
        count = 0
        for count, row in enumerate(csv.DictReader(f, delimiter='\t'), 1):
            check(count <= len(expected) and int(row['user_id']) == count, f'{path} 用户顺序异常')
            items = np.fromstring(row['rec_items'][1:-1], sep=',', dtype=np.int32)
            scores = np.fromstring(row['rec_predictions'][1:-1], sep=',', dtype=np.float32)
            truth = candidates[count - 1]
            check(np.array_equal(np.sort(items), np.sort(truth)), f'{path} 候选异常，用户 {count}')
            check(len(scores) == 100 and np.isfinite(scores).all(), f'{path} 分数异常')
            positive = scores[np.argmax(items == truth[0])]
            check(np.sum(scores >= positive) == expected[count - 1], f'{path} 排名不符，用户 {count}')
        check(count == len(expected), f'{path} 行数不足')


def audit(folder, inputs):
    job = read_json(folder / 'job.json')
    report = read_json(folder / 'evaluation.json')
    history = read_json(folder / 'epochs.json')
    matrix = np.load(folder / 'validation.npy')
    n = len(history)
    check(n == report['epochs'] == len(matrix) and (report['early_stop'] or
          n == job['options']['epoch']), '训练未完成')
    check(np.all((matrix >= 1) & (matrix <= 100)), '验证排名越界')
    for metric, scores in values(matrix).items():
        expected = [row[metric] for row in history]
        check(np.allclose(scores.mean(axis=1), expected, atol=1e-12, rtol=0), f'逐轮 {metric} 不符')
    dev_curve = [row['NDCG@20'] for row in history]
    check(report['best'] == int(np.argmax(dev_curve)) + 1 and
          report['selected'] == n - int(np.argmax(dev_curve[::-1])), '选模轮次不符')
    files = ['best.pt', 'evaluation.json', 'epochs.json', 'validation.npy', 'native.txt', 'job.json']
    for phase in ('before', 'dev', 'test'):
        files.append(f'{phase}_ranks.npy')
        ranks = np.load(folder / files[-1])
        check(ranks.shape == matrix.shape[1:], '用户数量不符')
        for key, scores in values(ranks).items():
            check(abs(scores.mean() - report['scores'][phase][key]) < 1e-12, f'{phase} {key} 不符')
        if phase == 'before':
            continue
        if phase == 'dev':
            check(np.array_equal(matrix[report['selected'] - 1], ranks), '回载后验证集排名不一致')
        files.append(f"native/rec-{job['options']['model_name']}-{phase}.csv")
        verify_csv(folder / files[-1], np.load(inputs / f'{phase}_candidates.npy'), ranks)
    check(' END: ' in (folder / 'native.txt').read_text(), '缺少原生结束日志')
    write_json(folder / 'done.json', {name: digest(folder / name) for name in files})


def completed(folder):
    marker = folder / 'done.json'
    if not marker.exists():
        return False
    files = read_json(marker)
    check(files and all((folder / f).is_file() and digest(folder / f) == sha
                        for f, sha in files.items()), f'{folder} 完成后的产物变动，请保留现场并使用新 --tag')
    return True
