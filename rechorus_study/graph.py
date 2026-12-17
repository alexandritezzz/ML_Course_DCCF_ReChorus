"""只从训练边构图。评测正例只用来查询路径，从不参与传播。"""
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from protocol import DATA, DATASETS, HERE, SHAPES, SRC, atomic, check, digest, read_json, write_json


def graph_features(train, targets, shape, block=128):
    """R Rᵀ R 的元素统计用户到物品的三步游走，按用户分块限制内存。"""
    users, items = shape
    u, i = train[['user_id', 'item_id']].to_numpy().T - 1
    matrix = csr_matrix((np.ones(len(u), dtype=np.int64), (u, i)), shape=shape)
    check(matrix.nnz == len(u), '训练集含重复边')
    transposed = matrix.T.tocsr()
    user_degree = np.diff(matrix.indptr)
    item_degree = np.diff(transposed.indptr)
    # BaseReader 按 user_id 排序。留出集每人一行，行号与 0 起始用户 ID 对应。
    check(np.all(u[:-1] <= u[1:]), '训练集排序与 BaseReader 不符')
    paths = {phase: np.zeros(users, dtype=np.int64) for phase in targets}
    alternatives = np.empty(len(u), dtype=np.int64)
    for start in range(0, users, block):
        end = min(start + block, users)
        counts = ((matrix[start:end] @ transposed) @ matrix).toarray()
        for phase, ids in targets.items():
            paths[phase][start:end] = counts[np.arange(end - start), ids[start:end] - 1]
        # 对训练边 (u,i) 扣除两类折返游走 u-i-u'-i 和 u-i'-u-i，交集只扣一次。
        subset = slice(matrix.indptr[start], matrix.indptr[end])
        x, y = u[subset], i[subset]
        alternatives[subset] = counts[x - start, y] - user_degree[x] - item_degree[y] + 1
    check(alternatives.min() >= 0, '替代路径计数错误')
    return user_degree, item_degree, alternatives, paths


def describe(values):
    return dict(mean=float(np.mean(values)), **{
        f'p{q}': float(np.percentile(values, q)) for q in (0, 10, 25, 50, 75, 90, 100)
    }, le5=float(np.mean(values <= 5)), le10=float(np.mean(values <= 10)))


def profile(corpus, key, dest):
    frames = corpus.data_df
    train = frames['train']
    users, items = int(corpus.n_users) - 1, int(corpus.n_items) - 1
    check((users, items, len(train)) == SHAPES[key], f'{key} 数据规模不符，请核对数据版本')
    check(not corpus.all_df.duplicated(['user_id', 'item_id']).any(), '划分内或跨划分存在重复正例')
    check(set(corpus.all_df.item_id) == set(range(1, items + 1)), '物品 ID 不连续')
    ids = np.arange(1, users + 1)
    last_time = train.groupby('user_id').time.max()
    check(np.array_equal(last_time.index, ids), '训练用户缺失')
    targets = {}
    for phase in ('dev', 'test'):
        df = frames[phase]
        check(np.array_equal(df.user_id, ids), f'{phase} 应每位用户一行')
        targets[phase] = df.item_id.to_numpy()
    check(np.all(last_time.to_numpy() <= frames['dev'].time.to_numpy()) and
          np.all(frames['dev'].time.to_numpy() <= frames['test'].time.to_numpy()), '留出时间顺序错误')

    ud, ind, alt, paths = graph_features(train, targets, (users, items))
    summary = dict(dataset=key, users=users, items=items, train=len(train),
                   density=len(train) / (users * items), user_degree=describe(ud),
                   item_degree=describe(ind), train_supported=float((alt > 0).mean()),
                   train_paths=describe(alt), cold_items=int((ind == 0).sum()))
    pd.DataFrame({'user_id': ids, 'degree': ud}).to_csv(dest / 'users.csv', index=False)
    pd.DataFrame({'item_id': np.arange(1, items + 1), 'degree': ind}).to_csv(dest / 'items.csv', index=False)
    for phase, pos in targets.items():
        df = frames[phase]
        neg = np.asarray(df.neg_items.tolist())
        check(neg.shape == (users, 99) and np.issubdtype(neg.dtype, np.integer)
              and neg.min() >= 1 and neg.max() <= items, f'{phase} 候选错误')
        for uid, row in zip(ids, neg):
            known = corpus.train_clicked_set[uid] | corpus.residual_clicked_set[uid]
            check(known.isdisjoint(row), f'{phase} 用户 {uid} 负例与正例重合')
        duplicates = (np.diff(np.sort(neg, axis=1), axis=1) == 0).sum(axis=1)
        features = pd.DataFrame(dict(user_id=ids, item_id=pos, user_degree=ud,
                                     item_degree=ind[pos - 1], paths=paths[phase],
                                     duplicate_slots=duplicates, time=df.time.to_numpy(),
                                     last_train_time=last_time.to_numpy()))
        features.to_csv(dest / f'{phase}.csv', index=False)
        np.save(dest / f'{phase}_candidates.npy', np.column_stack([pos, neg]).astype(np.int32))
        summary[phase] = dict(rows=users, repeated_rows=int((duplicates > 0).sum()),
                              supported=float((paths[phase] > 0).mean()), paths=describe(paths[phase]),
                              item_le5=float((ind[pos - 1] <= 5).mean()),
                              same_time_as_train=int((features.time == features.last_train_time).sum()))
    return summary


def prepare(root, key):
    """独立构建原生缓存，避免用户已有 BaseReader.pkl 过期或被改写。"""
    name = DATASETS[key]
    dest = root / 'input' / name
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / 'ready.json'
    sources = [DATA / name / f'{s}.csv' for s in ('train', 'dev', 'test')]
    sources += [SRC / 'helpers/BaseReader.py', SRC / 'utils/utils.py', HERE / 'graph.py']
    signature = {p.name: digest(p) for p in sources}
    if marker.exists():
        info = read_json(marker)
        check(info['sources'] == signature, '数据或构图代码已变更，请用新 --tag')
        for file, expected in info['files'].items():
            check(digest(dest / file) == expected, f'输入损坏 {file}，请用新 --tag')
        return dest

    sys.path.insert(0, str(SRC))
    from helpers.BaseReader import BaseReader
    print(f'构建 {key} 缓存并核对候选和路径…', flush=True)
    corpus = BaseReader(SimpleNamespace(path=str(DATA), dataset=name, sep='\t'))
    summary = profile(corpus, key, dest)
    with atomic(dest / 'BaseReader.pkl') as tmp, tmp.open('wb') as f:
        pickle.dump(corpus, f, protocol=pickle.HIGHEST_PROTOCOL)
    write_json(dest / 'profile.json', summary)
    files = ['profile.json', 'BaseReader.pkl', 'users.csv', 'items.csv', 'dev.csv', 'test.csv',
             'dev_candidates.npy', 'test_candidates.npy']
    write_json(marker, dict(sources=signature, files={f: digest(dest / f) for f in files}))
    print(key, summary, flush=True)
    return dest
