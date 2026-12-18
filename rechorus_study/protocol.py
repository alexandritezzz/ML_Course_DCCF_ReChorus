"""实验矩阵、原生命令参数及文件约定。所有路径均由脚本位置解析。"""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / 'ReChorus/src'
DATA = ROOT / 'ReChorus/data'
REFERENCE = ROOT / 'implementation/最终结果表.csv'
DATASETS = {'Grocery': 'Grocery_and_Gourmet_Food', 'ML1M': 'MovieLens_1M'}
# 维度不含填充行。Grocery 的重复负例按原始 99 个位置保留。
SHAPES = {'Grocery': (14681, 8713, 121892), 'ML1M': (6034, 3125, 562308)}
SEEDS = (0, 1, 2)
INITIAL = 'DCCF_old_initial'
MODELS = {
    'BPRMF': ('BPRMF', None),
    'LightGCN': ('LightGCN', None),
    'DCCF_old': ('DCCF_old', 'full'),
    'DCCF_old_no_cl': ('DCCF_old', 'no_cl'),
    'DCCF': ('DCCF', 'full'),
    'DCCF_no_cl': ('DCCF', 'no_cl'),
}
METRICS = ('HR@20', 'NDCG@20', 'HR@40', 'NDCG@40')


def options(dataset, variant, seed, gpu, epochs=100):
    """历史表中 ML1M 的 BPRMF 最优轮为 100，因此全组统一上限 100。"""
    model, ablation = MODELS['DCCF_old' if variant == INITIAL else variant]
    args = dict(model_name=model, dataset=DATASETS[dataset], random_seed=seed,
                gpu=gpu, epoch=epochs, early_stop=10, optimizer='Adam', lr=0.001,
                batch_size=4096, eval_batch_size=256, num_workers=5, num_neg=1,
                emb_size=32, dropout=0, l2=0, test_all=0, topk='20,40',
                metric='NDCG,HR', main_metric='NDCG@20', test_epoch=-1,
                save_final_results=1)
    if model != 'BPRMF':
        args.update(n_layers=2)
    if model == 'DCCF_old':
        # 历史六模型矩阵始终显式使用传播后正则，避免模型默认值变化影响复跑。
        args['emb_reg_target'] = 'initial' if variant == INITIAL else 'final'
    if ablation:
        args.update(ablation=ablation, agg='sum', n_intents=128, temp=1.0,
                    ssl_reg=0.1, emb_reg=2.5e-5, cen_reg=0.005)
    return args


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@contextmanager
def atomic(path):
    """同目录写完再替换。即使进程中止，上一个已完成文件仍可读。"""
    temp = path.with_name(path.name + '.part')
    yield temp
    os.replace(temp, path)


def write_json(path, obj):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                       encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)
