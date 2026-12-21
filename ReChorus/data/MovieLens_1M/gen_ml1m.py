# ReChorus/data/MovieLens_1M/gen_ml1m.py
import os, zipfile, subprocess
import numpy as np
import pandas as pd

NEG = 99
RAW = './ml-1m'

# ---------- 1. 下载并解压 ----------
if not os.path.exists(os.path.join(RAW, 'ratings.dat')):
    if not os.path.exists('ml-1m.zip'):
        print('downloading ml-1m.zip ...')
        # 下载成功后再启用压缩包，避免重跑时读取不完整的文件。
        subprocess.run([
            'curl', '--fail', '--location', '--retry', '3', '--retry-all-errors',
            '--output', 'ml-1m.zip.part',
            'https://files.grouplens.org/datasets/movielens/ml-1m.zip',
        ], check=True)
        os.replace('ml-1m.zip.part', 'ml-1m.zip')
    with zipfile.ZipFile('ml-1m.zip') as f:
        f.extractall('.')
    print('unzipped.')

# ---------- 2. 读原始评分 ----------
rows = []
with open(os.path.join(RAW, 'ratings.dat'), encoding='latin-1') as f:
    for line in f:
        u, i, r, t = line.strip().split('::')
        rows.append([int(u), int(i), float(r), int(t)])
df = pd.DataFrame(rows, columns=['user', 'item', 'rating', 'time'])
print('raw: %d ratings, %d users, %d items' % (len(df), df.user.nunique(), df.item.nunique()))

# ---------- 3. rating >= 4 视为正反馈 ----------
df = df[df.rating >= 4][['user', 'item', 'time']].copy()
print('rating>=4: %d rows, %d users, %d items' % (len(df), df.user.nunique(), df.item.nunique()))

# ---------- 4. 5-core 迭代过滤 ----------
while True:
    uc, ic = df.user.value_counts(), df.item.value_counts()
    ku, ki = set(uc[uc >= 5].index), set(ic[ic >= 5].index)
    new = df[df.user.isin(ku) & df.item.isin(ki)]
    if len(new) == len(df):
        break
    df = new
print('5-core: %d rows, %d users, %d items' % (len(df), df.user.nunique(), df.item.nunique()))

# ---------- 5. leave-one-out 切分（与 Grocery 协议一致）----------
df = df.sort_values(['user', 'time'])
df['rk'] = df.groupby('user').cumcount(ascending=False)
test  = df[df.rk == 0].copy()
dev   = df[df.rk == 1].copy()
train = df[df.rk >= 2].copy()
print('train %d | dev %d | test %d' % (len(train), len(dev), len(test)))

# ---------- 6. 连续 id，从 1 开始（0 为保留位）----------
u2id = {u: k for k, u in enumerate(sorted(df.user.unique()), start=1)}
i2id = {i: k for k, i in enumerate(sorted(df.item.unique()), start=1)}
for d in (train, dev, test):
    d['user_id'] = d.user.map(u2id)
    d['item_id'] = d.item.map(i2id)

# ---------- 7. 为 dev/test 采样 99 个未交互负样本 ----------
clicked_all = df.assign(user_id=df.user.map(u2id), item_id=df.item.map(i2id)) \
                .groupby('user_id')['item_id'].apply(set).to_dict()
items_arr = np.array(sorted(i2id.values()))
rng = np.random.RandomState(0)

def add_neg(d):
    out = []
    for uid in d.user_id.values:
        banned = np.array(sorted(clicked_all.get(uid, set())))
        pool = items_arr[~np.isin(items_arr, banned)]
        out.append(rng.choice(pool, NEG, replace=False).tolist())
    d['neg_items'] = out
    return d

dev, test = add_neg(dev), add_neg(test)

# ---------- 8. 保存（直接放在 data/MovieLens_1M/ 下）----------
filepath = os.path.dirname(__file__) if os.path.dirname(__file__) else '.' # 脚本放在/data/MovieLens_1M/时正常发挥作用
train[['user_id', 'item_id', 'time']].to_csv(os.path.join(filepath, 'train.csv'), sep='\t', index=False)
dev[['user_id', 'item_id', 'time', 'neg_items']].to_csv(os.path.join(filepath, 'dev.csv'), sep='\t', index=False)
test[['user_id', 'item_id', 'time', 'neg_items']].to_csv(os.path.join(filepath, 'test.csv'), sep='\t', index=False)
print('saved: train.csv / dev.csv / test.csv')
