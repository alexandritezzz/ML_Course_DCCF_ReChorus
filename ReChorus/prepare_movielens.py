"""复现 MovieLens-1M.ipynb 中的 Top-K 流程。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent / 'data'
RAW = ROOT / 'MovieLens_1M'
OUT = ROOT / 'ML_1MTOPK'


def read_positive():
    ratings = pd.read_csv(RAW / 'ratings.dat', sep=':', header=None,
                          usecols=[0, 2, 4, 6])
    ratings.columns = ['user_id', 'item_id', 'rating', 'time']
    if len(ratings) != 1000209 or ratings.isna().any().any():
        raise ValueError('ratings.dat 不完整')
    df = ratings.loc[ratings.rating >= 4].copy()
    # 按正交互迭代过滤，直至用户和电影均满足 5-core。
    while True:
        keep = (df.groupby('user_id').rating.transform('size') >= 5) & (
            df.groupby('item_id').rating.transform('size') >= 5)
        if keep.all():
            break
        df = df.loc[keep].copy()
    ts = pd.to_datetime(df.time, unit='s', utc=True).dt.tz_convert('Asia/Shanghai')
    df['c_hour_c'] = ts.dt.hour
    df['c_weekday_c'] = ts.dt.weekday
    df['c_period_c'] = np.digitize(ts.dt.hour, [5, 9, 11, 13, 16, 18, 20, 22]) - 1
    df.loc[df.c_hour_c < 5, 'c_period_c'] = 8
    df['c_day_f'] = (ts.dt.normalize() - ts.min().normalize()).dt.days
    return df.drop(columns='rating')


def sample(users, items, positives, seed):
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


def main():
    df = read_positive()
    # 按时间跨度划分，评测仅保留训练中出现过的用户和电影。
    last = df.c_day_f.max()
    train = df.loc[df.c_day_f <= int(last * .8)].copy()
    later = df.loc[(df.c_day_f > int(last * .8)) &
                   df.user_id.isin(train.user_id) &
                   df.item_id.isin(train.item_id)].sort_values('time')
    dev = later.c_day_f <= int(last * .9)
    parts = [train, later.loc[dev].copy(), later.loc[~dev].copy()]
    OUT.mkdir(exist_ok=True)
    for key in ['user_id', 'item_id']:
        mapping = {v: i for i, v in enumerate(sorted(train[key].unique().tolist()), 1)}
        (OUT / key.replace('_id', '2newid.json')).write_text(json.dumps(mapping))
        for part in parts:
            part[key] = part[key].map(mapping)
        if key == 'item_id':
            movies = pd.read_csv(RAW / 'movies.dat', sep='::', engine='python',
                                 encoding='utf8', names=['item_id', 'title', 'genres'])
            meta = movies.loc[movies.item_id.isin(mapping)].copy()
            assert len(meta) == len(mapping)
            meta['item_id'] = meta.item_id.map(mapping)
            meta['i_genre_c'] = pd.factorize(meta.genres, sort=True)[0] + 1
            meta['i_title_c'] = pd.factorize(meta.title, sort=True)[0] + 1
            meta.drop(columns=['title', 'genres']).to_csv(OUT / 'item_meta.csv', sep='\t', index=False)
    positives = pd.concat(parts).groupby('user_id').item_id.apply(set).to_dict()
    for seed, (name, part) in enumerate(zip(['train', 'dev', 'test'], parts)):
        if seed:
            part['neg_items'] = sample(part.user_id, train.item_id.unique(), positives, seed)
        part.to_csv(OUT / (name + '.csv'), sep='\t', index=False)


if __name__ == '__main__':
    main()
