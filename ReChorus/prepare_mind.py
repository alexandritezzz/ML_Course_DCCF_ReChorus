"""从 MIND-large 两个压缩包直接生成 ReChorus Top-K 数据。"""
import json
import re
from array import array
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd



ROOT = Path(__file__).parent / 'data'
OUT = ROOT / 'MINDTOPK'


def archive(part):
    return ZipFile(ROOT / 'MIND_Large' / f'MINDlarge_{part}.zip')


def clicks():
    # 只保存正反馈。以输入行号区分两个压缩包中可能同号的会话。
    rows = array('I')
    times = {}
    positive = re.compile(rb'N(\d+)-1\b')
    session = 0
    for part in ('train', 'dev'):
        with archive(part) as src, src.open('behaviors.tsv') as lines:
            for line in lines:
                session += 1
                _, user, stamp, _, impressions = line.split(b'\t')
                t = times.setdefault(stamp, len(times))
                uid = int(user[1:])
                for item in positive.findall(impressions):
                    rows.extend((session, uid, int(item), t))
        print(part, session, len(rows) // 4, flush=True)
    df = pd.DataFrame(np.frombuffer(rows, dtype=np.uint32).reshape(-1, 4),
                      columns=['session', 'user_id', 'item_id', 'time'])
    stamps = pd.to_datetime([s.decode() for s in times], format='%m/%d/%Y %I:%M:%S %p')
    while True:
        keep = (df.groupby('user_id').time.transform('size') >= 5) & (
            df.groupby('item_id').time.transform('size') >= 5)
        if keep.all():
            break
        df = df.loc[keep].copy()
    ts = stamps.take(df.time.to_numpy())
    df['time'] = ts.tz_localize('Asia/Shanghai').asi8 // 10**9
    df['c_hour_c'] = ts.hour
    df['c_weekday_c'] = ts.weekday
    df['c_period_c'] = (np.digitize(ts.hour, [5, 9, 11, 13, 16, 18, 20, 22]) - 1) % 9
    df['c_day_f'] = (ts.normalize() - ts.min().normalize()).days
    return df


def metadata(mapping):
    with archive('train') as src, src.open('news.tsv') as news:
        meta = pd.read_csv(news, sep='\t', quoting=3, header=None, usecols=[0, 1, 2])
    meta = meta.loc[meta[0].isin(mapping)].copy()
    meta['item_id'] = meta[0].map(mapping)
    for idx, key in [(1, 'i_category_c'), (2, 'i_subcategory_c')]:
        meta[key] = pd.factorize(meta[idx], sort=True)[0] + 1
    assert len(meta) == len(mapping)
    meta.drop(columns=[0, 1, 2]).to_csv(OUT / 'item_meta.csv', sep='\t', index=False)


def main():
    df = clicks()
    OUT.mkdir(exist_ok=True)
    train = df.c_day_f <= 5
    # 同一会话全部进入同一划分，时间相同时沿用文件顺序。
    later = df.loc[~train].sort_values('time', kind='stable')
    sessions = later.session.unique()
    dev = later.session.isin(sessions[:len(sessions) // 2])
    parts = [df.loc[train].copy(), later.loc[dev].copy(), later.loc[~dev].copy()]
    del df, later
    for key, prefix in [('user_id', 'U'), ('item_id', 'N')]:
        ids = sorted(parts[0][key].unique().tolist(), key=str)
        mapping = dict(zip(ids, range(1, len(ids) + 1)))
        original = {prefix + str(k): v for k, v in mapping.items()}
        (OUT / key.replace('_id', '2newid.json')).write_text(json.dumps(original))
        for part in parts:
            part[key] = part[key].map(mapping)
        if prefix == 'N':
            metadata(original)
    for part in parts:
        part.dropna(inplace=True)
        part.drop(columns='session', inplace=True)
        for key in ['user_id', 'item_id']:
            part[key] = part[key].astype('int32')
    print('split', [len(p) for p in parts], flush=True)
    # 只为评测用户建立点击集合，分批输出负样本以控制内存。
    users = set(parts[1].user_id) | set(parts[2].user_id)
    positives = {uid: set() for uid in users}
    for part in parts:
        for uid, iid in zip(part.user_id, part.item_id):
            if uid in positives:
                positives[uid].add(iid)
    parts[0].to_csv(OUT / 'train.csv', sep='\t', index=False)
    items = parts[0].item_id.unique()
    for seed, name in enumerate(['dev', 'test'], 1):
        part = parts[seed]
        rng = np.random.RandomState(seed)
        candidates = rng.choice(items, (len(part), 99))
        with (OUT / (name + '.csv')).open('w') as f:
            for start in range(0, len(part), 10000):
                batch = part.iloc[start:start + 10000].copy()
                rows = candidates[start:start + len(batch)]
                for uid, row in zip(batch.user_id, rows):
                    seen = positives[uid].copy()
                    for j, item in enumerate(row.tolist()):
                        while item in seen:
                            item = rng.choice(items)
                        row[j] = item
                        seen.add(item)
                batch['neg_items'] = rows.tolist()
                batch.to_csv(f, sep='\t', index=False, header=start == 0)


if __name__ == '__main__':
    main()
