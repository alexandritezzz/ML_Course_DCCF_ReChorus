"""检查 ReChorus Top-K 数据的 ID 和固定候选。"""
import json
import sys
from pathlib import Path

import pandas as pd


def check(path):
    frames = [pd.read_csv(path / f'{part}.csv', sep='\t')
              for part in ('train', 'dev', 'test')]
    train = frames[0]
    print(path.name, [(len(f), f.user_id.nunique(), f.item_id.nunique()) for f in frames])
    data = pd.concat(frames)
    for key in ('user_id', 'item_id'):
        assert set(data[key]) == set(range(1, data[key].max()+1)), key
    items = set(data.item_id)
    print("Items absent from training:", len(items - set(train.item_id)))
    assert set(pd.read_csv(path / 'item_meta.csv', sep='\t').item_id) == items
    positives = data.groupby('user_id').item_id.apply(set).to_dict()
    for frame in frames[1:]:
        duplicates = 0
        for uid, raw in zip(frame.user_id, frame.neg_items):
            negatives = json.loads(raw)
            assert len(negatives) == 99
            duplicates += len(set(negatives)) < 99
            assert items.issuperset(negatives) and positives[uid].isdisjoint(negatives), uid
        print("Rows with repeated negatives:", duplicates)
        assert not duplicates or path.name == "Grocery_and_Gourmet_Food"


if __name__ == '__main__':
    for name in sys.argv[1:] or ['Grocery_and_Gourmet_Food', 'ML_1MTOPK']:
        check(Path(__file__).parent / 'data' / name)
