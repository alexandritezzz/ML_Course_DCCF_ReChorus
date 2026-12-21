"""分析已完成的训练。历史对照、跨种子波动、同用户差值分别保留。"""
from itertools import combinations

import numpy as np
import pandas as pd

from audit import completed, values
from protocol import (DATASETS, METRICS, MODELS, REFERENCE, SEEDS, atomic, check, digest,
                      read_json, write_json)


def groups(features):
    """统一固定分箱。以指标贡献而非仅分组均值，定位早停前后退化来自哪些用户。"""
    yield 'all', 'all', np.ones(len(features), dtype=bool)
    for col, bounds in [('user_degree', [5, 10, 20, 50, 100]),
                        ('item_degree', [0, 5, 10, 20, 50, 100]),
                        ('paths', [0, 1, 5, 20, 100, 1000, 10000])]:
        numbers = features[col].to_numpy()
        lower = -1
        for upper in bounds + [np.inf]:
            mask = (numbers > lower) & (numbers <= upper)
            if mask.any():
                label = f'>{lower}' if np.isinf(upper) else f'{lower + 1}-{upper}'
                yield col, label, mask
            lower = upper
    for col, flag in [('supported', features.paths > 0),
                      ('duplicates', features.duplicate_slots > 0),
                      ('same_train_time', features.time == features.last_train_time)]:
        for label, mask in [('yes', flag), ('no', ~flag)]:
            if mask.any():
                yield col, label, mask.to_numpy()


def slice_rows(meta, phase, features, ranks, selected):
    """dev 有逐轮排名，test 只使用验证选中的一次结果。"""
    measures = values(ranks)
    for field, group, mask in groups(features):
        # 一次处理整条曲线，便于按绝对轮数或相对最佳轮次对齐。
        means = {k: scores[:, mask].mean(axis=1) for k, scores in measures.items()}
        base = means['NDCG@20'][selected - 1] if phase == 'dev' else means['NDCG@20'][0]
        for t, ndcg in enumerate(means['NDCG@20']):
            epoch = t + 1 if phase == 'dev' else selected
            yield dict(**meta, split=phase, field=field, group=group, users=int(mask.sum()),
                       epoch=epoch, offset=epoch-selected, ndcg_delta=ndcg-base,
                       contribution=(ndcg-base)*mask.mean(), **{k: v[t] for k, v in means.items()})


def paired_rows(dataset, seed, tests, features):
    # 左减右，优先把初始嵌入正则、完整模型放在左列。所有配对基于相同用户和候选。
    order = ['DCCF', 'DCCF_no_cl', 'DCCF_final', 'DCCF_final_no_cl', 'LightGCN', 'BPRMF']
    for left, right in combinations([m for m in order if m in tests], 2):
        a, b = values(tests[left]), values(tests[right])
        for field, group, mask in groups(features):
            for metric in METRICS:
                d = (a[metric] - b[metric])[mask]
                yield dict(dataset=dataset, seed=seed, left=left, right=right, field=field,
                           group=group, metric=metric, users=len(d), wins=int((d > 0).sum()),
                           losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                           delta=d.mean(), weighted_delta=d.mean() * mask.mean())


def regularization_effects(slices):
    """同轮比较四个 DCCF 变体。测试集只比较按各自 dev 选出的权重。"""
    models = ['DCCF', 'DCCF_no_cl', 'DCCF_final', 'DCCF_final_no_cl']
    data = pd.DataFrame(slices)
    data = data[data.model.isin(models)].copy()
    if not set(models).issubset(data.model.unique()):
        return
    data.loc[data.split == 'test', 'epoch'] = 0
    index = ['dataset', 'seed', 'split', 'epoch', 'field', 'group', 'users']
    for metric in METRICS:
        # 只保留四个模型都有观测值的轮次，不外推早停后的指标。
        wide = data.pivot(index=index, columns='model', values=metric).dropna()
        wide['metric'] = metric
        wide['cl_initial'] = wide.DCCF - wide.DCCF_no_cl
        wide['cl_final'] = wide.DCCF_final - wide.DCCF_final_no_cl
        wide['interaction'] = wide.cl_initial - wide.cl_final
        wide['reg_full'] = wide.DCCF - wide.DCCF_final
        wide['reg_no_cl'] = wide.DCCF_no_cl - wide.DCCF_final_no_cl
        yield from wide.reset_index().to_dict('records')


def reference_rows(runs, averages):
    """历史表使用传播后正则，初始嵌入正则仅列作对照。"""
    table = pd.read_csv(REFERENCE, dtype=str, keep_default_na=False)
    for row in runs + averages:
        dataset, model = row['dataset'], row['model']
        source = 'Grocery' if dataset == 'Grocery' else 'MovieLens-1M'
        is_average = 'seed' not in row
        if is_average and (row['n'] != 3 or dataset != 'Grocery'):
            continue
        key = '均值±标准差' if is_average else str(row['seed'])
        target = model
        if model.startswith('DCCF'):
            target = 'DCCF w/o CL' if model.endswith('no_cl') else 'DCCF'
        ref = table[(table.数据集 == source) & (table.模型 == target) & (table.随机种子 == key)]
        if ref.empty:
            continue
        original = ref.iloc[0]
        for metric in METRICS:
            if not original[metric] or (is_average and metric.endswith('@40')):
                continue
            parts = original[metric].split('±')
            old = float(parts[0])
            # 历史单种子值和均值均只有四位小数。按相同显示精度作差，原值保留在 runs/averages。
            now = float(f'{row[metric]:.4f}')
            yield dict(dataset=dataset, model=model, seed=key, reference_model=target,
                       purpose='regularizer_change' if MODELS[model][2] == 'initial' else 'replication',
                       metric=metric, reference=old, current=now, delta=now-old,
                       relative_pct=100*(now-old)/old, same_4dp=old == now,
                       reference_std=parts[1] if len(parts) > 1 else None,
                       current_std=row.get(metric + '_std'), best=row['best'],
                       reference_best=float(original['最优轮次']))


def aggregate(rows, keys, fields):
    """仅沿训练种子求样本标准差。部分运行的 n 会显式展示，n=1 不估算标准差。"""
    for key, frame in pd.DataFrame(rows).groupby(keys, sort=False):
        result = dict(zip(keys, key), n=len(frame))
        for field in fields:
            result[field] = frame[field].mean()
            result[field + '_std'] = frame[field].std(ddof=1)
        yield result


def exposure(folder, phase, model, degree):
    """在实际候选内计算推荐覆盖、流行度和重复占位。保留框架原始排名。"""
    path = folder / 'native' / f'rec-{model}-{phase}.csv'
    items = pd.read_csv(path, sep='\t', usecols=['rec_items']).rec_items
    top = np.stack([np.fromstring(s[1:-1], sep=',', dtype=int, count=20) for s in items])
    counts = np.bincount(top.ravel() - 1, minlength=len(degree))
    freq = counts[counts > 0] / top.size
    return dict(catalog_coverage20=len(freq) / len(degree),
                avg_popularity20=degree[top - 1].mean(), entropy20=-(freq * np.log2(freq)).sum(),
                repeated_slots20=(np.diff(np.sort(top, axis=1), axis=1) == 0).mean() * 19)


def describe_run(folder, inputs, meta, profile, model_name):
    report = read_json(folder / 'evaluation.json')
    history = read_json(folder / 'epochs.json')
    selected = report['selected']
    best = history[selected - 1]
    last = history[-1]
    total = 0
    for row in history:
        total += row['batches']
        row.update(meta, updates=total, selected=row['epoch'] == selected,
                   offset=row['epoch']-selected, samples=profile['train']*row['epoch'])
    scores = report['scores']
    result = dict(**meta, params=report['params'], params_per_edge=report['params']/profile['train'],
                  best=report['best'], selected=selected, epochs=len(history), early_stop=report['early_stop'],
                  selected_updates=best['updates'], total_updates=total, selected_samples=best['samples'],
                  train_s=sum(h['train_s'] for h in history), dev_s=sum(h['dev_s'] for h in history),
                  peak_mib=max(h['peak_mib'] for h in history), first_loss=history[0]['loss'],
                  selected_loss=best['loss'], last_loss=last['loss'],
                  dev_first=history[0]['NDCG@20'], dev_last=last['NDCG@20'],
                  peak_to_last=last['NDCG@20']-best['NDCG@20'],
                  **scores['test'], **{'dev_'+k: v for k, v in scores['dev'].items()},
                  **{'before_'+k: v for k, v in scores['before'].items()})
    degree = pd.read_csv(inputs / 'items.csv').degree.to_numpy()
    result.update(exposure(folder, 'test', model_name, degree))
    return result, history


def write_table(dest, name, rows):
    with atomic(dest / f'{name}.csv') as tmp:
        pd.DataFrame(rows).to_csv(tmp, index=False, encoding='utf-8-sig', float_format='%.10g')


def summary_text(averages, count, pilot, total):
    title = f'短程检查（最多 {pilot} 轮，禁止作为正式结果）' if pilot else '正式实验'
    yield f'# {title}\n'
    yield f'已核验 {count} / {total} 组。n 为已完成的种子数，仅 n=3 时满足主实验要求。'
    yield '下表为验证集 NDCG@20 选模后的测试均值 ± 样本标准差，最后一列为首次最优轮次均值。\n'
    yield '|数据集|模型|n|HR@20|NDCG@20|HR@40|NDCG@40|最优轮次|'
    yield '|---|---|---:|---:|---:|---:|---:|---:|'
    for row in averages:
        scores = [f'{row[k]:.4f}' + (f" ± {row[k + '_std']:.4f}" if row['n'] > 1 else '')
                  for k in METRICS]
        yield '|{}|{}|{}|{}|{:.1f}|'.format(row['dataset'], row['model'], row['n'],
                                             '|'.join(scores), row['best'])


def summarize(root, pilot=None):
    dest = root / 'report'
    dest.mkdir(exist_ok=True)
    runs, epochs, pairs, slices, profiles, status = [], [], [], [], [], []
    user_rows = []
    for dataset, name in DATASETS.items():
        inputs = root / 'input' / name
        if (inputs / 'ready.json').exists():
            for file, sha in read_json(inputs / 'ready.json')['files'].items():
                check(digest(inputs / file) == sha, f'输入变动 {file}')
            profile = read_json(inputs / 'profile.json')
            profiles.append(pd.json_normalize(profile).iloc[0].to_dict())
            features = {s: pd.read_csv(inputs / f'{s}.csv') for s in ('dev', 'test')}
        for seed in SEEDS:
            tests = {}
            for model in MODELS:
                folder = root / dataset / f'seed{seed}' / model
                meta = dict(dataset=dataset, model=model, seed=seed)
                done = completed(folder)
                status.append(dict(**meta, done=done))
                if not done:
                    continue
                job = read_json(folder / 'job.json')
                model_name, ablation, target = MODELS[model]
                check(job['options']['model_name'] == model_name, f'模型不匹配 {folder}')
                if model_name == 'DCCF':
                    parsed = read_json(folder / 'evaluation.json')['parsed']
                    for key, expected in [('ablation', ablation), ('emb_reg_target', target)]:
                        check(job['options'].get(key) == parsed.get(key) == expected,
                              f'{key} 配置不匹配 {folder}')
                check(job['inputs'] == digest(inputs / 'ready.json') and
                      (job['dataset'], job['variant'], job['seed']) == (dataset, model, seed)
                      and job['options']['epoch'] == (pilot or 100), f'任务与数据不匹配 {folder}')
                result, history = describe_run(folder, inputs, meta, profile, job['options']['model_name'])
                runs.append(result)
                epochs.extend(history)
                dev = np.load(folder / 'validation.npy')
                test = tests[model] = np.load(folder / 'test_ranks.npy')
                # 验证和测试用户已由数据检查保证顺序相同，两个目标的度数和路径分别标注。
                users = features['dev'][['user_id', 'user_degree']].assign(**meta)
                for phase in ('dev', 'test'):
                    for col in ('item_id', 'item_degree', 'paths', 'duplicate_slots'):
                        users[f'{phase}_{col}'] = features[phase][col]
                user_rows.append(users.assign(dev_first=dev[0], dev_selected=dev[result['selected']-1],
                                              dev_last=dev[-1], test_selected=test))
                for phase, ranks in [('dev', dev), ('test', test[None, :])]:
                    slices.extend(slice_rows(meta, phase, features[phase], ranks, result['selected']))
            if tests:
                pairs.extend(paired_rows(dataset, seed, tests, features['test']))

    averages = list(aggregate(runs, ['dataset', 'model'], [*METRICS, 'best', 'epochs', 'peak_to_last',
                                                          'train_s', 'catalog_coverage20'])) if runs else []
    for table, rows in [('status', status), ('datasets', profiles), ('runs', runs), ('epochs', epochs),
                        ('averages', averages), ('slices', slices), ('paired', pairs)]:
        if rows:
            write_table(dest, table, rows)
    if pairs:
        keys = ['dataset', 'left', 'right', 'field', 'group', 'metric']
        write_table(dest, 'paired_mean', aggregate(pairs, keys, ['delta', 'weighted_delta']))
    if user_rows:
        with atomic(dest / 'user_ranks.csv.gz') as tmp:
            pd.concat(user_rows, ignore_index=True).to_csv(tmp, index=False, compression='gzip')
        effects = list(regularization_effects(slices))
        if effects:
            write_table(dest, 'effects', effects)
    if runs and not pilot:
        refs = list(reference_rows(runs, averages))
        if refs:
            write_table(dest, 'reference', refs)
    with atomic(dest / 'README.md') as tmp:
        tmp.write_text('\n'.join(summary_text(averages, len(runs), pilot, len(status))) + '\n', encoding='utf-8')
    write_json(dest / 'summary.json', dict(completed=len(runs), complete=len(runs) == len(status),
                                           pilot=pilot, reference_sha256=digest(REFERENCE)))
    print(f'已完成 {len(runs)}/{len(status)}，汇总见 {dest}')
