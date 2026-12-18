"""只读复核正式实验，生成 2026-12-18 修改稿的主表、曲线及配对分析。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit import completed, values
from protocol import HERE, DATASETS, MODELS, SEEDS, METRICS, SHAPES, check, read_json

ROOT = HERE / 'results/main'
OUT = HERE / 'revision-20261218'
N = 'NDCG@20'
LABELS = ['BPRMF', 'LightGCN', '旧版 full', '旧版 w/o CL', '新版 full', '新版 w/o CL']


def verify():
    info = read_json(ROOT / 'report/summary.json')
    check(info['complete'] and info['pilot'] is None and info['completed'] == 36, '正式实验不完整')
    table = pd.read_csv(ROOT / 'report/averages.csv').set_index(['dataset', 'model'])
    scores, curves, metrics = {}, {}, {}
    for dataset in DATASETS:
        for model in MODELS:
            runs, history = [], []
            for seed in SEEDS:
                path = ROOT / dataset / f'seed{seed}' / model
                check(completed(path), f'无核验标记 {path}')
                report = read_json(path / 'evaluation.json')
                ranks = np.load(path / 'test_ranks.npy')
                check(len(ranks) == SHAPES[dataset][0] and np.all((ranks >= 1) & (ranks <= 100)), '排名异常')
                val = np.load(path / 'validation.npy')
                curve = values(val)[N].mean(axis=1)
                check(report['selected'] == len(curve) - curve[::-1].argmax(), '选模轮次异常')
                history.append(curve)
                gains = values(ranks)
                runs.append([gains[k].mean() for k in METRICS] + [report['selected']])
                scores[dataset, model, seed] = gains[N]
            key = dataset, model
            metrics[key] = np.array(runs)
            # 截到该配置三个种子均有数据的最后一轮，避免幸存者偏差。
            end = min(map(len, history))
            curves[key] = np.stack([c[:end] for c in history])
            row = table.loc[key]
            for j, metric in enumerate(METRICS):
                x = metrics[key][:, j]
                np.testing.assert_allclose([x.mean(), x.std(ddof=1)],
                                           [row[metric], row[metric + '_std']], rtol=0, atol=1e-9)
    return scores, metrics, curves


def main_table(metrics):
    rows = [r'\newcommand{\StudyRows}{%']
    for dataset in DATASETS:
        best = np.stack([metrics[dataset, model].mean(0) for model in MODELS]).max(0)
        if dataset != "Grocery":
            rows.append(r'\midrule')
        name = 'Grocery' if dataset == 'Grocery' else 'MovieLens-1M'
        rows.append(r'\multicolumn{6}{@{}l}{\textbf{' + name + r'}} \\')
        for model, label in zip(MODELS, LABELS):
            x = metrics[dataset, model]
            cells = [label]
            for col in range(4):
                avg, sd = x[:, col].mean(), x[:, col].std(ddof=1)
                a = f'{avg:.4f}'
                if avg == best[col]:
                    a = r'\mathbf{' + a + '}'
                # 保留很小的跨种子波动。
                b = f'{sd:.4f}' if sd >= .00005 else f'{sd:.6f}'
                cells.append(r'\(' + a + r'\pm' + b + r'\)')
            cells.append(f'{x[:, 4].mean():.1f}')
            rows.append(' & '.join(cells) + r' \\')
    rows.append('}')
    (OUT / 'sections/results.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')


def paired(scores):
    rows = []
    for d in DATASETS:
        test = pd.read_csv(ROOT / 'input' / DATASETS[d] / 'test.csv')
        np.testing.assert_array_equal(test.user_id, np.arange(1, len(test) + 1))
        groups = {'all': np.ones(len(test), dtype=bool)}
        if d == 'Grocery':
            groups.update(paths=test.paths > 0, no_paths=test.paths == 0,
                          duplicate=test.duplicate_slots > 0, unique=test.duplicate_slots == 0)
            bins = pd.cut(test.item_degree, [-1, 5, 20, 100, np.inf])
        else:
            bins = pd.cut(test.user_degree, [0, 20, 50, 100, np.inf])
        groups.update({str(k): bins == k for k in bins.cat.categories})
        for seed in SEEDS:
            def gain(model):
                return scores[d, model, seed]
            old = gain('DCCF_old') - gain('DCCF_old_no_cl')
            new = gain('DCCF') - gain('DCCF_no_cl')
            contrasts = dict(old=old, new=new, interaction=new-old,
                             version_no_cl=gain('DCCF_no_cl')-gain('DCCF_old_no_cl'),
                             vs_mf=gain('DCCF_no_cl')-gain('BPRMF'))
            for label, delta in contrasts.items():
                for group, keep in groups.items():
                    # 先在同一随机种子内逐用户作差，再按组人数加权。
                    rows.append(dict(dataset=d, contrast=label, group=group, seed=seed,
                                     users=keep.sum(), delta=delta[keep].mean(),
                                     contribution=delta[keep].sum()/len(test)))
            for model, delta in [('old', old), ('new', new)]:
                prefix = 'DCCF_old' if model == 'old' else 'DCCF'
                a, b = gain(prefix) > 0, gain(prefix + '_no_cl') > 0
                for label, mask in [('both', a & b), ('enter', a & ~b), ('leave', ~a & b)]:
                    rows.append(dict(dataset=d, contrast=model, group=label, seed=seed,
                                     users=mask.sum(), delta=delta[mask].mean(),
                                     contribution=delta[mask].sum()/len(test)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'paired.csv', index=False, float_format='%.10f')
    print(result.groupby(['dataset', 'contrast', 'group'], sort=False).agg(
        users=('users', 'mean'), mean=('delta', 'mean'), sd=('delta', 'std'),
        weighted=('contribution', 'mean')).round(6).to_string())


def plot(curves):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65))
    for ax, d, title in zip(axes, DATASETS, ['Grocery', 'MovieLens-1M']):
        for model in list(MODELS)[2:]:
            old, cl = 'old' in model, 'no_cl' not in model
            label = ('Old' if old else 'New') + (' full' if cl else ' w/o CL')
            color = '#b65421' if old else '#006d82'
            y = curves[d, model]
            x = np.arange(1, y.shape[1]+1)
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.15, lw=0)
            ax.plot(x, y.mean(0), '-' if cl else '--', color=color, lw=1.65, label=label)
        ax.set_xscale('log')
        ax.set_xticks([1, 2, 5, 10, 20, 40], labels=['1','2','5','10','20','40'])
        ax.set_xlabel('Epoch', fontsize=9, labelpad=2)
        ax.set_title(title, fontsize=10, weight='bold')
        ax.grid(axis='y', color='#dce1e5', lw=.65)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8, length=2)
    axes[0].set_ylabel('Validation NDCG@20', fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4,
               frameon=False, fontsize=9)
    fig.subplots_adjust(left=.10, right=.99, top=.88, bottom=.30, wspace=.24)
    fig.savefig(OUT / 'figures/validation.pdf', metadata={'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    gains, results, history = verify()
    main_table(results)
    paired(gains)
    plot(history)
