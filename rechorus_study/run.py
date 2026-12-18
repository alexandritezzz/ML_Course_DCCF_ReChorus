"""六模型、双数据集、三种子实验。默认单卡串行，完成标记和断点独立到每组。"""
import argparse
import fcntl
import itertools
import subprocess
import sys
from importlib.metadata import version

from audit import audit, completed
from graph import prepare
from protocol import DATASETS, HERE, INITIAL, MODELS, SEEDS, SRC, check, digest, options, read_json, write_json

# 仅兼容两次验证分数复用修复前的指定版本。旧 job.json 和 last.pt 仍相互绑定。
ORIGINAL_WORKER = 'a575bf2b6e4bdd0e328b7d82ecd5c8411123b5f1d454151d119e8b01c0d62b3e'
CACHED_WORKER = 'a954cdbfdcf2db9681608bbd9cf2c3ce9764ff40e1d9a9e80892c6fd9869a26c'
SELECTED_WORKER = '2b8dbfa2052dcb103a925c1aad653536eca8b699b475d32bedba9358f23a5917'


def compatible(saved, current):
    if saved == current:
        return True
    sources = current['sources']
    if sources['worker.py'] != SELECTED_WORKER:
        return False
    return any(saved == dict(current, sources={**sources, 'worker.py': version_id})
               for version_id in (ORIGINAL_WORKER, CACHED_WORKER))


def parse_args(initial=False):
    models = (INITIAL,) if initial else tuple(MODELS)
    parser = argparse.ArgumentParser(description='旧版 DCCF 初始嵌入正则，双数据集三种子。' if initial else __doc__)
    parser.add_argument('action', choices=('plan', 'prepare', 'train', 'status', 'report', 'all'))
    parser.add_argument('--datasets', choices=DATASETS, nargs='+', default=list(DATASETS))
    parser.add_argument('--models', choices=models, nargs='+', default=list(models))
    parser.add_argument('--seeds', type=int, choices=SEEDS, nargs='+', default=list(SEEDS))
    parser.add_argument('--gpu', default='0', help='单张物理 GPU 编号')
    parser.add_argument('--tag', default='main', help='结果目录名，相同名称继续原实验')
    parser.add_argument('--pilot', type=int, help='仅供验证的轮数上限，输出自动隔离')
    parser.add_argument('--pause-at', type=int, default=0, help='当前任务完成指定轮次后暂停队列')
    args = parser.parse_args()
    if not args.gpu.isdecimal() or not args.tag.replace('-', '').replace('_', '').isalnum():
        parser.error('GPU 需为非负整数，tag 仅允许字母、数字、下划线与短横线')
    if args.pilot is not None and not 1 <= args.pilot < 100:
        parser.error('--pilot 应为 1 至 99')
    if not 0 <= args.pause_at < (args.pilot or 100):
        parser.error('--pause-at 必须小于轮数上限')
    return args


def specification(args, inputs, dataset, variant, seed):
    opts = options(dataset, variant, seed, args.gpu, args.pilot or 100)
    files = [HERE / f'{s}.py' for s in ('protocol', 'worker', 'observer')]
    files += [SRC / s for s in ('main.py', 'helpers/BaseRunner.py', 'models/BaseModel.py',
                                'models/general/LightGCN.py', f"models/general/{opts['model_name']}.py")]
    return dict(dataset=dataset, variant=variant, seed=seed, options=opts,
                sources={p.name: digest(p) for p in files}, inputs=digest(inputs / 'ready.json'),
                python=sys.version, packages={p: version(p) for p in ('torch', 'numpy', 'pandas', 'scipy')})


def check_existing(root, args):
    """独立分块也要遵守同一个实验口径，不能在同一目录混入旧代码或不同参数的结果。"""
    for path in root.glob('*/seed*/*/job.json'):
        job = read_json(path)
        dataset = job['dataset']
        inputs = root / 'input' / DATASETS[dataset]
        current = specification(args, inputs, dataset, job['variant'], job['seed'])
        check(compatible(job, current), f'{path} 配置、源码或环境发生变化，请用新 --tag')


def train(folder, inputs, job, pause, lock):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / 'job.json'
    if manifest.exists():
        check(compatible(read_json(manifest), job), f'{folder} 配置、代码或环境已变化，请用新 --tag')
    else:
        write_json(manifest, job)
    if completed(folder):
        print('已核验，跳过', folder, flush=True)
        return
    if not (folder / 'evaluation.json').exists():
        print('续跑' if (folder / 'last.pt').exists() else '开始', folder, flush=True)
        command = [sys.executable, '-B', str(HERE / 'worker.py'), str(folder), str(pause)]
        # 父进程意外退出时，子进程仍持有目录锁，避免另一队列覆盖同一任务。
        with (folder / 'console.log').open('ab') as console:
            result = subprocess.run(command, stdout=console, stderr=subprocess.STDOUT,
                                    pass_fds=(lock.fileno(),))
        if result.returncode == 75:
            print('已按计划暂停。去掉 --pause-at 重发命令即可继续。')
            raise SystemExit(0)
        if result.returncode:
            raise RuntimeError(f"训练中断，请查阅 {folder / 'console.log'}\n" +
                               (folder / 'console.log').read_text(errors='replace')[-1400:])
    audit(folder, inputs)
    print('完成', folder.name, read_json(folder / 'evaluation.json')['scores']['test'], flush=True)


def main(initial=False):
    args = parse_args(initial)
    base = HERE / 'results'
    if initial:
        base = base / 'old-initial'
    root = base / '.pilots' / args.tag / str(args.pilot) if args.pilot else base / args.tag
    print('实验目录', root, flush=True)
    # 优先形成同数据、同种子的六组配对。只对训练应用筛选，汇总始终覆盖整个实验目录。
    jobs = list(itertools.product(dict.fromkeys(args.seeds), dict.fromkeys(args.datasets),
                                  dict.fromkeys(args.models)))
    if args.action in ('plan', 'status'):
        for seed, dataset, variant in jobs:
            folder = root / dataset / f'seed{seed}' / variant
            if args.action == 'plan':
                print(dataset, seed, variant, options(dataset, variant, seed, args.gpu, args.pilot or 100))
            else:
                progress = folder / 'progress.json'
                epoch = read_json(progress)['epoch'] if progress.exists() else 0
                print(dataset, seed, variant, '已完成' if (folder / 'done.json').exists() else '待完成', epoch)
        print(len(jobs), '组')
        return

    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action in ('prepare', 'train', 'all'):
            inputs = {key: prepare(root, key) for key in dict.fromkeys(args.datasets)}
            if args.action == 'prepare':
                return
            check_existing(root, args)
            for seed, dataset, variant in jobs:
                job = specification(args, inputs[dataset], dataset, variant, seed)
                train(root / dataset / f'seed{seed}' / variant, inputs[dataset], job,
                      args.pause_at, lock)
        if args.action in ('report', 'all'):
            from analysis import summarize
            summarize(root, pilot=args.pilot, models=(INITIAL,) if initial else MODELS)


if __name__ == '__main__':
    main()
