#!/usr/bin/env python3
"""Run named planner experiments through the existing benchmark evaluator.

Defaults to a two-scene, one-seed, one-GPU smoke evaluation. Use --dry-run to
inspect commands without loading models or creating outputs. Runs are serial
across configurations; the evaluator parallelizes episodes across GPUs.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def load_configs(path, suite, names=None):
    spec = json.loads(Path(path).read_text())
    chosen = names if names else spec['suites'][suite]
    configs = {}
    for name in chosen:
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in name):
            raise ValueError(f'Invalid experiment name: {name!r}')
        configs[name] = {**spec['base'], **spec['experiments'][name]}
    return configs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', type=Path, default=ROOT/'experiments/planner_variants.json')
    p.add_argument('--suite', default='all', help='Suite name in the manifest: all, full_eval, temporal, refinement')
    p.add_argument('--names', nargs='+', help='Explicit experiment names, overriding --suite')
    p.add_argument('--policy', default='checkpoints/policy/df-smwm-c1-sigma04/policy.pt')
    p.add_argument('--world-model', default='checkpoints/jepa/smwm-c3/model.pt')
    p.add_argument('--goals', default='dataset/goals/scripted-val300-every80/goals.npz')
    p.add_argument('--scenes', type=int, default=2)
    p.add_argument('--sample-seeds', nargs='+', type=int, default=[0])
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--videos', type=int, default=0)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.scenes < 1 or args.workers < 1 or args.videos < 0:
        p.error('scenes/workers must be positive and videos must be nonnegative')
    try:
        configs = load_configs(args.manifest, args.suite, args.names)
    except (ValueError, KeyError, OSError) as e:
        p.error(str(e))
    # All relative model/output paths are rooted at the repository, as in the documented commands.
    for name, config in configs.items():
        command = [sys.executable, '-m', 'assignment.training.planning.evaluate', args.policy,
                   '--world-model', args.world_model, '--kind', 'goal', '--goals', args.goals,
                   '--scenes', str(args.scenes), '--target-count', '4', '--horizon', '1795',
                   '--sample-seeds', *map(str, args.sample_seeds), '--gpus', args.gpus,
                   '--workers', str(args.workers), '--videos', str(args.videos),
                   '--configs', json.dumps(config, separators=(',', ':')),
                   '--out-dir', str(args.out_dir/name)]
        print(f'[{name}] {shlex.join(command)}', flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
