#!/usr/bin/env python3
"""Summarize a run_planner_experiments output directory, pooling episodes across seeds."""
import argparse
import json
from pathlib import Path
import statistics


def collect(root):
    rows = {}
    for folder in sorted(Path(root).iterdir()):
        if not folder.is_dir():
            continue
        reports = [json.loads(path.read_text()) for path in sorted(folder.glob('*.json'))]
        reports = [r for r in reports if 'episodes' in r and 'config' in r]
        if not reports:
            continue
        configs = {json.dumps(r['config'], sort_keys=True) for r in reports}
        tasks = {json.dumps(r['task'], sort_keys=True) for r in reports}
        if len(configs) != 1 or len(tasks) != 1:
            raise ValueError(f'{folder}: mixed configurations/tasks; use a fresh output directory per run')
        episodes = {}
        for report in reports:
            for ep in report['episodes']:
                key = (report['sample_seed'], ep['scene_seed'])
                if key in episodes:
                    raise ValueError(f'{folder}: duplicate seed/scene {key}; use a fresh output directory')
                episodes[key] = ep
        rows[folder.name] = episodes
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out_dir', type=Path)
    args = p.parse_args()
    rows = collect(args.out_dir)
    if not rows:
        p.error('no evaluator reports found in experiment subdirectories')
    baseline = rows.get('baseline')
    print('experiment\tepisodes\tmean_boxes\tagent_s/episode\tcompute/baseline\tmean_selected_window')
    for name, episodes in rows.items():
        boxes = statistics.mean(e['max_placed'] for e in episodes.values())
        agent_s = statistics.mean(e['agent_s'] for e in episodes.values())
        ratio = 'n/a'
        if baseline and episodes.keys() == baseline.keys():
            base_s = statistics.mean(e['agent_s'] for e in baseline.values())
            if base_s > 0:
                ratio = f'{agent_s/base_s:.3f}'
        hist = [e.get('planning', {}).get('execution_window_hist', {}) for e in episodes.values()]
        count = sum(sum(h.values()) for h in hist)
        mean_window = (f'{sum(sum(int(k)*v for k, v in h.items()) for h in hist)/count:.2f}'
                       if count else 'n/a')
        print(f'{name}\t{len(episodes)}\t{boxes:.4f}\t{agent_s:.2f}\t{ratio}\t{mean_window}')
    if baseline is None:
        print('Run the baseline with the same scenes, seeds, GPUs and workers for compute ratios.')


if __name__ == '__main__':
    main()
