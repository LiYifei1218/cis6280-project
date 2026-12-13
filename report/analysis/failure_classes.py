"""Stage rates, failure classes, stage times and paired MPPI-vs-no-refinement deltas (REPORT.md,
Problem and Analysis sections), from the evaluate.py JSONs in results/.

Classes (a partition): success = four boxes stacked at the end; stack lost = final count below the
peak; out of time = last placement within 450 steps of the horizon; stall = everything else.
Run from the repository root:  python report/analysis/failure_classes.py
"""
import collections
import glob
import json

import numpy as np

H = 1795
RUNS = {
    'baseline planner': 'results/baselines-official-w32/*policy.goal.*.json',
    'no refinement': 'results/planner-5090-full-gamma098/fixed/*.json',
    'final (MPPI)': 'results/planner-5090-full-gamma098/mppi/*.json',
}


def load(pattern):
    out = {}
    for f in glob.glob(pattern):
        d = json.load(open(f))
        out.update({(d['sample_seed'], e['scene_seed']): e for e in d['episodes']})
    return out


def classify(e):
    if e['success']:
        return 'success'
    if e['final_count'] < e['max_placed']:
        return 'stack lost'
    if e['stage_steps'] and e['stage_steps'][-1] > H - 450:
        return 'out of time'
    return 'stall'


def left(e):
    return H - (e['stage_steps'][-1] if e['stage_steps'] else 0)


E = {name: load(p) for name, p in RUNS.items()}
for name, eps in E.items():
    v = list(eps.values()); n = len(v)
    mp = np.array([e['max_placed'] for e in v])
    cls = collections.Counter(classify(e) for e in v)
    durs = [[] for _ in range(4)]
    for e in v:
        prev = 0
        for i, s in enumerate(e['stage_steps'][:4]):
            durs[i].append(s - prev); prev = s
    best = collections.defaultdict(int)
    for (_, scene), e in eps.items():
        best[scene] = max(best[scene], e['max_placed'])
    print(f'{name} ({n} episodes): mean {mp.mean():.3f}, reached >=1..4 '
          + ' / '.join(f'{(mp >= k).mean():.3f}' for k in (1, 2, 3, 4))
          + ', classes ' + ', '.join(f'{k} {cls[k]/n:.1%}' for k in ('stall', 'stack lost', 'out of time', 'success'))
          + f", mean final count {np.mean([e['final_count'] for e in v]):.2f}"
          + ', median stage steps ' + ' / '.join(f'{np.median(d):.0f}' for d in durs)
          + f', best of 3 seeds per scene {np.mean(list(best.values())):.2f}'
          + f", episodes with a ground fall {np.mean([e['ground_falls'] > 0 for e in v]):.1%}")
    stalls = [e for e in v if classify(e) == 'stall']
    placed = [e for e in stalls if e['stage_steps']]
    print(f'  stalls: {len(stalls)}, of which {len(stalls) - len(placed)} never placed a box; median steps left '
          f'after the last placement (stalls with >= 1 box): {np.median([left(e) for e in placed]):.0f}')


def paired(a, b, f):
    d = np.array([f(E[a][k]) - f(E[b][k]) for k in E[b]], float)
    return f'{d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(len(d)):.3f}'


print('final (MPPI) minus no refinement, paired on (sample seed, scene):')
for k in (1, 2, 3, 4):
    print(f'  reached >= {k}:', paired('final (MPPI)', 'no refinement', lambda e: e['max_placed'] >= k))
print('  stack lost:', paired('final (MPPI)', 'no refinement', lambda e: classify(e) == 'stack lost'))
print('  ground fall:', paired('final (MPPI)', 'no refinement', lambda e: e['ground_falls'] > 0))
