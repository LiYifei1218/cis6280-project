"""Selection-adjusted estimate of the MPPI gain (REPORT.md, Disclosures).

Four refinement variants were compared on the official seeds (900 episodes each, paired with the
no-refinement config on (sample_seed, scene_seed)). Picking the best of four overstates its gain,
so we shrink the four gains toward their mean (empirical Bayes, normal-normal model):
    tau2 = max(0, var(g) - mean(se^2)),   g_i_shrunk = mean(g) + tau2/(tau2 + se_i^2) * (g_i - mean(g)).
Run from the repository root:  python report/analysis/selection_adjust.py
"""
import glob
import json

import numpy as np

D = 'results/planner-5090-full-gamma098'


def episodes(name):
    out = {}
    for f in glob.glob(f'{D}/{name}/*.json'):
        d = json.load(open(f))
        out.update({(d['sample_seed'], e['scene_seed']): e['max_placed'] for e in d['episodes']})
    return out


ref = episodes('fixed')
names = ['discount', 'cem16', 'cem32', 'mppi']
g, se = [], []
for n in names:
    e = episodes(n)
    diff = np.array([e[k] - ref[k] for k in ref])
    g.append(diff.mean()); se.append(diff.std(ddof=1)/np.sqrt(len(diff)))
g, se = np.array(g), np.array(se)
tau2 = max(0., g.var(ddof=1) - (se**2).mean())
shrunk = g.mean() + tau2/(tau2 + se**2)*(g - g.mean())
for n, a, s, b in zip(names, g, se, shrunk):
    print(f'{n:9s} gain {a:+.3f} ± {s:.3f}  shrunk {b:+.3f}')
base = np.mean(list(ref.values()))
print(f'no refinement {base:.3f}; selection-adjusted MPPI score {base + shrunk[-1]:.3f}')
