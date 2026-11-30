"""Figures for report/REPORT.md, drawn from the evaluate.py JSONs in results/.

Run from the repository root:  python report/make_figures.py
"""
import glob
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE_AGENT_S = 72.46          # baseline planner, mean agent_s per episode, 32 workers on 4 GPUs
DEFAULT = dict(candidates=16, generate=16, execute=1, tau=.25)


def load(pattern):
    out = []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if d['sample_seed'] != 0 or len(d['episodes']) != 300:
            continue
        cfg = {**DEFAULT, **d['config']}
        mp = np.array([e['max_placed'] for e in d['episodes']])
        out.append((cfg, mp.mean(), mp.std(ddof=1)/np.sqrt(len(mp)), np.mean([e['agent_s'] for e in d['episodes']])/BASE_AGENT_S))
    return out


runs = load('results/*/*.goal.*.json')


def pick(**want):
    """Runs whose config matches `want` on the listed keys and uses no other planner option."""
    rows = {}
    for cfg, m, se, r in runs:
        if any(cfg.get(k) != v for k, v in want.items()):
            continue
        if any(k in cfg for k in ('stall', 'lookahead')) or ('n_steps' in cfg) != ('n_steps' in want):
            continue
        rows[cfg['candidates']] = (r, m, se)
    return sorted(rows.items())


C = dict(blue='#2f6fb0', orange='#d9822b', green='#3a8f5c', grey='#777777')
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
series = [
    ('path score, replan every block', dict(score='path', execute=1, dwell=None, skip=None), C['blue'], 'o'),
    ('path + dwell + skip, replan every block', dict(score='path', execute=1, dwell=24, skip=2), C['green'], 's'),
    ('path + dwell + skip, replan every 2 blocks', dict(score='path', execute=2, dwell=24, skip=2), C['orange'], 'D'),
]
for label, want, color, marker in series:
    rows = pick(**want)
    x, y, se = (np.array([v[i] for _, v in rows]) for i in range(3))
    ax.errorbar(x, y, yerr=se, color=color, marker=marker, ms=5, lw=1.6, capsize=2, label=label)
    for (n, (r, m, _)) in rows:
        ax.annotate(str(n), (r, m), textcoords='offset points', xytext=(5, -11), fontsize=7.5, color=color)
base = [m for cfg, m, se, r in runs if cfg == DEFAULT][0]
ax.scatter([1], [base], color='black', marker='*', s=130, zorder=5, label='baseline planner (16 candidates)')
ax.axhline(1.71, color=C['grey'], lw=.9, ls=':')
ax.text(.12, 1.725, 'full performance marks (1.71)', fontsize=7.5, color=C['grey'])
ax.axvline(3, color=C['grey'], lw=.9, ls='--')
ax.text(2.96, 1.62, 'compute limit (3×)', fontsize=7.5, color=C['grey'], rotation=90, ha='right', va='bottom')
ax.set_xlabel('agent compute per episode, relative to the baseline planner')
ax.set_ylabel('mean boxes stacked (300 scenes, sample seed 0)')
ax.set_xlim(0, 3.15)
ax.grid(alpha=.25)
ax.legend(fontsize=8, loc='lower right', frameon=False)
ax.set_title('Score vs. compute (labels: number of candidates; bars: ±1 s.e.)', fontsize=9.5)
fig.tight_layout()
fig.savefig('report/fig_compute.png')
for label, want, _, _ in series:
    print(label, [(n, round(r, 2), round(m, 3)) for n, (r, m, _) in pick(**want)])
