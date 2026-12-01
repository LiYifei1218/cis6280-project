"""Larger-font figures for the presentation, from the evaluate.py JSONs in results/.

Run from the repository root:  python report/make_slide_figures.py
"""
import glob
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE_AGENT_S = 72.46
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, RED, GREY = '#2f6fb0', '#990a1a', '#777777'


def episodes(pattern):
    return [e for f in sorted(glob.glob(pattern)) for e in json.load(open(f))['episodes']]


# score vs. compute, 300 scenes x seed 0, path + dwell + skip
rows = {1: {}, 2: {}}
for f in glob.glob('results/*/*.goal.*.json'):
    d = json.load(open(f))
    c = d['config']
    if d['sample_seed'] != 0 or len(d['episodes']) != 300 or c.get('score') != 'path' or c.get('dwell') != 24 or c.get('skip') != 2:
        continue
    if any(k in c for k in ('stall', 'lookahead', 'n_steps')) or c.get('execute', 1) not in rows or c.get('tau', .25) != .25:
        continue
    mp = np.array([e['max_placed'] for e in d['episodes']])
    rows[c.get('execute', 1)][c['candidates']] = (np.mean([e['agent_s'] for e in d['episodes']])/BASE_AGENT_S, mp.mean(), mp.std(ddof=1)/np.sqrt(len(mp)))
fig, ax = plt.subplots(figsize=(6.4, 4.3), dpi=200)
for ex, color, marker, label in ((1, BLUE, 'o', 'replan every block'), (2, RED, 'D', 'replan every 2 blocks')):
    pts = sorted(rows[ex].items())
    x, y, se = (np.array([v[i] for _, v in pts]) for i in range(3))
    ax.errorbar(x, y, yerr=se, color=color, marker=marker, ms=7, lw=2.2, capsize=3, label=label)
    for n, (r, m, _) in pts:
        ax.annotate(str(n), (r, m), textcoords='offset points', xytext=(7, -15), fontsize=11, color=color)
ax.scatter([1], [1.407], color='black', marker='*', s=260, zorder=5, label='baseline planner')
ax.axvline(3, color=GREY, lw=1.2, ls='--')
ax.text(2.95, 1.45, 'compute limit 3×', color=GREY, rotation=90, ha='right', va='bottom', fontsize=11)
ax.set_xlabel('compute relative to the baseline planner')
ax.set_ylabel('mean boxes stacked')
ax.set_xlim(0, 3.15)
ax.set_ylim(1.3, 2.75)
ax.grid(alpha=.25)
ax.legend(frameon=False, loc='upper left', fontsize=11, title='labels = number of candidates', title_fontsize=10)
fig.tight_layout()
fig.savefig('report/fig_slide_compute.png')

# episodes reaching each stage, official 900 episodes
fig, ax = plt.subplots(figsize=(6.4, 4.3), dpi=200)
sets = (('no planning', 'results/baselines-official-w32/*.df.*.json', '#bbbbbb'),
        ('baseline planner', 'results/baselines-official-w32/*.goal.*.json', BLUE),
        ('ours', 'results/official-final-c256-e2/*.json', RED))
for i, (label, pattern, color) in enumerate(sets):
    mp = np.array([e['max_placed'] for e in episodes(pattern)])
    frac = [100*(mp >= k).mean() for k in (1, 2, 3, 4)]
    bars = ax.bar(np.arange(4)+(i-1)*.27, frac, .25, color=color, label=f'{label} (mean {mp.mean():.2f})')
    for b, v in zip(bars, frac):
        ax.text(b.get_x()+b.get_width()/2, v+1.5, f'{v:.0f}', ha='center', fontsize=10, color=color if i else '#777777')
ax.set_xticks(range(4), ['≥ 1 box', '≥ 2 boxes', '≥ 3 boxes', 'all 4'])
ax.set_ylabel('% of 900 episodes')
ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=11)
fig.tight_layout()
fig.savefig('report/fig_slide_stages.png')
print({k: sorted(v) for k, v in rows.items()})
