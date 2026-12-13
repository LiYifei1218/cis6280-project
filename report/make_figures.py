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
    for f in sorted(glob.glob(pattern, recursive=True)):
        d = json.load(open(f))
        if d['sample_seed'] != 0 or len(d['episodes']) != 300:
            continue
        cfg = {**DEFAULT, **d['config']}
        mp = np.array([e['max_placed'] for e in d['episodes']])
        out.append((cfg, mp.mean(), mp.std(ddof=1)/np.sqrt(len(mp)), np.mean([e['agent_s'] for e in d['episodes']])/BASE_AGENT_S))
    return out


runs = load('results/**/*.goal.*.json')


def pick(**want):
    """Runs whose config matches `want` on the listed keys and uses no other planner option."""
    rows = {}
    for cfg, m, se, r in runs:
        if any(cfg.get(k) != v for k, v in want.items()):
            continue
        if any(k in cfg for k in ('stall', 'lookahead')) or ('n_steps' in cfg) != ('n_steps' in want):
            continue
        if cfg['tau'] != .25 or cfg.get('optimizer', 'none') != 'none' or 'noise_scale' in cfg:
            continue  # the tau-0.15 / refinement runs are plotted as their own series below
        rows[cfg['candidates']] = (r, m, se)
    return sorted(rows.items())


C = dict(blue='#2f6fb0', orange='#d9822b', green='#3a8f5c', purple='#7b4fa0', grey='#777777')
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
# Final planner family: tau 0.15, path + dwell + skip, execute 2, with MPPI refinement
# (0 rounds = no refinement). Labels: candidates, rounds.
mppi = {}
for cfg, m, se, r in runs:
    opt = cfg.get('optimizer', 'none')
    if (opt in ('mppi', 'none') and cfg.get('tau') == .15 and cfg.get('score') == 'path'
            and cfg.get('dwell') == 24 and cfg.get('skip') == 2 and cfg.get('execute') == 2
            and cfg.get('n_steps', 10) == 10 and cfg.get('gamma', 1.) == 1.
            and not cfg.get('adaptive_execute', False) and 'noise_scale' not in cfg):
        # setdefault: the first file in sorted order wins, i.e. the same-session run in
        # results/planner-5090-full-gamma098 rather than the older results/tau015-official-4gpu.
        mppi.setdefault((cfg['candidates'], cfg.get('refine_iters', 2) if opt == 'mppi' else 0), (r, m, se))
rows = sorted(mppi.items(), key=lambda kv: kv[1][0])
if rows:
    x, y, se = (np.array([v[i] for _, v in rows]) for i in range(3))
    ax.errorbar(x, y, yerr=se, color=C['purple'], marker='^', ms=6, lw=1.6, capsize=2, ls='--',
                label='+ τ 0.15 + MPPI refinement, every 2 blocks (final)')
    for (n, it), (r, m, _) in rows:
        ax.annotate(f'{n}, ' + (f'{it} round' + ('s' if it > 1 else '') if it else 'no refinement'), (r, m), textcoords='offset points',
                    xytext=(-12, 7), fontsize=7.5, color=C['purple'], ha='right')
print('mppi', [(k, round(v[0], 2), round(v[1], 3)) for k, v in rows])
base = [m for cfg, m, se, r in runs if cfg == DEFAULT][0]
ax.scatter([1], [base], color='black', marker='*', s=130, zorder=5, label='baseline planner (16 candidates)')
ax.axhline(1.71, color=C['grey'], lw=.9, ls=':')
ax.text(.12, 1.73, 'full performance marks (1.71)', fontsize=7.5, color=C['grey'])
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
