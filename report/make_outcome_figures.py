"""Outcome and failure-case figures (01-11) for the report and slides, drawn from the evaluate.py JSONs.

Everything is computed from the result JSONs in results/; the only hard-coded numbers are the staff
baselines (1.27 / 1.41), the full-marks line (1.71), the horizon (1795) and the scripted reference
pace (boxes placed at steps 288 / 642 / 1027 / 1454). No GPU, no simulator.

Agents (official setting, 300 validation scenes x sample seeds 0/2/3 = 900 episodes each):
  no planning       results/baselines-official-w32/*policy.df.*
  baseline planner  results/baselines-official-w32/*policy.goal.*
  ours w/o refine   results/planner-5090-full-gamma098/fixed   (path + dwell + skip, 256 cand., exec 2, tau .15)
  ours (MPPI)       results/planner-5090-full-gamma098/mppi    (final config)
Compute ratios divide mean agent_s by the baseline-planner run of the same session: the official
baseline run (72.46 s) for no planning / baseline, the full-evaluation run's baseline
(results/planner-5090-full-gamma098/baseline, 74.92 s) for the two configs of ours.

Episode classes (a partition): success = success flag; stack lost = final_count < max_placed;
out of time = last placement after step 1795 - 450; stall = everything else.
Paired differences are over (sample_seed, scene_seed); s.e. = std(ddof=1) / sqrt(n).

Run from the repository root:  python report/make_outcome_figures.py
Output: report/figures/01_*.png ... 11_*.png
"""
import collections
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

OUT = 'report/figures'
H = 1795
OOT = 450
STAFF = {'no planning': 1.27, 'baseline planner': 1.41}
FULL_MARKS = 1.71
PACE = (288, 642, 1027, 1454)

AGENTS = {  # key: (label, pattern, colour)
    'none': ('no planning', 'results/baselines-official-w32/*policy.df.*.json', '#9e9e9e'),
    'base': ('baseline planner', 'results/baselines-official-w32/*policy.goal.*.json', '#2f6fb0'),
    'fixed': ('ours w/o refinement', 'results/planner-5090-full-gamma098/fixed/*.json', '#e08a2c'),
    'mppi': ('ours, final (MPPI)', 'results/planner-5090-full-gamma098/mppi/*.json', '#990a1a'),
}
SAME_SESSION_BASE = 'results/planner-5090-full-gamma098/baseline/*.json'
RATIO_DENOM = {'none': 'official', 'base': 'official', 'fixed': 'session', 'mppi': 'session'}
CLASSES = ('success', 'out of time', 'stack lost', 'stall')
CLASS_COL = {'success': '#3a8f5c', 'stall': '#c4a23a', 'stack lost': '#7b4fa0', 'out of time': '#44aa99'}  # teal: not an agent colour
INK, MUTED = '#222222', '#666666'


def signed(x, fmt='+.2f'):
    """Format with a typographic minus sign (U+2212)."""
    return format(x, fmt).replace('-', '\u2212')
ALL900 = '300 scenes × seeds 0/2/3 (900 episodes per agent)'

plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10, 'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5, 'legend.fontsize': 9.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#555555', 'axes.titleweight': 'bold', 'savefig.dpi': 200, 'figure.dpi': 100,
})


def load(pattern):
    """{(sample_seed, scene_seed): episode} over every JSON matching pattern."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        for e in d['episodes']:
            out[(d['sample_seed'], e['scene_seed'])] = e
    assert out, pattern
    return out


def classify(e):
    if e['success']:
        return 'success'
    if e['final_count'] < e['max_placed']:
        return 'stack lost'
    if e['stage_steps'] and e['stage_steps'][-1] > H - OOT:
        return 'out of time'
    return 'stall'


def se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1)/np.sqrt(len(x))


def pse(p, n):
    return np.sqrt(p*(1-p)/n)


def arr(eps, field, keys=None):
    keys = sorted(eps) if keys is None else keys
    return np.array([eps[k][field] for k in keys], float)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', path)


def grid(ax, axis='y'):
    ax.grid(axis=axis, color='#dddddd', lw=.8)
    ax.set_axisbelow(True)


os.makedirs(OUT, exist_ok=True)
E = {k: load(p) for k, (_, p, _) in AGENTS.items()}
E_ss = load(SAME_SESSION_BASE)
KEYS = sorted(set.intersection(*(set(v) for v in E.values())))
assert len(KEYS) == 900, len(KEYS)
SEEDS = sorted({s for s, _ in KEYS})
SCENES = sorted({c for _, c in KEYS})
LAB = {k: v[0] for k, v in AGENTS.items()}
COL = {k: v[2] for k, v in AGENTS.items()}
denom = {'official': arr(E['base'], 'agent_s').mean(), 'session': arr(E_ss, 'agent_s').mean()}
AGS = {k: arr(E[k], 'agent_s').mean() for k in AGENTS}
RATIO = {k: AGS[k]/denom[RATIO_DENOM[k]] for k in AGENTS}
MP = {k: arr(E[k], 'max_placed', KEYS) for k in AGENTS}
CLS = {k: [classify(E[k][key]) for key in KEYS] for k in AGENTS}
print('agent_s denominators', {k: round(v, 2) for k, v in denom.items()}, 'ratios', {k: round(v, 2) for k, v in RATIO.items()})

# ---------------------------------------------------------------- 01 official results
fig, ax = plt.subplots(figsize=(8.2, 4.8))
markers = {0: 'o', 2: 's', 3: '^'}
for i, k in enumerate(AGENTS):
    m = MP[k].mean()
    ax.bar(i, m, .5, color=COL[k], alpha=.9, zorder=2)
    ax.errorbar(i, m, yerr=se(MP[k]), color=INK, capsize=4, lw=1.4, zorder=4)
    for j, s in enumerate(SEEDS):  # per-seed means beside the bar, clear of the error bar
        v = np.mean([E[k][key]['max_placed'] for key in KEYS if key[0] == s])
        ax.scatter(i + .32 + .075*j, v, marker=markers[s], s=30, facecolor='white', edgecolor=INK, lw=1, zorder=5,
                   label=f'sample seed {s}' if i == 0 else None)
    diff = MP[k] - MP['base']
    extra = '' if k == 'base' else f'\n{signed(diff.mean())} ± {se(diff):.2f} vs base'
    ax.text(i, max(m + .12, FULL_MARKS + .08), f'{m:.3f}{extra}\n{RATIO[k]:.2f}× compute', ha='center', va='bottom',
            fontsize=9.5, color=INK)
for y, lab, ls, c in ((STAFF['no planning'], 'staff no planning 1.27', ':', '#7a7a7a'),
                      (STAFF['baseline planner'], 'staff baseline planner 1.41', ':', COL['base']),
                      (FULL_MARKS, 'full performance marks 1.71', '--', INK)):
    ax.axhline(y, color=c, ls=ls, lw=1.3, zorder=3)
    ax.text(3.62, y, lab, va='center', ha='left', fontsize=9, color=c)
ax.set_xticks(range(4), [LAB[k] for k in AGENTS])
ax.set_xlim(-.5, 3.58)
ax.set_ylim(0, 3.55)
ax.set_ylabel('mean boxes stacked (max placed per episode)')
ax.set_title(f'Official results, {ALL900}', loc='left')
grid(ax)
ax.legend(frameon=False, loc='upper left', ncol=3, fontsize=9)
fig.text(.01, -.03, 'Bars: mean of 900 episodes ± 1 s.e.; open markers right of each bar: per-seed means. Diffs paired on (seed, scene). '
         'Compute = mean agent_s / baseline planner\nof the same session (72.46 s official run for the first two, '
         f'{denom["session"]:.2f} s full-evaluation run for ours); 32 workers, 4× RTX 5090.', fontsize=9, color=MUTED, va='top')
save(fig, '01_official_results.png')

# ---------------------------------------------------------------- 02 stage reach rates
fig, ax = plt.subplots(figsize=(8.6, 4.6))
w = .2
for i, k in enumerate(AGENTS):
    fr = np.array([(MP[k] >= s).mean() for s in (1, 2, 3, 4)])
    x = np.arange(4) + (i - 1.5)*w
    ax.bar(x, 100*fr, w*.92, color=COL[k], label=f'{LAB[k]} (mean {MP[k].mean():.2f})', zorder=2)
    ax.errorbar(x, 100*fr, yerr=100*pse(fr, len(KEYS)), fmt='none', ecolor=INK, capsize=2, lw=.9, zorder=3)
    for xx, v in zip(x, fr):
        ax.text(xx, 100*v + 2.2, f'{100*v:.0f}', ha='center', fontsize=9, color=INK)
ax.set_xticks(range(4), ['≥ 1 box', '≥ 2 boxes', '≥ 3 boxes', 'all 4 boxes'])
ax.set_ylabel('% of episodes reaching the stage (± 1 s.e.)')
ax.set_ylim(0, 108)
ax.set_title(f'Stage reach rates, {ALL900}', loc='left')
grid(ax)
ax.legend(frameon=False, loc='upper right', fontsize=9.5)
save(fig, '02_stage_reach_rates.png')

# ---------------------------------------------------------------- 03 outcome classes
fig, ax = plt.subplots(figsize=(10.6, 5.2))
XS, BW = 1.45, .5  # bar spacing and width (room right of each bar for small-segment and hatch labels)
NEVER_LAB = 'stall, 0 boxes placed (hatched)'
for i, k in enumerate(AGENTS):
    xc = i*XS
    c = collections.Counter(CLS[k])
    never = sum(1 for key, cl in zip(KEYS, CLS[k]) if cl == 'stall' and E[k][key]['max_placed'] == 0)
    bottom = 0
    outside = []  # (segment centre, text) for segments too thin to hold a label
    for cl in CLASSES:
        v = 100*c[cl]/len(KEYS)
        ax.bar(xc, v, BW, bottom=bottom, color=CLASS_COL[cl], edgecolor='white', lw=1.5, zorder=2,
               label=cl if i == 0 else None)
        vn = 0
        if cl == 'stall':
            vn = 100*never/len(KEYS)
            ax.bar(xc, vn, BW, bottom=bottom, color='none', edgecolor='#5c4a10', hatch='///', lw=0, zorder=3,
                   label=NEVER_LAB if i == 0 else None)
            if vn > 0:
                ax.annotate(f'{vn:.0f}% of all\n= {100*never/c[cl]:.0f}% of stalls', (xc + BW/2, bottom + vn/2),
                            xytext=(xc + BW/2 + .06, bottom + vn/2), va='center', ha='left', fontsize=9,
                            color='#5c4a10', arrowprops=dict(arrowstyle='-', color='#5c4a10', lw=.7))
        if v >= 5:
            ax.text(xc, bottom + v/2 + (vn/2 if cl == 'stall' and v - vn > 8 else 0), f'{v:.0f}%',
                    ha='center', va='center', fontsize=9.5, color='white' if cl != 'stall' else INK,
                    fontweight='bold')
        elif v > 0:
            outside.append([bottom + v/2, f'{cl} {v:.1f}%', bottom + v/2])
        bottom += v
    # thin segments: dark label right of the bar with a leader line; spread labels at least 4.2 % apart
    for j in range(1, len(outside)):
        outside[j][2] = max(outside[j][2], outside[j - 1][2] + 4.2)
    for yseg, txt, ylab in outside:
        ax.annotate(txt, (xc + BW/2, yseg), xytext=(xc + BW/2 + .08, max(ylab, 1.6)), va='center', ha='left',
                    fontsize=9, color=INK, arrowprops=dict(arrowstyle='-', color=MUTED, lw=.7))
ax.set_xticks(np.arange(4)*XS, [LAB[k] for k in AGENTS])
ax.set_xlim(-.45, 3*XS + 1.0)
ax.set_ylim(0, 100)
ax.set_ylabel('% of episodes')
ax.set_title(f'How episodes end, {ALL900}', loc='left')
h, l = ax.get_legend_handles_labels()
order = [l.index(x) for x in ('stall', NEVER_LAB, 'stack lost', 'out of time', 'success')]
ax.legend([h[j] for j in order], [l[j] for j in order], frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
fig.text(.01, -.02, 'success = 4 boxes stacked (success flag); stack lost = final count below peak; '
         f'out of time = last placement after step {H - OOT};\nstall = stack intact, time left, no further placement. '
         'Hatched: stalls with 0 boxes placed, labelled as a share of all 900 episodes and of the stalls.',
         fontsize=9, color=MUTED, va='top')
save(fig, '03_outcome_classes.png')

# ---------------------------------------------------------------- 04 distribution of max boxes
fig, ax = plt.subplots(figsize=(9.2, 4.6))
for i, k in enumerate(AGENTS):
    fr = np.array([(MP[k] == b).mean() for b in range(5)])
    x = np.arange(5) + (i - 1.5)*w
    ax.bar(x, 100*fr, w*.92, color=COL[k], label=f'{LAB[k]} (mean {MP[k].mean():.2f})', zorder=2)
    for xx, v in zip(x, fr):
        ax.text(xx, 100*v + 1.0, f'{100*v:.0f}', ha='center', fontsize=9, color=INK)
ax.set_xticks(range(5), [f'{b} box{"es" if b != 1 else ""}' for b in range(5)])
ax.set_xlabel('max boxes stacked in the episode')
ax.set_ylabel('% of episodes')
ax.set_ylim(0, max(100*(MP[k] == b).mean() for k in AGENTS for b in range(5)) + 8)
ax.set_title(f'Distribution of max boxes stacked, {ALL900}', loc='left')
grid(ax)
ax.legend(frameon=False, loc='upper right')
save(fig, '04_max_boxes_distribution.png')

# ---------------------------------------------------------------- 05 placement time
t = np.arange(H + 1)
fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True)
for b, ax in enumerate(axes, 1):
    for k, ls in (('base', '-'), ('fixed', '--'), ('mppi', '-')):
        st = np.array([E[k][key]['stage_steps'][b - 1] if len(E[k][key]['stage_steps']) >= b else np.inf for key in KEYS])
        cdf = (st[None, :] <= t[:, None]).mean(1)
        ax.plot(t, 100*cdf, color=COL[k], ls=ls, lw=1.8, label=LAB[k])
    ax.axvline(PACE[b - 1], color=INK, ls=':', lw=1.1)
    left = b > 1  # box 1: label right of the line, clear of the y axis
    ax.text(PACE[b - 1] + (-25 if left else 60), 62 if left else 22, f'scripted\npace {PACE[b - 1]}', fontsize=9, color=INK,
            va='bottom', ha='right' if left else 'left')
    ax.set_title(f'box {b} placed', loc='left')
    ax.set_xlim(0, H)
    ax.set_ylim(0, 100)
    ax.set_xlabel('environment step')
    grid(ax, 'both')
axes[0].set_ylabel('% of episodes that have placed it')
axes[0].legend(frameon=False, loc='center right', fontsize=9)
fig.suptitle(f'When each box gets placed (cumulative), {ALL900}', x=.01, ha='left', fontweight='bold', fontsize=11)
fig.tight_layout()
save(fig, '05_placement_time_cdf.png')

# ---------------------------------------------------------------- 06 episode timeline raster
rng = np.random.default_rng(0)
pick = [KEYS[j] for j in rng.choice(len(KEYS), 60, replace=False)]
pick.sort(key=lambda key: (E['mppi'][key]['max_placed'], -(E['mppi'][key]['stage_steps'] or [H])[0]))
fig, axes = plt.subplots(1, 2, figsize=(13, 13.5), sharey=True)
for ax, k in zip(axes, ('base', 'mppi')):
    cnt = collections.Counter()
    for row, key in enumerate(pick):
        e = E[k][key]
        cl = classify(e)
        cnt[cl] += 1
        st = e['stage_steps']
        last = st[-1] if st else 0
        ax.plot([0, last], [row, row], color='#c8c8c8', lw=1.6, solid_capstyle='butt', zorder=1)
        if cl != 'success':  # success episodes end at their last placement: no segment after it
            ax.plot([last, e['steps']], [row, row], color=CLASS_COL[cl], lw=3.2, solid_capstyle='butt', zorder=1)
        for s in st:
            ax.scatter(s, row, s=40, color=INK, zorder=3, marker='o', edgecolor='white', lw=.6)
        endm = {'success': '*', 'stack lost': 'v', 'out of time': '>', 'stall': 's'}[cl]
        ax.scatter(e['steps'] + 45, row, marker=endm, s=60 if cl == 'success' else 34, color=CLASS_COL[cl],
                   edgecolor=INK, lw=.5, zorder=3, clip_on=False)
    for p in PACE:
        ax.axvline(p, color=MUTED, ls=':', lw=1, zorder=0)
    ax.set_xlim(0, H + 75)
    ax.set_ylim(-1, len(pick))
    ax.set_xlabel('environment step  (dotted: scripted pace of boxes 1-4)')
    mean = np.mean([E[k][key]['max_placed'] for key in pick])
    ax.set_title(f'{LAB[k]}: mean {mean:.2f} boxes on these 60\n'
                 + ', '.join(f'{cl} {cnt[cl]}' for cl in ('success', 'stall', 'stack lost', 'out of time')),
                 loc='left', color=COL[k])
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
axes[0].set_yticks(range(len(pick)), [f'seed {s} · scene {c}' for s, c in pick], fontsize=9)
handles = [Line2D([], [], color='#c8c8c8', lw=2, label='before last placement'),
           Line2D([], [], color=INK, marker='o', ls='none', ms=7, label='box placed')]
handles += [Line2D([], [], color=CLASS_COL[cl], lw=3, marker={'stack lost': 'v', 'out of time': '>', 'stall': 's'}[cl],
                   mec=INK, mew=.5, ms=8, label=f'after last placement: {cl}') for cl in
            ('stall', 'stack lost', 'out of time')]
handles.append(Line2D([], [], color=CLASS_COL['success'], ls='none', marker='*', mec=INK, mew=.5, ms=11,
                      label='success (episode ends at the 4th placement)'))
fig.legend(handles=handles, frameon=False, loc='lower center', ncol=3, bbox_to_anchor=(.5, -.03), fontsize=9.5)
fig.text(.5, -.045, 'The stack-lost segment starts at the last placement, not when the stack fell (that step is not logged). '
         'End markers sit just right of the episode end.', ha='center', va='top', fontsize=9, color=MUTED)
fig.suptitle('Episode timelines: the same 60 random episodes (fixed RNG) from 300 scenes × seeds 0/2/3, '
             'rows sorted by the final planner\'s result', x=.01, ha='left', fontweight='bold', fontsize=11)
fig.tight_layout(rect=(0, .02, 1, .98))
save(fig, '06_episode_timelines.png')

# ---------------------------------------------------------------- 07 per-scene comparison
def per_scene(k):
    return np.array([np.mean([E[k][(s, c)]['max_placed'] for s in SEEDS]) for c in SCENES])


ps = {k: per_scene(k) for k in AGENTS}
d = ps['mppi'] - ps['base']
fig, ax = plt.subplots(figsize=(6.4, 6.0))
jit = np.random.default_rng(1).uniform(-.07, .07, (2, len(SCENES)))
for mask, col, lab in ((d > 0, COL['mppi'], f'final better: {(d > 0).sum()} scenes'),
                       (d < 0, COL['base'], f'baseline better: {(d < 0).sum()} scenes'),
                       (d == 0, None, f'tie: {(d == 0).sum()} scenes (hollow)')):
    if col is None:  # ties: hollow black markers (no agent colour)
        ax.scatter(ps['base'][mask] + jit[0, mask], ps['mppi'][mask] + jit[1, mask], s=20, facecolor='none',
                   edgecolor=INK, lw=.9, label=lab)
        continue
    ax.scatter(ps['base'][mask] + jit[0, mask], ps['mppi'][mask] + jit[1, mask], s=18, color=col, alpha=.75,
               edgecolor='white', lw=.4, label=lab)
ax.plot([0, 4], [0, 4], color=INK, lw=1, ls='--')
ax.text(3.2, 3.05, 'y = x', rotation=45, fontsize=9, color=INK)
ax.set_xlim(-.2, 4.2)
ax.set_ylim(-.2, 4.2)
ax.set_aspect('equal')
ax.set_xlabel('baseline planner: mean boxes per scene (3 seeds)')
ax.set_ylabel('ours, final (MPPI): mean boxes per scene (3 seeds)')
ax.set_title('Per-scene comparison, 300 scenes (mean over seeds 0/2/3)', loc='left')
grid(ax, 'both')
ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=1, loc='lower right', title=f'per-scene diff {signed(d.mean())} ± {se(d):.2f} (1 s.e.)',
          title_fontsize=9.5)
fig.text(.01, -.01, 'Points jittered by up to ±0.07 to show overlap; per-scene means take values in steps of 1/3.',
         fontsize=9, color=MUTED, va='top')
save(fig, '07_per_scene_scatter.png')

# ---------------------------------------------------------------- 08 sampling luck
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axes[0]
stats = {}
for i, k in enumerate(AGENTS):
    M = np.array([[E[k][(s, c)]['max_placed'] for s in SEEDS] for c in SCENES])
    rng_ = M.max(1) - M.min(1)
    fr = np.array([(rng_ == r).mean() for r in range(5)])
    x = np.arange(5) + (i - 1.5)*w
    ax.bar(x, 100*fr, w*.92, color=COL[k], label=f'{LAB[k]} (mean range {rng_.mean():.2f})', zorder=2)
    cc = np.corrcoef(M.T)
    stats[k] = dict(worst=M.min(1).mean(), mean=M.mean(), best=M.max(1).mean(),
                    se_w=se(M.min(1)), se_m=se(M.mean(1)), se_b=se(M.max(1)),
                    r=cc[np.triu_indices(3, 1)].mean())
ax.set_xticks(range(5), [str(r) for r in range(5)])
ax.set_xlabel('per-scene range across the 3 seeds (max − min boxes)')
ax.set_ylabel('% of 300 scenes')
ax.set_title('(a) Same scene, different seed: spread', loc='left')
grid(ax)
ax.legend(frameon=False, loc='upper right', fontsize=9)
ax = axes[1]
for i, k in enumerate(AGENTS):
    s_ = stats[k]
    ax.plot([i, i], [s_['worst'], s_['best']], color=COL[k], lw=2.4, zorder=1)
    for v, e_, m, lab in ((s_['worst'], s_['se_w'], 'v', 'worst of 3'), (s_['mean'], s_['se_m'], 'o', 'mean of 3'),
                          (s_['best'], s_['se_b'], '^', 'best of 3')):
        ax.errorbar(i, v, yerr=e_, fmt=m, color=COL[k], mec=INK, mew=.6, ms=5, capsize=4, ecolor=INK, elinewidth=1.1,
                    zorder=3)
        ax.text(i + .1, v, f'{v:.2f} ± {e_:.2f}', va='center', fontsize=9, color=INK)
    ax.text(i, -.05, f'r = {s_["r"]:.2f}', ha='center', va='top', fontsize=9, color=MUTED)
ax.set_xticks(range(4), [LAB[k].replace(', ', ',\n').replace(' w/o', '\nw/o') for k in AGENTS], fontsize=9)
ax.set_xlim(-.3, 3.85)
ax.set_ylim(-.35, 4)
ax.set_ylabel('boxes per scene (mean over 300 scenes)')
ax.set_title('(b) Worst / mean / best of the 3 seeds', loc='left')
grid(ax)
ax.legend([Line2D([], [], marker=m, ls='none', color='#bbbbbb', mec=INK, ms=6) for m in 'vo^'],
          ['worst of 3', 'mean of 3', 'best of 3'], frameon=False, loc='upper left', fontsize=9)
fig.suptitle('Sampling luck, 300 scenes × seeds 0/2/3 (r = mean between-seed correlation of per-scene scores; '
             'values and error bars ± 1 s.e. over scenes)', x=.01, ha='left', fontweight='bold', fontsize=11)
fig.tight_layout()
save(fig, '08_sampling_luck.png')

# ---------------------------------------------------------------- 09 subgoal pointer
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={'width_ratios': [1.35, 1]})
ax = axes[0]
ptr = {}
gidx = {}
kmax = max(E[k][key]['goal_index'] for k in ('base', 'fixed', 'mppi') for key in KEYS)
for i, k in enumerate(('base', 'fixed', 'mppi')):
    ptr[k] = np.array([E[k][key]['goal_index']/(E[k][key]['goals'] - 1) for key in KEYS])
    gidx[k] = np.array([E[k][key]['goal_index'] for key in KEYS])
    h = np.bincount(gidx[k], minlength=kmax + 1)  # one bin per integer index (k ± 0.5)
    x = np.arange(kmax + 1) + (i - 1)*.28
    ax.bar(x[h > 0], 100*h[h > 0]/len(KEYS), .27, color=COL[k], zorder=2, hatch='//' if k == 'fixed' else None,
           edgecolor='white' if k == 'fixed' else None, lw=0,
           label=f'{LAB[k]} (mean index {gidx[k].mean():.1f})')
ng = collections.Counter(E['base'][key]['goals'] for key in KEYS)
ax.set_yscale('log')
ax.set_ylim(.08, 130)
ax.set_yticks([.1, 1, 10, 100], ['0.1', '1', '10', '100'])
ax.set_xticks(range(0, kmax + 1, 3))
ax.set_xlim(-.7, kmax + .7)
ax.set_xlabel('subgoal index at episode end (goal_index)')
ax.set_ylabel('% of episodes (log scale)')
ax.set_title('(a) Where the pointer ends', loc='left')
grid(ax)
ax.legend(frameon=False, loc='upper left', fontsize=9)
NOTE09 = ('(a) One bar per integer index. Episodes have ' + ', '.join(f'{g} subgoals ({n} episodes)' for g, n in sorted(ng.items()))
          + ',\nso the last index is ' + ', '.join(str(g - 1) for g in sorted(ng)[:-1]) + f' or {max(ng) - 1}; only the '
          f'{ng[max(ng)]} episodes with {max(ng)} subgoals can reach {max(ng) - 1}. Zero-count bars are omitted (log scale).')
ax = axes[1]
for i, k in enumerate(('base', 'fixed', 'mppi')):
    xs, ys, es = [], [], []
    for b in range(5):
        m = MP[k] == b
        if m.sum() >= 5:
            xs.append(b + (i - 1)*.08); ys.append(ptr[k][m].mean()); es.append(se(ptr[k][m]))
    ax.errorbar(xs, ys, yerr=es, color=COL[k], marker='o', ms=6, lw=1.6, capsize=3, ls='--' if k == 'fixed' else '-',
                label=LAB[k])
ax.set_xticks(range(5))
ax.set_xlabel('max boxes stacked in the episode')
ax.set_ylabel('mean pointer, goal_index / (goals − 1)\n(1 = last subgoal; ± 1 s.e.)')
ax.set_ylim(0, 1.05)
ax.set_title('(b) Pointer vs. actual progress', loc='left')
grid(ax)
ax.legend(frameon=False, loc='lower right')
fig.suptitle(f'Subgoal pointer at the end of the episode, {ALL900}', x=.01, ha='left', fontweight='bold', fontsize=11)
fig.tight_layout()
fig.text(.01, -.01, NOTE09, fontsize=9, color=MUTED, va='top')
save(fig, '09_subgoal_pointer.png')

# ---------------------------------------------------------------- 10 compute per episode
fig, ax = plt.subplots(figsize=(9.0, 4.6))
runs10 = (('base', E_ss, 'baseline planner (same session)'), ('fixed', E['fixed'], LAB['fixed']),
          ('mppi', E['mppi'], LAB['mppi']))
limit = 3*denom['session']
bins = np.arange(0, 300, 5)
ymax = 0
for k, eps, lab in runs10:
    a = arr(eps, 'agent_s')
    h, _ = np.histogram(a, bins)
    ymax = max(ymax, 100*h.max()/len(a))
    ax.stairs(100*h/len(a), bins, color=COL[k], fill=True, alpha=.25)
    ax.stairs(100*h/len(a), bins, color=COL[k], lw=1.6, label=f'{lab}: mean {a.mean():.1f} s = {a.mean()/denom["session"]:.2f}×')
    ax.axvline(a.mean(), color=COL[k], lw=1.2, ls='--')
ax.axvline(limit, color=INK, lw=1.6)
ax.text(limit + 2, ymax*.95, f'3× limit\n{limit:.1f} s', fontsize=9.5, color=INK, va='top')
ax.set_xlim(0, 260)
ax.set_ylim(0, ymax*1.08)
ax.set_xlabel('agent_s per episode (planner wall time, s; 32 workers on 4× RTX 5090)')
ax.set_ylabel('% of episodes')
ax.set_title('Compute per episode, full-evaluation session, 300 scenes × seeds 0/2/3 (900 episodes each)', loc='left')
grid(ax)
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0),
          title='dashed = mean\nlimit = 3 × same-session baseline mean', title_fontsize=9, alignment='left')
low = {k: (lambda a, sc: sc[a <= np.quantile(a, .15)].mean())(arr(eps, 'agent_s'), arr(eps, 'success'))
       for k, eps, _ in runs10}
fig.text(.01, -.01, 'Episodes that succeed end early and use less planner time; they make up most of the left tail of ours '
         f'(successes in the lowest 15% of agent_s: {100*low["fixed"]:.0f}% w/o refinement, {100*low["mppi"]:.0f}% MPPI,\n'
         f'{100*low["base"]:.0f}% baseline). The remaining spread, including the baseline\'s left tail, reflects GPU '
         'contention (how many episodes share a GPU at the time, e.g. near the end of the run).',
         fontsize=9, color=MUTED, va='top')
save(fig, '10_compute_per_episode.png')

# ---------------------------------------------------------------- 11 stack-lost analysis
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={'width_ratios': [1.6, 1]})
ax = axes[0]
for i, k in enumerate(AGENTS):
    x = np.arange(4) + (i - 1.5)*w
    for b, xx in zip(range(1, 5), x):
        sel = [E[k][key] for key in KEYS if E[k][key]['max_placed'] == b]
        n = len(sel)
        p = np.mean([e['final_count'] < b for e in sel]) if n else np.nan
        ax.bar(xx, 100*p, w*.92, color=COL[k], zorder=2, label=LAB[k] if b == 1 else None)
        ax.errorbar(xx, 100*p, yerr=100*pse(p, n) if n > 1 else 0, fmt='none', ecolor=INK, capsize=2, lw=.9, zorder=3)
        ax.text(xx, -1.5, f'{n}', ha='center', va='top', fontsize=9, color=MUTED)
ax.set_xticks(range(4), ['peak 1 box', 'peak 2 boxes', 'peak 3 boxes', 'peak 4 boxes'])
ax.tick_params(axis='x', pad=17, length=0)
ax.set_ylabel('% that ended below their peak (± 1 s.e.)')
ax.set_ylim(-0.5, None)
ax.set_title('(a) Stack lost, by peak count  (grey numbers: episodes with that peak)', loc='left')
grid(ax)
ax.legend(frameon=False, loc='upper left')
ax = axes[1]
metrics = (('ended below peak\n(all episodes)', lambda e: e['final_count'] < e['max_placed']),
           ('≥ 1 box fell\nto the ground', lambda e: e['ground_falls'] > 0))
for j, (lab, fn) in enumerate(metrics):
    for i, k in enumerate(AGENTS):
        p = np.mean([fn(E[k][key]) for key in KEYS])
        xx = j + (i - 1.5)*w
        ax.bar(xx, 100*p, w*.92, color=COL[k], zorder=2)
        ax.errorbar(xx, 100*p, yerr=100*pse(p, len(KEYS)), fmt='none', ecolor=INK, capsize=2, lw=.9, zorder=3)
        ax.text(xx, 100*p + 100*pse(p, len(KEYS)) + .6, f'{100*p:.1f}', ha='center', fontsize=9, color=INK,
                va='bottom')
ax.set_xticks(range(2), [m[0] for m in metrics])
ax.set_ylabel('% of 900 episodes (± 1 s.e.)')
ax.set_ylim(0, ax.get_ylim()[1]*1.08)
ax.set_title('(b) Overall rates', loc='left')
grid(ax)
fig.suptitle(f'Losing the stack, {ALL900}', x=.01, ha='left', fontweight='bold', fontsize=11)
fig.tight_layout()
save(fig, '11_stack_lost.png')

# ---------------------------------------------------------------- printed numbers
for k in AGENTS:
    c = collections.Counter(CLS[k])
    never = sum(1 for key, cl in zip(KEYS, CLS[k]) if cl == 'stall' and E[k][key]['max_placed'] == 0)
    print(f'{LAB[k]}: mean {MP[k].mean():.3f} ± {se(MP[k]):.3f}, ratio {RATIO[k]:.2f}, reached '
          + ' / '.join(f'{(MP[k] >= b).mean():.3f}' for b in (1, 2, 3, 4)) + ', dist '
          + ' / '.join(f'{(MP[k] == b).mean():.3f}' for b in range(5)) + ', classes '
          + ', '.join(f'{cl} {c[cl]/len(KEYS):.1%}' for cl in CLASSES) + f', never-placed stalls {never/len(KEYS):.1%}'
          + f", ground fall {np.mean([E[k][key]['ground_falls'] > 0 for key in KEYS]):.1%}")
print('per scene: final better', (d > 0).sum(), 'worse', (d < 0).sum(), 'tie', (d == 0).sum(), f'diff {d.mean():.3f} ± {se(d):.3f}')
print('luck', {k: {a: round(b, 3) for a, b in v.items()} for k, v in stats.items()})
print('pointer mean', {k: round(v.mean(), 3) for k, v in ptr.items()}, 'index mean', {k: round(v.mean(), 2) for k, v in gidx.items()})
