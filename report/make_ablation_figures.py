"""Ablation, compute and negative-result figures (numbers 20-29) for the report and slides.

Everything is computed from the evaluate.py JSONs in results/; the only hard-coded numbers are the
staff baselines (1.27 / 1.41), the horizon (1795) and the full-marks line (1.71).

Figures written to report/figures/:
  20_buildup_waterfall.png           adding the changes one at a time (900 episodes each)
  21_leave_one_out_diff.png          leave-one-out ablation of the final config, paired diffs (300 x seed 0)
  22_leave_one_out_stages.png        the same ablation as stage reach rates (>=1..4 boxes)
  23_refinement_variants.png         none / gamma 0.98 / CEM16 / CEM32 / MPPI, per seed and paired diffs
  24_score_vs_compute_slide.png      score vs compute, slide version, with the final MPPI family
  25_diffusion_steps_vs_candidates.png  n_steps 3/5/10 x candidates x execute 1/2
  26_execute_length.png              execute 1/2/4/8 at fixed candidate counts: score and compute
  27_what_did_not_work.png           every negative result vs its own reference
  28_mppi_vs_none_by_stage.png       MPPI minus no refinement: stage rates and failure classes (900 episodes)
  29_noise_scale_stages.png          proposal-noise screen: stage reach rates (300 x seed 0)

Pairing: differences are paired on (sample seed, scene seed); s.e. = std(ddof=1)/sqrt(n). If the
two runs do not cover the same episodes the difference is unpaired (s.e. from both means), which is
stated in the figure. Compute ratio = mean agent_s per episode / the baseline planner's mean agent_s
in the same session (results/baselines-official-w32 for the older runs, the baseline inside
results/planner-5090-full-gamma098 for the refinement runs), as in REPORT.md; figure 24 and 25/26
use the official 72.46 s baseline throughout, like report/make_figures.py.

Run from the repository root (CPU only, a few seconds):
    .venv/bin/python report/make_ablation_figures.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = 'report/figures'
H = 1795
STAFF_NOPLAN, STAFF_BASE, FULL_MARKS = 1.27, 1.41, 1.71

plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10, 'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5, 'legend.fontsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 200, 'figure.dpi': 200, 'savefig.bbox': 'tight', 'savefig.pad_inches': .08,
})
C_NOPLAN, C_BASE, C_NOREF, C_MPPI = '#9e9e9e', '#2f6fb0', '#e08a2c', '#990a1a'
MUTED = dict(green='#3a8f5c', purple='#7b4fa0', teal='#2a8a9e', gold='#b8901c', rose='#c4688a',
             slate='#5b6b7b', brown='#8c6d46', light='#c7ccd1')
INK, INK2 = '#222222', '#666666'

# GoalPlanningAgent constructor defaults (assignment/training/planning/agent.py) plus the base agent's.
DEFAULTS = dict(candidates=16, generate=16, execute=1, n_steps=10, tau=.25, dwell=0, skip=0, score='final',
                lookahead=0, discount=.5, stall=0, stall_radius=6., stall_rearm=None, retry='keep',
                retry_exec=8, retry_dmin=30., gamma=1., adaptive_execute=False, optimizer='none',
                refine_iters=2, elite_size=16, cem_min_std=.05, mppi_temperature=1., mppi_noise=.2,
                noise_scale=1., noise_frac=1.)
MPPI = dict(optimizer='mppi', refine_iters=2, mppi_temperature=1., mppi_noise=.2)
PDS = dict(score='path', dwell=24, skip=2)                       # path + dwell 24 + skip 2
FINAL = dict(candidates=256, execute=2, tau=.15, **PDS, **MPPI)  # the final config


def norm(cfg):
    return {**DEFAULTS, **cfg}


FILES = []
for f in sorted(glob.glob('results/**/*.json', recursive=True)):
    d = json.load(open(f))
    if 'episodes' not in d or len(d['episodes']) < 100:
        continue                                                # skips the 5-scene smoke tests
    FILES.append((f, d))


def run(where, kind='goal', seeds=(0, 2, 3), **spec):
    """Episodes {(sample_seed, scene_seed): episode} of the run in directory `where` whose normalised
    config equals DEFAULTS updated by `spec`, for the given sample seeds. Also returns mean agent_s."""
    want = norm(spec)
    eps = {}
    for f, d in FILES:
        if not f.startswith(where.rstrip('/') + '/') or d['kind'] != kind or d['sample_seed'] not in seeds:
            continue
        if kind == 'goal' and norm(d['config']) != want:
            continue
        if any(k[0] == d['sample_seed'] for k in eps):
            continue                                            # first file wins on duplicates
        eps.update({(d['sample_seed'], e['scene_seed']): e for e in d['episodes']})
    if not eps:
        raise SystemExit(f'no run in {where} with {spec} seeds {seeds}')
    return eps


def agent_s(eps):
    return float(np.mean([e['agent_s'] for e in eps.values()]))


def boxes(e):
    return e['max_placed']


def classify(e):
    if e['success']:
        return 'success'
    if e['final_count'] < e['max_placed']:
        return 'stack lost'
    if e['stage_steps'] and e['stage_steps'][-1] > H - 450:
        return 'out of time'
    return 'stall'


def mean_se(eps, f=boxes):
    x = np.array([f(e) for e in eps.values()], float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x)), len(x)


def diff(a, b, f=boxes):
    """a - b: paired on common episodes if both cover the same episodes, else unpaired."""
    if set(a) == set(b):
        d = np.array([f(a[k]) - f(b[k]) for k in sorted(a)], float)
        return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d), True
    ma, sa, na = mean_se(a, f)
    mb, sb, nb = mean_se(b, f)
    return ma - mb, float(np.hypot(sa, sb)), min(na, nb), False


def subset(eps, keys):
    return {k: eps[k] for k in keys}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f'{OUT}/{name}')
    plt.close(fig)
    print('wrote', f'{OUT}/{name}')


def reach(k):
    return lambda e: e['max_placed'] >= k


# ---------------------------------------------------------------- runs
B_OFF = 'results/baselines-official-w32'
FULL = 'results/planner-5090-full-gamma098'
noplan = run(B_OFF, kind='df')
base = run(B_OFF)
BASE_S = agent_s(base)                                   # 72.46 s, official baseline, 900 episodes
base_full = run(f'{FULL}/baseline', score='final')
BASE_FULL_S = agent_s(base_full)                         # 74.92 s, same-session baseline
path = run('results/official-path-w32', score='path')
pds = run('results/official-path-w32', **PDS)
c256 = run('results/official-final-c256-e2', candidates=256, execute=2, **PDS)
fixed = run(f'{FULL}/fixed', candidates=256, execute=2, tau=.15, **PDS)
mppi = run(f'{FULL}/mppi', **FINAL)
discount = run(f'{FULL}/discount', candidates=256, execute=2, tau=.15, gamma=.98, **PDS)
CEM = dict(optimizer='cem', refine_iters=2, cem_min_std=.05)
cem16 = run(f'{FULL}/cem16', candidates=256, execute=2, tau=.15, elite_size=16, **PDS, **CEM)
cem32 = run(f'{FULL}/cem32', candidates=256, execute=2, tau=.15, elite_size=32, **PDS, **CEM)
print(f'baseline agent_s: official {BASE_S:.2f} s, full-eval session {BASE_FULL_S:.2f} s')
S0 = [k for k in sorted(mppi) if k[0] == 0]
mppi0 = subset(mppi, S0)


def ratio_full(eps):
    return agent_s(eps) / BASE_FULL_S


# ================================================================ 20 build-up
steps = [
    ('baseline\nplanner', base, BASE_S, C_BASE),
    ('+ path\nscore', path, BASE_S, '#6f9fcf'),
    ('+ dwell 24,\nskip 2', pds, BASE_S, MUTED['teal']),
    ('+ 256 cand.,\nexecute 2', c256, BASE_S, MUTED['green']),
    ('+ τ = 0.15', fixed, BASE_FULL_S, C_NOREF),
    ('+ MPPI\n(final)', mppi, BASE_FULL_S, C_MPPI),
]
T015 = 'results/tau015-official-4gpu'                      # tau 0.15 vs 0.25, both in one session
t15 = run(T015, candidates=256, execute=2, tau=.15, **PDS)
t25 = run(T015, candidates=256, execute=2, tau=.25, **PDS)
tau_in, tau_in_se, _, _ = diff(t15, t25)
fig, ax = plt.subplots(figsize=(8.6, 5.0))
nm, nse, _ = mean_se(noplan)
xs = np.arange(len(steps))
prev = None
info20 = []
ticklabs = []
for i, (lab, eps, den, col) in enumerate(steps):
    m, se, n = mean_se(eps)
    ax.bar(i, m, .62, color=col, zorder=2)
    ax.errorbar(i, m, yerr=se, color=INK, capsize=3, lw=1, zorder=3)
    ax.text(i, m + se + .04, f'{m:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold', color=INK)
    r = agent_s(eps) / den
    if prev is not None:
        g, gse, gn, pr = diff(eps, prev)
        ax.text(i, m + se + .17, f'{g:+.3f} ± {gse:.3f}', ha='center', va='bottom', fontsize=9, color=INK2)
        info20.append((lab.replace('\n', ' '), round(m, 3), round(g, 3), round(gse, 3), round(r, 2)))
    else:
        info20.append((lab.replace('\n', ' '), round(m, 3), None, None, round(r, 2)))
    if steps[i][1] is fixed:
        ax.text(i, m + se + .30, f'(cross-session;\nwithin one run\n{tau_in:+.3f} ± {tau_in_se:.3f})', ha='center',
                va='bottom', fontsize=8.5, color=INK2, linespacing=1.05)
    ticklabs.append(f'{lab}\n{r:.2f}× · {agent_s(eps):.0f} s')
    prev = eps
ax.axhline(STAFF_NOPLAN, color=C_NOPLAN, lw=1.3, ls='--', zorder=1,
           label=f'no planning, staff mean {STAFF_NOPLAN} (this machine {nm:.3f})')
ax.axhline(STAFF_BASE, color=C_BASE, lw=1, ls='--', zorder=1, label=f'baseline planner, staff mean ({STAFF_BASE})')
ax.axhline(FULL_MARKS, color=INK2, lw=.9, ls=':', zorder=1, label=f'full performance marks ({FULL_MARKS})')
ax.legend(frameon=False, loc='upper left', fontsize=9)
ax.set_xticks(xs, ticklabs)
ax.set_ylim(0, 3.2)
ax.set_ylabel('mean boxes stacked (±1 s.e.)')
ax.set_xlabel(f'under each bar: compute = mean agent_s / baseline planner of the same session '
              f'({BASE_S:.2f} s for the first four bars, {BASE_FULL_S:.2f} s for the last two)', fontsize=9)
ax.set_title('Adding the changes one at a time (300 scenes × seeds 0/2/3 = 900 episodes each)\n'
             'grey: step gain vs. previous bar, paired on scene and seed (±1 s.e.)', fontsize=10)
ax.grid(axis='y', alpha=.25, zorder=0)
save(fig, '20_buildup_waterfall.png')
print('20', info20)

# ================================================================ 21 / 22 leave one out
ABL = 'results/ablation-mppi-n300'
loo = [
    ('− path score\n(final-latent score)', run(ABL, seeds=(0,), **{**FINAL, 'score': 'final'}), MUTED['purple']),
    ('− MPPI (0 rounds)', subset(fixed, S0), C_NOREF),
    ('1 MPPI round\ninstead of 2', run(ABL, seeds=(0,), **{**FINAL, 'refine_iters': 1}), MUTED['rose']),
    ('128 candidates\ninstead of 256', run(ABL, seeds=(0,), **{**FINAL, 'candidates': 128}), MUTED['green']),
    ('− dwell', run(ABL, seeds=(0,), **{**FINAL, 'dwell': 0}), MUTED['teal']),
    ('− skip', run(ABL, seeds=(0,), **{**FINAL, 'skip': 0}), MUTED['light']),
]
# Extra encoding so the six colours stay apart under colour-vision deficiency: − dwell (teal) is hatched
# (teal vs rose under protanopia and teal vs green under tritanopia are otherwise close), − skip is light grey
# with an outline.
STYLE_LOO = {'− dwell': dict(hatch='///', edgecolor='white', linewidth=0),
             '− skip': dict(edgecolor=INK2, linewidth=.6)}
fm, fse, _ = mean_se(mppi0)
fig, ax = plt.subplots(figsize=(8.4, 4.4))
info21 = []
for i, (lab, eps, col) in enumerate(loo):
    d, se, n, pr = diff(eps, mppi0)
    m = mean_se(eps)[0]
    r = ratio_full(eps)
    y = len(loo) - 1 - i
    ax.barh(y, d, .6, color=col, zorder=2, **STYLE_LOO.get(lab, {}))
    ax.errorbar(d, y, xerr=se, color=INK, capsize=3, lw=1, zorder=3)
    tx = min(d - se, 0) - .03
    ax.text(tx, y, f'{d:+.3f} ± {se:.3f}', ha='right', va='center', fontsize=9.5, color=INK)
    ax.text(.04, y, f'mean {m:.3f}, {r:.2f}×', ha='left', va='center', fontsize=9.5, color=INK2)
    info21.append((lab.replace('\n', ' '), round(m, 3), round(d, 3), round(se, 3), round(r, 2), n, pr))
ax.axvline(0, color=INK, lw=.8)
ax.set_yticks(range(len(loo)), [l for l, _, _ in loo][::-1])
ax.set_xlim(-1.65, .55)
ax.set_xlabel('difference in mean boxes vs. the final config, paired on scene (±1 s.e.)\n'
              f'compute = agent_s / baseline planner of the full-evaluation run ({BASE_FULL_S:.1f} s). Final and − MPPI '
              'share that run;\nthe other four rows are a separate run (commit b394711) without a baseline of its own',
              fontsize=9)
ax.set_title(f'Removing one change from the final config (300 scenes × seed 0)\n'
             f'final: {fm:.3f} boxes at {ratio_full(mppi0):.2f}× compute', fontsize=10)
ax.grid(axis='x', alpha=.25, zorder=0)
save(fig, '21_leave_one_out_diff.png')
print('21', info21)

fig, ax = plt.subplots(figsize=(10.4, 4.6))
rows22 = [('final (MPPI)', mppi0, C_MPPI)] + [(l.replace('\n', ' '), e, c) for l, e, c in loo]
w = .8 / len(rows22)
info22 = []
for j, (lab, eps, col) in enumerate(rows22):
    vals = [mean_se(eps, reach(k)) for k in (1, 2, 3, 4)]
    x = np.arange(4) + (j - (len(rows22) - 1) / 2) * w
    ax.bar(x, [v[0] for v in vals], w * .9, color=col, label=f'{lab} ({mean_se(eps)[0]:.2f})', zorder=2,
           **STYLE_LOO.get(lab, {}))
    ax.errorbar(x, [v[0] for v in vals], yerr=[v[1] for v in vals], fmt='none', ecolor=INK, lw=.7, capsize=1.5, zorder=3)
    info22.append((lab, [round(v[0], 3) for v in vals]))
ax.set_xticks(range(4), ['≥ 1 box', '≥ 2 boxes', '≥ 3 boxes', 'all 4 boxes'])
ax.set_ylabel('fraction of episodes reaching the stage (±1 s.e.)')
ax.set_ylim(0, 1.05)
ax.grid(axis='y', alpha=.25, zorder=0)
ax.legend(title='config (mean boxes)', frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1), ncol=1, fontsize=9,
          title_fontsize=9, handleheight=1.4)
ax.set_title('Leave-one-out ablation by stage (300 scenes × seed 0)', fontsize=10.5)
save(fig, '22_leave_one_out_stages.png')
print('22', info22)

# ================================================================ 23 refinement variants
variants = [('none', fixed, C_NOREF), ('time discount\nγ = 0.98', discount, MUTED['teal']),
            ('CEM\n16 elites', cem16, MUTED['green']), ('CEM\n32 elites', cem32, MUTED['purple']),
            ('MPPI\n(final)', mppi, C_MPPI)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw=dict(width_ratios=[1.25, 1]),
                             layout='constrained')
markers = {0: 'o', 2: 's', 3: '^'}
jit = {0: -.30, 2: -.19, 3: -.08}                       # seed markers side by side so they never overlap
info23 = []
for i, (lab, eps, col) in enumerate(variants):
    for s, mk in markers.items():
        v = np.mean([boxes(e) for k, e in eps.items() if k[0] == s])
        a1.scatter(i + jit[s], v, marker=mk, s=30, facecolor='white', edgecolor=col, lw=1.3, zorder=3)
        if i == 0:
            a1.scatter([], [], marker=mk, s=30, facecolor='white', edgecolor=INK2, lw=1.3, label=f'seed {s}')
    m, se, n = mean_se(eps)
    a1.errorbar(i + .12, m, yerr=se, fmt='o', color=col, ms=7, capsize=4, lw=1.5, zorder=4)
    a1.text(i + .22, m, f'{m:.3f}', va='center', fontsize=9.5, color=INK)
    a1.text(i, 2.12, f'{ratio_full(eps):.2f}×', ha='center', fontsize=9.5, color=INK2)
    info23.append([lab.replace('\n', ' '), round(m, 3), round(se, 3), round(ratio_full(eps), 2)])
a1.set_xticks(range(len(variants)), [v[0] for v in variants])
a1.set_ylim(2.08, 2.72)
a1.set_xlim(-.5, len(variants) - .3)
a1.set_ylabel('mean boxes stacked')
a1.legend(frameon=False, loc='upper left', fontsize=9, ncol=3, handletextpad=.2, columnspacing=.8)
a1.set_title('Per seed (hollow) and mean ± 1 s.e. of 900 (filled);\ngrey: compute vs. same-session baseline', fontsize=10)
a1.grid(axis='y', alpha=.25)
for i, (lab, eps, col) in enumerate(variants[1:]):
    d, se, n, pr = diff(eps, fixed)
    y = len(variants) - 2 - i
    a2.barh(y, d, .6, color=col, zorder=2)
    a2.errorbar(d, y, xerr=se, color=INK, capsize=3, lw=1, zorder=3)
    a2.text(max(d + se, 0) + .012, y, f'{d:+.3f} ± {se:.3f}', va='center', fontsize=9.5)
    info23[i + 1].append((round(d, 3), round(se, 3)))
a2.axvline(0, color=INK, lw=.8)
a2.set_yticks(range(len(variants) - 1), [v[0].replace('\n', ' ') for v in variants[1:]][::-1])
a2.set_xlim(-.12, .40)
a2.set_xlabel('difference vs. no refinement, paired (±1 s.e.)')
a2.set_title('Gain over no refinement', fontsize=10)
a2.grid(axis='x', alpha=.25)
fig.suptitle('Refinement variants on top of the τ = 0.15 config (300 scenes × seeds 0/2/3 = 900 episodes each, same run)',
             fontsize=10.5)
save(fig, '23_refinement_variants.png')
print('23', info23)


# ================================================================ 24 score vs compute (slide)
def seed0_points(**want):
    """{candidates: (ratio vs official baseline, mean, se)} over all 300-scene seed-0 runs matching
    DEFAULTS+want exactly (so tau 0.15 / optimizer / noise / n_steps / stall / lookahead runs are excluded)."""
    rows = {}
    for f, d in FILES:
        if d['kind'] != 'goal' or d['sample_seed'] != 0 or len(d['episodes']) != 300:
            continue
        c = norm(d['config'])
        if any(c[k] != v for k, v in norm(want).items() if k != 'candidates'):
            continue
        eps = {e['scene_seed']: e for e in d['episodes']}
        m, se, _ = mean_se(eps)
        rows.setdefault(c['candidates'], (agent_s(eps) / BASE_S, m, se))
    return dict(sorted(rows.items()))


fig, ax = plt.subplots(figsize=(6.9, 4.8))
info24 = {}
for ex, col, mk, lab in ((1, MUTED['teal'], 'o', 'τ 0.25, replan every block'),
                         (2, MUTED['green'], 'D', 'τ 0.25, replan every 2 blocks')):
    pts = seed0_points(execute=ex, **PDS)
    x, y, se = (np.array([v[i] for v in pts.values()]) for i in range(3))
    ax.errorbar(x, y, yerr=se, color=col, marker=mk, ms=6, lw=1.8, capsize=2.5, label=lab)
    for n, (r, m, _) in pts.items():
        off = (7, -13)
        ax.annotate(str(n), (r, m), textcoords='offset points', xytext=off, fontsize=9, color=INK2,
                    ha='right' if off[0] < 0 else 'left')
    info24[lab] = {n: (round(r, 2), round(m, 3)) for n, (r, m, _) in pts.items()}
fam = {}
for f, d in FILES:
    if d['kind'] != 'goal' or d['sample_seed'] != 0 or len(d['episodes']) != 300:
        continue
    c = norm(d['config'])
    base_c = norm(dict(candidates=c['candidates'], execute=2, tau=.15, **PDS))
    if c['optimizer'] == 'mppi':
        base_c.update(MPPI, refine_iters=c['refine_iters'])
    if c != base_c:
        continue
    eps = {e['scene_seed']: e for e in d['episodes']}
    m, se, _ = mean_se(eps)
    key = (c['candidates'], c['refine_iters'] if c['optimizer'] == 'mppi' else 0)
    fam.setdefault(key, (agent_s(eps) / BASE_S, m, se))  # sorted order: planner-5090-full first
pts = sorted(fam.items(), key=lambda kv: kv[1][0])
# two separate segments: more candidates with 2 MPPI rounds (128 -> 256), and more MPPI rounds at 256 candidates
seg_c = [fam[k] for k in ((128, 2), (256, 2)) if k in fam]
seg_r = [fam[k] for k in ((256, 0), (256, 1), (256, 2)) if k in fam]
ax.plot([v[0] for v in seg_c], [v[1] for v in seg_c], color=C_MPPI, lw=1.6, ls='--', zorder=2)
ax.plot([v[0] for v in seg_r], [v[1] for v in seg_r], color=C_MPPI, lw=1.2, ls=':', alpha=.6, zorder=2)
for (n, it), (r, m, s) in pts:
    col = C_NOREF if it == 0 else C_MPPI
    ax.errorbar(r, m, yerr=s, color=col, marker='^', ms=8 if (n, it) == (256, 2) else 6.5, capsize=2.5, lw=1.5, zorder=3)
    lab = f'{n} / {it}' + (' (final)' if (n, it) == (256, 2) else '')
    ax.annotate(lab, (r, m), textcoords='offset points', xytext=(-7, 7), fontsize=9, color=INK, ha='right')
info24['tau 0.15 family'] = {f'{n}/{it}': (round(r, 2), round(m, 3)) for (n, it), (r, m, _) in pts}
ax.plot([], [], color=C_MPPI, marker='^', ls='--', label='τ 0.15, every 2 blocks, 2 MPPI rounds:\n128 → 256 candidates (final family)')
ax.plot([], [], color=C_MPPI, ls=':', alpha=.6, label='τ 0.15, every 2 blocks, 256 candidates:\nMPPI rounds 0 → 1 → 2')
ax.plot([], [], color=C_NOREF, marker='^', ls='none', label='τ 0.15, every 2 blocks,\nno refinement')
bm, bse, _ = mean_se({k: e for k, e in base.items() if k[0] == 0})
ax.scatter([1], [bm], color=C_BASE, marker='*', s=220, zorder=5, label=f'baseline planner ({bm:.2f})')
ax.axvline(3, color=INK2, lw=1, ls='--')
ax.text(2.95, 2.76, 'compute limit 3×', color=INK2, rotation=90, ha='right', va='top', fontsize=9)
ax.axhline(FULL_MARKS, color=INK2, lw=.8, ls=':')
ax.text(.05, FULL_MARKS + .015, f'full marks {FULL_MARKS}', fontsize=9, color=INK2, va='bottom')
r_final0 = agent_s(mppi0) / BASE_FULL_S
ax.set_xlabel(f'compute relative to the baseline planner (mean agent_s / {BASE_S:.2f} s, official baseline run)\n'
              f'Against the full-evaluation run\'s own baseline ({BASE_FULL_S:.1f} s) the τ 0.15 points are '
              f'{100 * (1 - BASE_S / BASE_FULL_S):.0f}% lower:\nthe final config is {r_final0:.2f}× on seed 0 '
              f'and {ratio_full(mppi):.2f}× on all 900 episodes', fontsize=9)
ax.set_ylabel('mean boxes stacked (±1 s.e.)')
ax.set_xlim(0, 3.15)
ax.set_ylim(1.3, 2.78)
ax.grid(alpha=.25)
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9, title='all path + dwell + skip. Labels: candidates;\nfor the τ 0.15 family: candidates / MPPI rounds', title_fontsize=9)
ax.set_title('Score vs. compute (300 scenes × seed 0)', fontsize=11)
save(fig, '24_score_vs_compute_slide.png')
print('24', info24)

# ================================================================ 25 diffusion steps vs candidates
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True)
# same execute colours as figure 24 (execute 1 = teal, execute 2 = green); n_steps by line style and marker
EXCOL = {1: MUTED['teal'], 2: MUTED['green']}
nls = {10: '-', 5: '--', 3: ':'}
nmk = {10: 'o', 5: 's', 3: 'D'}
info25 = {}
for ax, ex in zip(axes, (1, 2)):
    for ns in (10, 5, 3):
        pts = seed0_points(execute=ex, n_steps=ns, **PDS)
        if not pts:
            continue
        x, y, se = (np.array([v[i] for v in pts.values()]) for i in range(3))
        ax.errorbar(x, y, yerr=se, color=EXCOL[ex], marker=nmk[ns], ls=nls[ns], ms=6, lw=1.6, capsize=2.5,
                    mfc=EXCOL[ex] if ns == 10 else 'white', mew=1.4, label=f'{ns} diffusion steps')
        for n, (r, m, _) in pts.items():
            left = r > 2.6                                   # keep labels clear of the 3x limit line
            ax.annotate(str(n), (r, m), textcoords='offset points', xytext=(-6 if left else 6, -12), fontsize=9,
                        color=INK2, ha='right' if left else 'left')
        info25[f'execute {ex}, n_steps {ns}'] = {n: (round(r, 2), round(m, 3)) for n, (r, m, _) in pts.items()}
    ax.axvline(3, color=INK2, lw=1, ls='--')
    ax.text(2.96, 2.43, 'limit 3×', color=INK2, ha='right', va='top', fontsize=9)
    ax.set_xlim(0, 3.2)
    ax.set_xlabel(f'compute vs. baseline planner ({BASE_S:.2f} s)')
    ax.set_title(f'replan every {ex} block' + ('s' if ex > 1 else '') + f' (execute {ex})', fontsize=10.5)
    ax.grid(alpha=.25)
    ax.legend(frameon=False, loc='lower right', fontsize=9)
axes[0].set_ylabel('mean boxes stacked (±1 s.e.)')
fig.suptitle('Diffusion steps vs. candidates (τ 0.25, path + dwell + skip, 300 scenes × seed 0; labels = candidates)',
             fontsize=10.5)
fig.tight_layout()
save(fig, '25_diffusion_steps_vs_candidates.png')
print('25', info25)

# ================================================================ 26 execute length
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
info26 = {}
# candidates by lightness and marker (not by the teal/green that mean execute 1/2 in figures 24 and 25)
for n, col, mk, mfc, ls in ((16, MUTED['slate'], 'o', 'white', '--'), (128, INK, 'D', INK, '-')):
    pts = {}
    for f, d in FILES:
        if d['kind'] != 'goal' or d['sample_seed'] != 0 or len(d['episodes']) != 300:
            continue
        c = norm(d['config'])
        if c == norm(dict(candidates=n, execute=c['execute'], **PDS)):
            eps = {e['scene_seed']: e for e in d['episodes']}
            pts.setdefault(c['execute'], (eps, *mean_se(eps)[:2], agent_s(eps) / BASE_S))
    pts = dict(sorted(pts.items()))
    ex = np.array(list(pts))
    a1.errorbar(ex, [v[1] for v in pts.values()], yerr=[v[2] for v in pts.values()], color=col, marker=mk,
                mfc=mfc, mew=1.4, ls=ls, ms=6, lw=1.8, capsize=3, label=f'{n} candidates')
    a2.plot(ex, [v[3] for v in pts.values()], color=col, marker=mk, mfc=mfc, mew=1.4, ls=ls, ms=6, lw=1.8,
            label=f'{n} candidates')
    ref = pts[1][0]
    for e_, (eps, m, se, r) in pts.items():
        txt = f'{m:.2f}' if e_ == 1 else f'{m:.2f}\n({diff(eps, ref)[0]:+.2f} ± {diff(eps, ref)[1]:.2f})'
        a1.annotate(txt, (e_, m), textcoords='offset points', xytext=(7, 2), fontsize=9, color=INK)
        a2.annotate(f'{r:.2f}×', (e_, r), textcoords='offset points', xytext=(7, 3), fontsize=9, color=INK)
    info26[n] = {e_: (round(m, 3), round(diff(eps, ref)[0], 3), round(diff(eps, ref)[1], 3), round(r, 2))
                 for e_, (eps, m, se, r) in pts.items()}
for ax in (a1, a2):
    ax.set_xscale('log', base=2)
    ax.set_xticks([1, 2, 4, 8], ['1', '2', '4', '8'])
    ax.set_xlim(.8, 12)
    ax.set_xlabel('blocks executed open loop per replan (execute)')
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=9, loc='upper right' if ax is a2 else 'lower left')
a1.set_ylabel('mean boxes stacked (±1 s.e.)')
a1.set_title('Score (paired diff vs. execute 1 in brackets)', fontsize=10)
a2.set_ylabel(f'compute vs. baseline planner ({BASE_S:.2f} s)')
a2.set_ylim(0, 2.6)
a2.set_title('Compute', fontsize=10)
fig.suptitle('Execution length (τ 0.25, path + dwell + skip, 300 scenes × seed 0)', fontsize=10.5)
fig.tight_layout()
save(fig, '26_execute_length.png')
print('26', info26)

# ================================================================ 27 what did not work
S1 = 'results/screen1-n100'
S2 = 'results/screen2-n100'
base100 = {k: e for k, e in base.items() if k[0] == 0 and k in run(S1, seeds=(0,), tau=.5)}
pds0 = subset(pds, [k for k in sorted(pds) if k[0] == 0])
c256_0 = run('results/official-final-c256-e2', seeds=(0,), candidates=256, execute=2, **PDS)
ex2_16 = run('results/sweep-execute-n300', seeds=(0,), execute=2, **PDS)
ret = dict(stall=48, **PDS)
la1 = run(S1, seeds=(0,), score='path', lookahead=1)
la_vs_base = diff(la1, base100)
# lookahead 1 with dwell 16 / 32 is left out: its only reference (path + dwell 24 + skip 2) also differs in dwell.
groups = [
    ('Scoring rule (100 scenes × seed 0)', [
        ('lookahead 1 (path score)', la1, 'path score', run(S1, seeds=(0,), score='path')),
        ('lookahead 1 + dwell 24 + skip 2', run(S1, seeds=(0,), score='path', lookahead=1, dwell=24, skip=2), 'path + dwell 24 + skip 2', run(S2, seeds=(0,), **PDS)),
        ('mean over horizon + dwell 24 + skip 2', run(S1, seeds=(0,), score='mean', dwell=24, skip=2), 'path + dwell 24 + skip 2', run(S2, seeds=(0,), **PDS)),
    ]),
    ('Pointer rules without path score (100 scenes × seed 0)', [
        ('dwell 24', run(S1, seeds=(0,), dwell=24), 'baseline planner', base100),
        ('dwell 24 + skip 2', run(S1, seeds=(0,), dwell=24, skip=2), 'baseline planner', base100),
    ]),
    ('Arrival threshold (100 scenes × seed 0)', [
        ('τ = 0.5', run(S1, seeds=(0,), tau=.5), 'baseline planner (τ 0.25)', base100),
    ]),
    ('Open-loop execution, 16 cand. (300 scenes × seed 0)', [
        ('execute 4', run('results/sweep-execute-n300', seeds=(0,), execute=4, **PDS), 'execute 2', ex2_16),
        ('execute 8', run('results/sweep-execute-n300', seeds=(0,), execute=8, **PDS), 'execute 2', ex2_16),
    ]),
    ('Stall detection + retry, 16 cand. (300 scenes × seed 0)', [
        ('retry 8 blocks (keep plan)', run('results/screen-retry-n300', seeds=(0,), retry_exec=8, **ret), 'path + dwell + skip', pds0),
        ('retry 16 blocks (keep plan)', run('results/screen-retry-n300', seeds=(0,), retry_exec=16, **ret), 'path + dwell + skip', pds0),
        ('retry 8 blocks (reach plan)', run('results/screen-retry-n300', seeds=(0,), retry_exec=8, retry='reach', **ret), 'path + dwell + skip', pds0),
    ]),
    ('Fewer diffusion steps / more candidates, execute 2 (300 × seed 0)', [
        ('256 cand., 5 steps', run('results/screen-budget2-n300', seeds=(0,), candidates=256, execute=2, n_steps=5, **PDS), '256 cand., 10 steps', c256_0),
        ('512 cand., 5 steps', run('results/screen-budget2-n300', seeds=(0,), candidates=512, execute=2, n_steps=5, **PDS), '256 cand., 10 steps', c256_0),
        ('512 cand., 3 steps', run('results/screen-budget3-n300', seeds=(0,), candidates=512, execute=2, n_steps=3, **PDS), '256 cand., 10 steps', c256_0),
        ('1024 cand., 3 steps', run('results/screen-budget3-n300', seeds=(0,), candidates=1024, execute=2, n_steps=3, **PDS), '256 cand., 10 steps', c256_0),
        ('384 cand., 10 steps', run('results/screen-budget4-n300', seeds=(0,), candidates=384, execute=2, **PDS), '256 cand., 10 steps', c256_0),
    ]),
    ('Refinement variants (300 scenes × seeds 0/2/3)', [
        ('time discount γ = 0.98', discount, 'no refinement', fixed),
        ('CEM, 32 elites', cem32, 'no refinement', fixed),
    ]),
    ('Proposal noise on top of MPPI (300 scenes × seed 0)', [
        ('noise scale 0.5 on half the candidates', run('results/noise-screen-n300', seeds=(0,), **FINAL, noise_scale=.5, noise_frac=.5), 'final (MPPI)', mppi0),
        ('noise scale 0.7 on all candidates', run('results/noise-screen-n300', seeds=(0,), **FINAL, noise_scale=.7, noise_frac=1.), 'final (MPPI)', mppi0),
    ]),
]
nrows = sum(len(g) for _, g in groups) + len(groups)
fig, ax = plt.subplots(figsize=(10.5, .36 * nrows + 1.3))
y = nrows - 1
ticks, labels, info27, all_paired = [], [], [], True
for gname, items in groups:
    ax.text(-1.33, y, gname, fontsize=9.5, fontweight='bold', va='center', ha='left', color=INK)
    y -= 1
    for lab, eps, rlab, ref in items:
        d, se, n, pr = diff(eps, ref)
        all_paired &= pr
        sig = abs(d) > 2 * se
        col = MUTED['slate'] if sig else MUTED['light']
        ax.barh(y, d, .62, color=col, zorder=2)
        ax.errorbar(d, y, xerr=se, color=INK, capsize=2.5, lw=.9, zorder=3)
        m, mr = mean_se(eps)[0], mean_se(ref)[0]
        ax.text(max(d + se, 0) + .02, y, f'{d:+.2f} ± {se:.2f}   ({m:.2f} vs. {mr:.2f}, n = {n}'
                + ('' if pr else ', unpaired') + ')', va='center', fontsize=9, color=INK)
        ticks.append(y)
        labels.append(f'{lab}  [vs. {rlab}]')
        info27.append((lab, rlab, round(m, 3), round(mr, 3), round(d, 3), round(se, 3), n))
        y -= 1
ax.set_yticks(ticks, labels, fontsize=9)
ax.set_ylim(-.7, nrows - .3)
ax.set_xlim(-1.35, .75)
ax.axvline(0, color=INK, lw=.8)
ax.set_xlabel('difference in mean boxes vs. own reference config on the same episodes ('
              + ('all paired on scene and seed' if all_paired else 'paired where possible') + '; ±1 s.e.)')
ax.grid(axis='x', alpha=.25, zorder=0)
ax.set_title('What did not work: each change vs. the config it modifies (dark bars: |diff| > 2 s.e.)\n'
             'references are the nearest config, not always the baseline planner; e.g. lookahead 1 vs. the baseline '
             f'planner: {mean_se(la1)[0]:.2f} vs. {mean_se(base100)[0]:.2f}, {la_vs_base[0]:+.2f} ± {la_vs_base[1]:.2f}',
             fontsize=10)
save(fig, '27_what_did_not_work.png')
print('27', info27)

# ================================================================ 28 MPPI vs none by stage
# (label, metric, +1 if higher is better, -1 if lower is better)
metrics = [('≥ 1\nbox', reach(1), 1), ('≥ 2\nboxes', reach(2), 1), ('≥ 3\nboxes', reach(3), 1),
           ('all 4\nboxes', reach(4), 1),
           ('success\n(4 at end)', lambda e: classify(e) == 'success', 1), ('stall', lambda e: classify(e) == 'stall', -1),
           ('stack\nlost', lambda e: classify(e) == 'stack lost', -1),
           ('out of\ntime', lambda e: classify(e) == 'out of time', -1),
           ('box fell\non ground', lambda e: e['ground_falls'] > 0, -1)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.45, 1]))
x = np.arange(len(metrics))
info28 = []
for j, (lab, eps, col) in enumerate((('no refinement', fixed, C_NOREF), ('final (MPPI)', mppi, C_MPPI))):
    vals = [mean_se(eps, f) for _, f, _ in metrics]
    a1.bar(x + (j - .5) * .38, [v[0] for v in vals], .36, color=col, label=f'{lab} ({mean_se(eps)[0]:.3f} boxes)', zorder=2)
    a1.errorbar(x + (j - .5) * .38, [v[0] for v in vals], yerr=[v[1] for v in vals], fmt='none', ecolor=INK, lw=.8, capsize=2, zorder=3)
a1.set_xticks(x, [m[0] for m in metrics], fontsize=9)
a1.axvline(3.5, color=INK2, lw=.7, ls=':')
a1.text(1.5, 1.02, 'stages reached', ha='center', fontsize=9, color=INK2)
a1.text(6, 1.02, 'episode classes (partition)\n+ ground falls', ha='center', fontsize=9, color=INK2)
a1.set_ylim(0, 1.12)
a1.set_ylabel('fraction of 900 episodes (±1 s.e.)')
a1.legend(frameon=False, loc='upper right', bbox_to_anchor=(1, .9), fontsize=9)
a1.grid(axis='y', alpha=.25, zorder=0)
C_BETTER, C_WORSE = MUTED['green'], MUTED['slate']
for i, (lab, f, sign) in enumerate(metrics):
    d, se, n, pr = diff(mppi, fixed, f)
    y = len(metrics) - 1 - i
    col = C_BETTER if d * sign > 0 else C_WORSE                # colour by valence, not by sign
    a2.barh(y, d, .6, color=col, zorder=2, hatch=None if d * sign > 0 else '...', edgecolor='white', linewidth=0)
    a2.errorbar(d, y, xerr=se, color=INK, capsize=2.5, lw=.9, zorder=3)
    a2.text(.105, y, f'{d:+.3f} ± {se:.3f}', va='center', fontsize=9, ha='left')
    info28.append((lab.replace('\n', ' '), round(mean_se(fixed, f)[0], 3), round(mean_se(mppi, f)[0], 3), round(d, 3), round(se, 3)))
a2.axvline(0, color=INK, lw=.8)
a2.axhline(len(metrics) - 4.5, color=INK2, lw=.7, ls=':')
a2.set_yticks(range(len(metrics)), [m[0].replace('\n', ' ') + (' (higher = better)' if m[2] > 0 else ' (lower = better)')
                                    for m in metrics][::-1], fontsize=9)
a2.bar(0, 0, color=C_BETTER, label='better with MPPI')
a2.bar(0, 0, color=C_WORSE, hatch='...', edgecolor='white', linewidth=0, label='worse with MPPI')
a2.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.13), ncol=2, fontsize=9)
a2.set_xlim(-.1, .17)
a2.set_xlabel('MPPI − no refinement, paired (±1 s.e.)')
a2.grid(axis='x', alpha=.25, zorder=0)
fig.suptitle('What MPPI changes: final config vs. the same config without refinement (300 scenes × seeds 0/2/3 = 900 episodes)',
             fontsize=10.5)
fig.tight_layout()
save(fig, '28_mppi_vs_none_by_stage.png')
print('28', info28)

# ================================================================ 29 noise screen stages
rows29 = [('no refinement (τ 0.15)', subset(fixed, S0), C_NOREF),
          ('final (MPPI)', mppi0, C_MPPI),
          ('MPPI + noise scale 0.5 on half', run('results/noise-screen-n300', seeds=(0,), **FINAL, noise_scale=.5, noise_frac=.5), MUTED['teal']),
          ('MPPI + noise scale 0.7 on all', run('results/noise-screen-n300', seeds=(0,), **FINAL, noise_scale=.7, noise_frac=1.), MUTED['purple'])]
fig, ax = plt.subplots(figsize=(9, 5))
w = .8 / len(rows29)
info29 = []
for j, (lab, eps, col) in enumerate(rows29):
    vals = [mean_se(eps, reach(k)) for k in (1, 2, 3, 4)]
    xx = np.arange(4) + (j - (len(rows29) - 1) / 2) * w
    d, se, _, _ = diff(eps, mppi0)
    extra = '' if eps is mppi0 else f', {d:+.2f} ± {se:.2f} vs. MPPI'
    ax.bar(xx, [v[0] for v in vals], w * .9, color=col, label=f'{lab}: {mean_se(eps)[0]:.3f}{extra}', zorder=2)
    ax.errorbar(xx, [v[0] for v in vals], yerr=[v[1] for v in vals], fmt='none', ecolor=INK, lw=.8, capsize=2, zorder=3)
    for xi, v in zip(xx, vals):
        ax.text(xi, v[0] + v[1] + .012, f'{v[0]:.2f}', ha='center', fontsize=9, rotation=90, va='bottom')
    info29.append((lab, round(mean_se(eps)[0], 3), [round(v[0], 3) for v in vals], round(d, 3), round(se, 3), round(ratio_full(eps), 2)))
ax.set_xticks(range(4), ['≥ 1 box', '≥ 2 boxes', '≥ 3 boxes', 'all 4 boxes'])
ax.set_ylim(0, 1.1)
ax.set_yticks(np.arange(0, 1.01, .2))
ax.set_ylabel('fraction of episodes reaching the stage (±1 s.e.)')
ax.grid(axis='y', alpha=.25, zorder=0)
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.1), ncol=2, fontsize=9,
          title='config: mean boxes (paired diff ± s.e.)', title_fontsize=9)
ax.set_title('Lower initial noise for policy proposals, on top of MPPI (300 scenes × seed 0)', fontsize=10.5)
save(fig, '29_noise_scale_stages.png')
print('29', info29)
