"""Case-study videos, filmstrips and planner-trace figures from episodes recorded by render_cases.py.

Run from the repository root after /root/run_cases.sh (records into runs/cases/):
    python report/make_case_media.py
Writes into report/cases/:
    case-<name>.mp4         both cameras, what the planner sees, its current subgoal, and a live timeline
    case-<name>.png         filmstrip of key moments with the timeline underneath
    compare-*.mp4           the same scene and sample seed under different agents, side by side
    grid-successes.mp4      four successful episodes of the final planner
    grid-failures.mp4       the failure modes of the final planner at once
    trace-*.png             planner internals (pointer, arrival ratio vs. tau, boxes) for several cases
The extra camera views are for display only; the agent only received the 128-pixel frames.
"""
import os

import imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RUNS, OUT = 'runs/cases', 'report/cases'
H, DT, EVERY, FPS = 1795, 0.1, 2, 40        # control step = 0.1 s of simulated time, frames every 2 steps
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
F = {k: ImageFont.truetype(BOLD if b else FONT, s) for k, (b, s) in
     dict(title=(1, 22), sub=(0, 15), small=(0, 13), label=(1, 15)).items()}
AGENT = dict(final=('Ours (final, MPPI)', (153, 10, 26)), base=('Baseline planner', (47, 111, 176)),
             nopl=('No planning', (110, 110, 110)), fixed=('Ours without MPPI', (224, 138, 44)))
SCRIPTED = (288, 642, 1027, 1454)

CASES = [  # name, file, title, one-line explanation
    ('success-fast', 'final-s102189-sample2', 'Success: four boxes at scripted pace',
     'Boxes placed at steps 298 / 595 / 932 / 1347, slightly ahead of the scripted 288 / 642 / 1027 / 1454.'),
    ('success-2', 'final-s101064-sample3', 'Success', 'Four boxes stacked, close to the scripted pace.'),
    ('success-3', 'final-s100795-sample0', 'Success', 'Four boxes stacked.'),
    ('success-4', 'final-s100072-sample0', 'Success (baseline stalls on this episode)', 'Four boxes stacked.'),
    ('success-5', 'final-s101260-sample2', 'Success', 'Four boxes stacked.'),
    ('success-6', 'final-s102601-sample3', 'Success', 'Four boxes stacked.'),
    ('fail-stall', 'final-s102725-sample0', 'Failure: stall after two boxes',
     'The stack is intact and ~1250 steps remain, but the hand hovers and never starts the next reach.'),
    ('fail-no-grasp', 'final-s101299-sample0', 'Failure: first grasp never succeeds',
     'The hand keeps missing or dropping the first box; no box is ever placed.'),
    ('fail-stack-lost', 'final-s100035-sample0', 'Failure: stack knocked over',
     'Three boxes placed, then the stack is disturbed and ends with one box.'),
    ('fail-ground', 'final-s100236-sample0', 'Failure: box falls to the ground',
     'Two boxes placed late (steps ~790 and ~1220), then a box ends up on the ground and none stay stacked.'),
    ('fail-out-of-time', 'final-s100057-sample0', 'Out of time: slow third and fourth box',
     'Three boxes placed, the third only at step ~1500; not enough time is left for the fourth.'),
    ('fail-stall-1', 'final-s100183-sample0', 'Failure: stall after one box',
     'One box placed at step ~280; the hand never picks up the second box.'),
    ('fail-stack-lost-2', 'final-s100169-sample0', 'Failure: stack knocked over (2 → 1)',
     'Two boxes placed, then the top box is knocked off while reaching for the third.'),
    ('fail-no-grasp-2', 'final-s100463-sample2', 'Failure: no box placed',
     'The hand never completes the first pick-and-place.'),
    ('mppi-costs-stack', 'final-s100449-sample0', 'Stack lost where the planner without MPPI succeeds',
     'Three boxes, then the stack is lost; without MPPI the same episode stacks all four.'),
    ('fixed-stall', 'fixed-s100306-sample0', 'Stall after two boxes (MPPI succeeds on this episode)',
     'Without refinement the hand hovers after two boxes.'),
    ('baseline-stall', 'base-s100072-sample0', 'Baseline planner: stall after one box',
     'Typical baseline failure: one box placed, then the hand hovers above the stack for ~1400 steps.'),
    ('baseline-no-box', 'base-s102189-sample2', 'Baseline planner: no box placed', 'The baseline never completes a placement.'),
]
COMPARE = [  # file stem without the agent prefix, agents left to right
    ('s102189-sample2', ('nopl', 'base', 'final')),
    ('s101064-sample3', ('base', 'final')),
    ('s100795-sample0', ('base', 'final')),
    ('s100072-sample0', ('base', 'final')),
    ('s100306-sample0', ('base', 'fixed', 'final')),
    ('s100795-sample0', ('base', 'fixed', 'final')),
    ('s100449-sample0', ('base', 'fixed', 'final')),
]


def load(stem):
    p = f'{RUNS}/{stem}.npz'
    if not os.path.exists(p):
        return None
    e = dict(np.load(p))
    e['stem'] = stem
    e['boxes'] = np.r_[e['placed'][1:], e['final_placed']]  # placed count after each saved frame's step
    return e


def writer(path):
    return imageio.get_writer(path, fps=FPS, codec='libx264', quality=8, macro_block_size=1,
                              ffmpeg_params=['-movflags', '+faststart', '-pix_fmt', 'yuv420p'])


def block_at(e, step):
    return min(np.searchsorted(e['block_step'], step, side='right')-1, len(e['block_step'])-1)


def timeline_img(e, w, h, upto=None):
    """Live timeline drawn with PIL: boxes placed (step function), log arrival ratio vs. tau, pointer."""
    img = Image.new('RGB', (w, h), (250, 250, 250))
    d = ImageDraw.Draw(img)
    L, R, T, B = 58, 12, 10, 26
    pw, ph = w-L-R, h-T-B
    X = lambda s: L+pw*s/H
    d.rectangle([L, T, L+pw, T+ph], outline=(200, 200, 200))
    for s in SCRIPTED:
        d.line([X(s), T, X(s), T+ph], fill=(215, 215, 215))
    for t in range(0, H+1, 300):
        d.text((X(t)-10, T+ph+5), f'{t}', font=F['small'], fill=(90, 90, 90))
    d.text((4, T), 'boxes', font=F['small'], fill=(153, 10, 26))
    if 'block_ratio' in e:
        d.text((4, T+18), 'ratio', font=F['small'], fill=(47, 111, 176))
        d.text((4, T+36), 'subgoal', font=F['small'], fill=(58, 143, 92))
        d.text((4, T+54), '(ratio: log)', font=F['small'], fill=(47, 111, 176))
    upto = H if upto is None else upto
    # boxes
    st, bx = e['steps'], e['boxes']
    m = st <= upto
    pts = [(X(s), T+ph-ph*b/4) for s, b in zip(st[m], bx[m])]
    if len(pts) > 1:
        d.line(pts, fill=(153, 10, 26), width=3)
    if 'block_ratio' in e:
        bs = e['block_step']; mm = bs <= upto
        lo, hi = np.log10(0.03), np.log10(30.)
        Y = lambda r: T+ph-ph*(np.clip(np.log10(max(r, 1e-6)), lo, hi)-lo)/(hi-lo)
        tau = float(e['tau'])
        d.line([L, Y(tau), L+pw, Y(tau)], fill=(47, 111, 176), width=1)
        d.text((L+pw-62, Y(tau)-16), f'τ = {tau:g}', font=F['small'], fill=(47, 111, 176))
        pts = [(X(s), Y(r)) for s, r in zip(bs[mm], e['block_ratio'][mm])]
        if len(pts) > 1:
            d.line(pts, fill=(47, 111, 176), width=1)
        n = len(e['goal_frames'])
        pts = [(X(s), T+ph-ph*i/(n-1)) for s, i in zip(bs[mm], e['block_index'][mm])]
        if len(pts) > 1:
            d.line(pts, fill=(58, 143, 92), width=2)
    if upto < H:
        d.line([X(upto), T, X(upto), T+ph], fill=(0, 0, 0), width=2)
    return img


def fit(a, w, h):
    return Image.fromarray(a).resize((w, h), Image.BILINEAR)


def case_video(name, e, title, text):
    agent = e['stem'].split('-')[0]
    color = AGENT[agent][1]
    V, side, head, tl = 400, 400, 64, 150
    W = 2*V+side
    with writer(f'{OUT}/case-{name}.mp4') as wr:
        for t in list(range(len(e['frames'])))+[len(e['frames'])-1]*FPS:
            step = int(e['steps'][t])
            c = Image.new('RGB', (W, head+V+tl), (255, 255, 255))
            d = ImageDraw.Draw(c)
            d.rectangle([0, 0, W, head-1], fill=color)
            d.text((12, 6), f'{AGENT[agent][0]} — {title}', font=F['title'], fill=(255, 255, 255))
            d.text((12, 38), text, font=F['small'], fill=(255, 255, 255))
            status = f'step {step:4d} / {H}    boxes stacked {int(e["boxes"][t])} / 4'
            d.text((W-d.textlength(status, font=F['label'])-12, 40), status, font=F['label'], fill=(255, 255, 255))
            for k in range(2):
                c.paste(fit(e['frames'][t][k], V, V), (k*V, head))
            b = block_at(e, step) if 'block_step' in e else None
            if b is not None:
                c.paste(fit(e['block_frame'][b], side, side//2), (2*V, head+22))
                d.text((2*V+8, head+3), 'what the agent sees (128 px, 2 cameras)', font=F['small'], fill=(40, 40, 40))
                if 'block_index' in e:
                    m = int(e['block_index'][b])
                    c.paste(fit(e['goal_frames'][m], side, side//2), (2*V, head+V//2+40))
                    d.text((2*V+8, head+V//2+21), f'current subgoal {m+1} / {len(e["goal_frames"])}', font=F['small'],
                           fill=(40, 40, 40))
                else:
                    d.text((2*V+8, head+V//2+40), 'no subgoals (policy only)', font=F['small'], fill=(40, 40, 40))
            c.paste(timeline_img(e, W, tl, step), (0, head+V))
            wr.append_data(np.asarray(c))


def key_steps(e):
    """Start, each placement (a few frames later, once the box has settled), then the rest of the episode."""
    last = len(e['frames'])-1
    st = [min(int(s)+8, last) for s in np.flatnonzero(np.diff(np.r_[0, e['boxes']]) > 0)]
    idx = [0]+st
    if not bool(e['success']) and len(idx) < 7:
        idx += [int(x) for x in np.linspace(idx[-1], last, 8-len(idx))[1:]]
    elif idx[-1] != last:
        idx.append(last)
    idx = sorted(set(idx))
    if len(idx) > 7:
        idx = [idx[i] for i in np.linspace(0, len(idx)-1, 7).round().astype(int)]
    return idx


def filmstrip(name, e, title, text):
    agent = e['stem'].split('-')[0]
    idx = key_steps(e)
    fig = plt.figure(figsize=(max(2.1*len(idx), 9), 4.3), dpi=170)
    gs = fig.add_gridspec(2, len(idx), height_ratios=[2.2, 1.2], hspace=.22, wspace=.04)
    for j, i in enumerate(idx):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(e['frames'][i][0]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'step {int(e["steps"][i])}\n{int(e["boxes"][i])} box' + ('es' if e['boxes'][i] != 1 else ''), fontsize=8)
    ax = fig.add_subplot(gs[1, :])
    ax.step(e['steps'], e['boxes'], where='post', color='#990a1a', lw=2, label='boxes stacked')
    ax.set_ylim(-.2, 4.3); ax.set_xlim(0, H); ax.set_ylabel('boxes', fontsize=8)
    for s in SCRIPTED:
        ax.axvline(s, color='#cccccc', lw=.8, zorder=0)
    for i in idx:
        ax.axvline(e['steps'][i], color='black', lw=.6, ls=':')
    if 'block_ratio' in e:
        a2 = ax.twinx()
        a2.semilogy(e['block_step'], e['block_ratio'], color='#2f6fb0', lw=.6, alpha=.8, label='arrival ratio')
        a2.axhline(float(e['tau']), color='#2f6fb0', ls='--', lw=.8)
        a2.set_ylabel('‖z − g‖² / gap', fontsize=8, color='#2f6fb0'); a2.set_ylim(.02, 40)
        a2.tick_params(labelsize=7)
    ax.set_xlabel('control step (grey lines: scripted placement times; dotted: frames above; dashed: τ)', fontsize=8)
    ax.tick_params(labelsize=7)
    fig.suptitle(f'{AGENT[agent][0]} — {title}\n{text}', fontsize=9.5, y=1.07)
    fig.savefig(f'{OUT}/case-{name}.png', bbox_inches='tight')
    plt.close(fig)


def compare_video(stem, agents):
    eps = [load(f'{a}-{stem}') for a in agents]
    if any(x is None for x in eps):
        print('missing for compare', stem, agents); return
    V, head = 420, 62
    total = max(len(x['frames']) for x in eps)
    with writer(f'{OUT}/compare-{"-".join(agents)}-{stem}.mp4') as wr:
        for t in list(range(total))+[total-1]*FPS:
            c = Image.new('RGB', (V*len(eps), V+head), (255, 255, 255))
            d = ImageDraw.Draw(c)
            for k, (a, x) in enumerate(zip(agents, eps)):
                i = min(t, len(x['frames'])-1)
                c.paste(fit(x['frames'][i][0], V, V), (k*V, head))
                d.rectangle([k*V, 0, (k+1)*V-1, head-1], fill=AGENT[a][1])
                d.text((k*V+12, 6), AGENT[a][0], font=F['title'], fill=(255, 255, 255))
                s = f'boxes stacked: {int(x["boxes"][i])} / 4' + ('   (done)' if i == len(x['frames'])-1 and t > i else '')
                d.text((k*V+12, 36), s, font=F['sub'], fill=(255, 255, 255))
                if k:
                    d.line([k*V, 0, k*V, V+head], fill=(255, 255, 255), width=2)
            stamp = f'{min(t, total-1)*EVERY*DT:4.0f} s'
            d.text((V*len(eps)-d.textlength(stamp, font=F['sub'])-10, head+8), stamp, font=F['sub'], fill=(255, 255, 255))
            wr.append_data(np.asarray(c))


def grid_video(path, items, cols, V=360):
    eps = [(lab, load(f)) for lab, f in items]
    eps = [(lab, e) for lab, e in eps if e is not None]
    if not eps:
        return
    rows = (len(eps)+cols-1)//cols
    head = 40
    total = max(len(e['frames']) for _, e in eps)
    with writer(path) as wr:
        for t in list(range(total))+[total-1]*FPS:
            c = Image.new('RGB', (cols*V, rows*(V+head)), (255, 255, 255))
            d = ImageDraw.Draw(c)
            for k, (lab, e) in enumerate(eps):
                x, y = (k % cols)*V, (k//cols)*(V+head)
                i = min(t, len(e['frames'])-1)
                c.paste(fit(e['frames'][i][0], V, V), (x, y+head))
                d.rectangle([x, y, x+V-1, y+head-1], fill=(40, 40, 48))
                d.text((x+8, y+3), lab, font=F['label'], fill=(255, 255, 255))
                d.text((x+8, y+21), f'boxes {int(e["boxes"][i])} / 4   step {int(e["steps"][i])}', font=F['small'],
                       fill=(220, 220, 220))
            wr.append_data(np.asarray(c))


def trace_figure(path, items, title):
    items = [(lab, load(f)) for lab, f in items]
    items = [(lab, e) for lab, e in items if e is not None and 'block_ratio' in e]
    if not items:
        return
    fig, axes = plt.subplots(len(items), 1, figsize=(9, 1.9*len(items)), dpi=170, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (lab, e) in zip(axes, items):
        n = len(e['goal_frames'])
        ax.semilogy(e['block_step'], e['block_ratio'], color='#2f6fb0', lw=.6, label='‖z − g_m‖² / gap_m')
        ax.axhline(float(e['tau']), color='#2f6fb0', ls='--', lw=.9, label='τ (arrival threshold)')
        ax.set_ylim(.02, 40); ax.set_ylabel('arrival ratio', fontsize=8)
        a2 = ax.twinx()
        a2.plot(e['block_step'], e['block_index']+1, color='#3a8f5c', lw=1.6, label='subgoal pointer')
        a2.step(e['steps'], e['boxes']*n/4, where='post', color='#990a1a', lw=1.6, label='boxes (scaled to 4)')
        a2.set_ylim(0, n+.5); a2.set_ylabel('pointer / boxes', fontsize=8)
        for s in SCRIPTED:
            ax.axvline(s, color='#cccccc', lw=.8, zorder=0)
        ax.set_title(f'{lab}   [τ = {float(e["tau"]):g}]', fontsize=9, loc='left')
        ax.tick_params(labelsize=7); a2.tick_params(labelsize=7)
    h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    axes[-1].set_xlabel('control step (grey: scripted placement times). Between placements the pointer of our planner '
                        'mostly advances by the dwell timeout (one subgoal per 24 blocks = 120 steps).', fontsize=8)
    axes[-1].set_xlim(0, H)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.suptitle(title, fontsize=10, y=.995)
    fig.legend(h1+h2, l1+l2, fontsize=7.5, ncol=4, loc='upper center', bbox_to_anchor=(.5, .965), frameon=False)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


def subgoal_figure(path, stem):
    e = load(stem)
    if e is None:
        return
    g = e['goal_frames']
    cols = 5
    rows = (len(g)+cols-1)//cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.6*cols, 1.55*rows), dpi=170)
    for k, ax in enumerate(axes.flat):
        ax.axis('off')
        if k < len(g):
            ax.imshow(g[k])
            ax.set_title(f'subgoal {k+1}', fontsize=7.5)
    fig.suptitle('The goal images the planner tracks for one scene: frames of a scripted demonstration every 80 steps, '
                 'both 128-pixel cameras.\nThe agent sees exactly these and its own 128-pixel frames; '
                 'in the scripted run, boxes are placed around subgoals 4, 8, 13 and 19.', fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for name, stem, title, text in CASES:
        e = load(stem)
        if e is None:
            print('missing', stem); continue
        filmstrip(name, e, title, text)
        case_video(name, e, title, text)
        print(name, stem, 'boxes', int(e['boxes'].max()), '->', int(e['final_placed']), 'steps', int(e['total_steps']), flush=True)
    for stem, agents in COMPARE:
        compare_video(stem, agents)
    grid_video(f'{OUT}/grid-successes.mp4', [(f'success {k+1}', s) for k, s in enumerate(
        ['final-s102189-sample2', 'final-s101064-sample3', 'final-s101260-sample2', 'final-s102601-sample3'])], 2)
    grid_video(f'{OUT}/grid-failures.mp4', [
        ('stall after 2 boxes', 'final-s102725-sample0'), ('first grasp never succeeds', 'final-s101299-sample0'),
        ('stack knocked over (3 → 1)', 'final-s100035-sample0'), ('box falls to the ground', 'final-s100236-sample0'),
        ('out of time (3 boxes)', 'final-s100057-sample0'), ('success, for reference', 'final-s102189-sample2')], 3)
    trace_figure(f'{OUT}/trace-success-vs-failures.png', [
        ('Ours: success (scene 102189, sample seed 2)', 'final-s102189-sample2'),
        ('Ours: stall after two boxes (102725, seed 0)', 'final-s102725-sample0'),
        ('Ours: first grasp never succeeds (101299, seed 0)', 'final-s101299-sample0'),
        ('Ours: stack knocked over (100035, seed 0)', 'final-s100035-sample0')],
        'What the planner tracks: subgoal pointer and arrival ratio of the current latent')
    trace_figure(f'{OUT}/trace-baseline-vs-ours.png', [
        ('Baseline planner (scene 100072, sample seed 0): stall after one box', 'base-s100072-sample0'),
        ('Ours on the same episode: four boxes', 'final-s100072-sample0'),
        ('Baseline planner (scene 102189, sample seed 2): no box', 'base-s102189-sample2'),
        ('Ours on the same episode: four boxes', 'final-s102189-sample2')],
        'Baseline vs. ours on the same episodes: the baseline pointer sticks, the ratio stays above τ')
    trace_figure(f'{OUT}/trace-mppi-effect.png', [
        ('Baseline planner (scene 100306, sample seed 0)', 'base-s100306-sample0'),
        ('Ours without MPPI, same episode', 'fixed-s100306-sample0'),
        ('Ours with MPPI, same episode', 'final-s100306-sample0')],
        'Same episode under three planners')
    subgoal_figure(f'{OUT}/subgoals-scene102189.png', 'final-s102189-sample2')
    print('done')
