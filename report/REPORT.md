# A better test-time planner for four-box stacking (Planning track)

CIS 6280 final project. Code: <https://github.com/LiYifei1218/cis6280-project> (branch `planning`;
branch `main` is the untouched course commit `9540172`, so `git diff main planning` shows every change).

## Summary

The world model, the policy and `goals.npz` are frozen and unchanged. Only the planner
(`GoalPlanningAgent` in `assignment/training/planning/agent.py`) was changed.

| Agent (300 validation scenes × sample seeds 0, 2, 3 = 900 episodes) | seed 0 | seed 2 | seed 3 | **mean boxes** | compute vs. baseline planner |
|---|---|---|---|---|---|
| No planning (staff: 1.27) | 1.197 | 1.327 | 1.280 | 1.268 | 0.29× |
| Baseline planner (staff: 1.41) | 1.407 | 1.373 | 1.387 | 1.389 | 1.00× (72.5 s) |
| **Ours** | 2.347 | 2.200 | 2.297 | **2.281** | **1.88×** (136.2 s) |

Our planner stacks **+0.89 ± 0.05** more boxes per episode than the baseline planner on the same
machine, at 1.88× its compute (the limit is 3×). The fraction of episodes with all four boxes
stacked goes from 2.4% to 17.4%.

Our config: `{"candidates":256,"generate":16,"execute":2,"tau":0.25,"score":"path","dwell":24,"skip":2}`.

## Problem and hypothesis

The baseline planner keeps a pointer into a list of subgoal images (one every 80 steps of a scripted
demonstration). Every 5 steps it samples 16 action chunks from the policy, predicts 16 future
latents for each with the world model, and executes the chunk whose **last** predicted latent is
closest to the current subgoal. The pointer moves on when the current latent is within a threshold
of the subgoal.

Before changing anything we looked at how it fails (900 staff episodes, 900 of our own, and
step-by-step traces of 24 episodes):

- Failure is mostly luck, not scene difficulty: the same scene scores almost independently across
  sample seeds, and the best of three seeds averages 2.14 boxes.
- 74% of unfinished episodes **stall**: the stack is intact and there is plenty of time left
  (median ≈ 1200 of 1795 steps), but the hand hovers empty above the stack and never starts the
  next reach. Only 3% run out of time; 20% knock the stack over.
- The subgoal pointer ends at 6 of 19 on average. It sticks at the "box placed" subgoals, so the
  planner keeps rewarding candidates that hover at the stack.
- The world model is accurate (one-step error 0.4, against 1.8–3.1 for predicting "no change"),
  so the problem is in how its predictions are used, not in the predictions.

Hypothesis: the planner fails because (1) it only scores the end of each 16-block prediction, which
is a poor signal when a subgoal is closer than 16 blocks or the hand should pass through it, (2) the
pointer gets stuck, and (3) 16 samples are too few to contain a chunk that starts the next reach.

## Method

Let `z` be the current latent, `g_m` the latent of subgoal `m`, and `gap_m` the baseline's
per-subgoal scale. Each planning step:

1. **Pointer update** (once per 5-step block). Advance the pointer while
   `‖z − g_m‖² < τ·gap_m` (τ = 0.25, as in the baseline), with two additions:
   - **skip = 2**: the same test is also applied to the next 2 subgoals; if one of them is reached
     the pointer jumps past it.
   - **dwell = 24**: if the pointer has not moved for 24 blocks (120 steps, 1.5× the subgoal
     spacing), advance it by one.
2. **Sample** N = 256 candidate chunks of 16 blocks from the frozen policy (baseline: 16), with the
   policy's default 10 diffusion steps, and **roll out** all of them in the frozen world model in one batch.
3. **Path score** (`score="path"`): the cost of a candidate is the *minimum* over its 16 predicted
   latents of the squared distance to the active subgoal,
   `cost_i = min_{t=1..16} ‖ẑ_{i,t} − g_m‖²` (baseline: `‖ẑ_{i,16} − g_m‖²`).
   A candidate is good if it reaches the subgoal at any point in the horizon.
4. **Execute** the first 2 blocks (10 steps) of the best candidate, then replan (baseline: 1 block).
   This halves the number of planning calls and pays for the larger N.

Everything is a constructor argument of `GoalPlanningAgent`; with the default arguments the code
reproduces the baseline. No simulator state, scene seed or per-scene information is used at test
time: the planner sees only the RGB frame and the goal images, like the baseline.

## Experiment A: ablation

300 scenes, sample seed 0. Baseline planner on the same episodes: 1.407. The standard error of each
mean is about 0.06, so differences below about 0.15 are not significant.

| Config | Mean boxes | ≥1 / ≥2 / ≥3 / 4 boxes | Compute |
|---|---|---|---|
| **Full** (256 candidates, execute 2, path, dwell, skip) | **2.347** | 0.92 / 0.77 / 0.46 / 0.20 | 1.88× |
| − path score (final-latent score) | 1.497 | 0.86 / 0.47 / 0.14 / 0.03 | 1.94× |
| − dwell | 2.207 | 0.86 / 0.73 / 0.42 / 0.20 | 1.88× |
| − skip | 2.360 | 0.92 / 0.77 / 0.47 / 0.20 | 1.87× |
| − dwell − skip (path only) | 2.167 | 0.83 / 0.73 / 0.41 / 0.19 | 1.88× |
| 128 candidates | 2.213 | 0.91 / 0.72 / 0.39 / 0.18 | 1.09× |
| 64 candidates | 2.007 | 0.92 / 0.67 / 0.32 / 0.10 | 0.78× |
| 16 candidates | 1.843 | 0.88 / 0.59 / 0.27 / 0.10 | 0.44× |
| 16 candidates, execute 1 | 1.853 | — | 0.99× |

- **The path score is the essential change.** Without it, 16× more candidates and the pointer fixes
  give only +0.09 over the baseline. With it alone at baseline compute (16 candidates, execute 1) the
  official 900-episode score is already 1.730 (+0.34 ± 0.04).
- **More candidates** is the second largest effect (1.84 → 2.35 from 16 to 256).
- **Dwell** adds about +0.15 on top (mostly by rescuing episodes that would place no box:
  ≥1 box 0.86 → 0.92). On its own, without the path score, it does nothing (+0.03 on 100 scenes).
- **Skip** makes no measurable difference. We kept it because the final config was fixed before
  this ablation was run.
- **Execute 2 vs. 1** costs nothing in score (1.843 vs. 1.853) and halves the compute.

## Experiment B: score vs. compute

![Score vs. compute](fig_compute.png)

300 scenes, sample seed 0; compute is mean `agent_s` per episode divided by the baseline planner's
72.46 s (32 workers on 4× RTX 5090, nothing else running). The score rises steadily with the number
of candidates and saturates near 256. Replanning every 2 blocks moves the whole curve left by 2×.
At 0.44× of the baseline's compute our planner already scores 1.84, and at about equal compute
(128 candidates, 1.09×) it scores 2.21.

## Analysis

**What changed.** With the final config stalls drop from 74% to 48% of episodes, and every stage
is reached more often (≥1 / ≥2 / ≥3 / 4 boxes: 0.85 / 0.41 / 0.10 / 0.02 → 0.93 / 0.75 / 0.43 / 0.17).

**Remaining failures.** Stalls are still the largest group (48%). Knocking the stack over became
more common (20% → 31%), simply because more episodes now reach tall stacks. The best of three
seeds per scene is 3.17, so sampling luck still matters a lot.

**What did not work.**

- *Scoring several upcoming subgoals* (`lookahead=1`): 1.11–1.27 vs. 1.52 on 100 scenes. Later
  subgoals pull the hand away before the current one is done.
- *Mean distance over the horizon* instead of the minimum: 1.25 vs. 1.52.
- *Looser arrival threshold* (τ = 0.5): 1.42 vs. 1.52.
- *Longer open-loop execution*: execute 4 / 8 gives 1.57 / 1.17 (vs. 1.84 for execute 2).
- *Stall detection + forced commitment*: detect a stall from latents and execute 8–16 blocks open
  loop: 1.77–1.84 vs. 1.85 without it. Not used in the final config.
- *Fewer diffusion steps to afford more candidates*: with execute 2, 256 candidates at 5 steps
  scores 2.09 (vs. 2.35 at 10 steps); 512 at 5 steps 2.12; 1024 at 3 steps 1.96. Sample quality
  matters more than sample count.
- *More than 256 candidates*: 384 scores 2.29 at 2.77×; no further gain.

**Why the latent is a weak progress signal.** The latent is dominated by hand pose. Adding one box
to the stack changes it by about as much as the arrival tolerance, and the nearest other subgoal is
usually the same phase of the *next* pick-and-place cycle. So the planner cannot reliably tell
"box placed" from "hand near the stack", which is why the pointer sticks and why the dwell timeout helps.

## Disclosures

- **Frozen parts**: world model `checkpoints/jepa/smwm-c3/model.pt`, policy
  `checkpoints/policy/df-smwm-c1-sigma04/policy.pt` and `goals.npz` are unmodified. Scenes, seeds,
  horizon, target count and the metric in `evaluate.py` are unmodified. No extra training, no extra data.
- **Test time**: no privileged state, simulator, scene seed or scripted controller is used.
- **Offline analysis**: the failure analysis used per-step simulator signals (hand contact, lifted
  boxes) on 24 traced validation episodes. The thresholds of the stall detector were tuned on those
  traces; that detector is a negative result and is **not** part of the final config.
- **Selection on validation**: all choices (N, execute, dwell, skip) were made on validation
  scenes with sample seed 0, which is also one of the three official seeds, so the seed-0 number
  (2.347) is slightly optimistic. Seeds 2 and 3 were run once, after the config was fixed
  (2.200 and 2.297).
- **Baselines** were re-run on our machine (1.268 and 1.389; staff 1.27 and 1.41). Rendering was
  checked against the staff reference frames. The compute ratio uses our own baseline run with the
  same worker count and GPUs.

## Reproducing the numbers

All result JSONs written by `evaluate.py` are in `results/` (each records its config and commit).

```bash
source .venv/bin/activate && export MUJOCO_GL=egl
python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --gpus 0,1,2,3 --workers 32 --out-dir runs/<name> \
  --configs '{"candidates":256,"generate":16,"execute":2,"tau":0.25,"score":"path","dwell":24,"skip":2}'
```

| Numbers | Config(s) passed to `--configs` (other flags as above) | JSONs |
|---|---|---|
| Baselines | `--kind df` with `{"generate":16,"execute":1}`; `--kind goal` with `{"candidates":16,"generate":16,"execute":1,"tau":0.25}` | `results/baselines-official-w32` |
| Official result | the config above | `results/official-final-c256-e2` |
| Path only / path + dwell + skip at 16 candidates (900 episodes) | baseline config plus `"score":"path"` (and `"dwell":24,"skip":2`) | `results/official-path-w32` |
| Ablation (seed 0) | full config with one option removed, or `candidates` 64 / 128 | `results/ablation-final-n300` |
| Compute curve (seed 0) | `candidates` 4–384, `execute` 1–8, `n_steps` 3 / 5 | `results/sweep-candidates-n300`, `sweep-execute-n300`, `screen-budget*-n300` |
| Negative results | `lookahead`, `"score":"mean"`, `tau`, `stall` / `retry` options | `results/screen1-n100`, `screen2-n100`, `screen-retry-n300` |

Code version: baselines at `9540172`; planner runs at `34e238f` and `e7ac2c5` (the planner code is
identical in later commits). The figure is drawn by `python report/make_figures.py`.

## AI-use statement

This project was carried out with Claude Code (Anthropic). Under the author's direction, the AI
assistant ran the baselines, analysed the failures, proposed and implemented the planner changes,
ran the experiments, and drafted this report. The author chose the track and which directions to
pursue, and reviewed the results and the text.
