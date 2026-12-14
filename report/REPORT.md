# A better test-time planner for four-box stacking (Planning track)

CIS 6280 final project. Code: <https://github.com/LiYifei1218/cis6280-project> (branch `planning`;
branch `main` is the untouched course commit `9540172`, so `git diff main planning` shows every change).

## Summary

The world model, the policy and `goals.npz` are frozen and unchanged. The only functional change is
the planner (`GoalPlanningAgent` in `assignment/training/planning/agent.py`); `evaluate.py` only
gained extra logging and shorter file names (see Disclosures).

| Agent (300 validation scenes × sample seeds 0, 2, 3 = 900 episodes) | seed 0 | seed 2 | seed 3 | **mean boxes** | compute vs. baseline planner |
|---|---|---|---|---|---|
| No planning (staff: 1.27) | 1.197 | 1.327 | 1.280 | 1.268 | 0.29× (21.0 s) |
| Baseline planner (staff: 1.41) | 1.407 | 1.373 | 1.387 | 1.389 | 1.00× (72.5 s; 74.9 s in the final run) |
| Ours without refinement | 2.400 | 2.310 | 2.390 | 2.367 | 1.86× (139.6 s) |
| **Ours (final)** | **2.630** | **2.473** | **2.523** | **2.542** | **2.56×** (191.9 s) |

Our final planner stacks **+1.15 ± 0.05** more boxes per episode than the baseline planner on the
same machine, at 2.56× its compute (limit 3×). Compute is mean `agent_s` per episode. The final
config's ratio is measured against a baseline run made in the same session, with the same 32 workers
on 4 RTX 5090s (74.9 s); against the earlier official baseline run (72.46 s, which also gave the
baseline and no-planning scores above) it is 2.65×.

![Official results](figures/01_official_results.png)

*Figure 1. Official results, 300 validation scenes × sample seeds 0, 2, 3 (900 episodes per agent).
Bars: mean ± 1 s.e.; markers: per-seed means; dotted lines: the staff's baselines; dashed: full
performance marks. Differences are paired on (seed, scene). `python report/make_outcome_figures.py`.*

Final config (all `GoalPlanningAgent` constructor arguments):

```json
{"candidates":256,"generate":16,"execute":2,"n_steps":10,"tau":0.15,"score":"path","dwell":24,"skip":2,
 "optimizer":"mppi","refine_iters":2,"mppi_temperature":1.0,"mppi_noise":0.2}
```

The refinement step (MPPI) was implemented by teammate Spencer Li. Everything else was implemented
by Yifei Li with an AI assistant (see the AI-use statement). The config was chosen partly on the
official seeds themselves; the Disclosures section gives a selection-adjusted estimate (≈ 2.51).

## Problem and hypothesis

The baseline planner keeps a pointer into a list of subgoal images (one every 80 steps of a scripted
demonstration). Every 5 steps it samples 16 action chunks from the policy, predicts 16 future
latents for each with the world model, and executes the chunk whose **last** predicted latent is
closest to the current subgoal. The pointer moves on when the current latent is within a threshold
of the subgoal.

![Subgoal images](cases/subgoals-scene102189.png)

*Figure 2. The 19 subgoal images of one validation scene (both 128-pixel cameras), the only
description of the task the planner gets. `python report/make_case_media.py`.*

Before changing anything we looked at how it fails (900 staff episodes, 900 of our own, and
step-by-step traces of 24 episodes):

- Failure is mostly luck, not scene difficulty: the same scene scores almost independently across
  sample seeds, and the best of three seeds averages 2.14 boxes.
- 74% of episodes **stall**: the stack is intact and there is plenty of time left (in stalls with
  at least one box, a median of ≈ 1440 of 1795 steps remain after the last placement; a fifth of
  the stalls never place a box), but the hand hovers empty above the stack or the goal zone and
  never starts the next reach. Only 3% run out of time; 20% lose the stack (end below their peak count).
- The subgoal pointer ends at 6 of 19 on average. It sticks at the "box placed" subgoals, so the
  planner keeps rewarding candidates that hover at the stack.
- The world model is accurate (one-step error 0.4, against 1.8–3.1 for predicting "no change"),
  so the problem is in how its predictions are used, not in the predictions.

![Baseline vs ours, planner internals](cases/trace-baseline-vs-ours.png)

*Figure 3. Planner internals on two episodes (scene 100072 with sample seed 0, scene 102189 with
sample seed 2), baseline and our final planner. Blue: arrival ratio `‖z − g_m‖²/gap_m` of the
current latent (log scale; the pointer advances when it drops below τ, dashed). Green: subgoal
pointer. Red: boxes stacked (scaled). The ratio is logged after the pointer update, so an arrival
shows only as a touch of the dashed line. The baseline's pointer stops moving for over 1000 steps
(after step 550 and step 110) while the hand hovers or fumbles at the next box; ours keeps moving,
mostly through the dwell timeout. Each episode was re-run with display cameras and
reproduced its official result exactly (`report/render_cases.py`, `scripts/media/run_cases.sh`).*

Hypothesis: the planner fails because (1) it only scores the end of each 16-block prediction, which
is a poor signal when a subgoal is closer than 16 blocks or the hand should pass through it, (2) the
pointer gets stuck, and (3) 16 samples are too few to contain a chunk that starts the next reach.

## Method

Notation: `z` is the current latent, `g_m` the latent of subgoal `m`, and `gap_m = ‖g_m − g_{m−1}‖²`
the baseline's per-subgoal scale (`g_{−1}` is the initial frame). A *plan* is a chunk of 16 action
blocks; a block is 5 control steps × 25 action dimensions = 125 values. Actions are handled in the
policy's normalised action space (`a = (raw − a_mean)/a_std`, statistics from the policy checkpoint). Each planning step:

1. **Pointer update** (once per executed block, also between replans). Advance the pointer while
   `‖z − g_m‖² < τ·gap_m` with **τ = 0.15** (baseline 0.25); the pointer never moves past the last
   subgoal. There are two additions:
   - **skip = 2**: the same test is also applied to the next 2 subgoals; if one of them is reached
     the pointer jumps past it. (The ablation shows this rule has no measurable effect.)
   - **dwell = 24**: if the pointer has not moved (by either rule) for 24 blocks (120 steps,
     1.5× the subgoal spacing), advance it by one.
2. **Sample** N = 256 plans from the frozen policy (baseline: 16), with its default 10 diffusion
   steps. When refinement is on, clip them to the executable raw action range [−1, 1] before the
   rollout. (Without refinement, as in the baseline, the unclipped samples are scored and only the
   executed blocks are clipped.)
3. **Roll out** all N plans in the frozen world model in one batch, giving predicted latents
   `ẑ_{i,1..16}`.
4. **Path score** (`score="path"`): the cost of plan `i` is the *minimum* over its 16 predicted
   latents of the squared distance to the active subgoal,
   `c_i = min_{t=1..16} ‖ẑ_{i,t} − g_m‖²` (baseline: `‖ẑ_{i,16} − g_m‖²`).
   A plan is good if it reaches the subgoal at any point in the horizon.
5. **Refine** (MPPI-style, 2 rounds). Each round, from the current population `{a_i, c_i}`:
   - weights `w_i = softmax(−(c_i − min_j c_j)/T)` with T = 1, and mean `ā = Σ_i w_i a_i`;
   - new population: the current best plan (the *incumbent*), `ā`, and 254 samples `ā + 0.2·ε`
     with `ε ~ N(0, I)` over all 16 × 125 normalised action values. All are clipped to the raw action range;
   - roll out and score the new population as in steps 3–4.

   Because the incumbent is kept, the predicted cost of the chosen plan never gets worse. Refinement
   adds 2 world-model rollouts of 256 plans per planning step (3 in total) but no policy calls.
6. **Execute** the first 2 blocks (10 steps) of the lowest-cost plan, then replan (baseline:
   1 block). This halves the number of planning steps and pays for the larger N.

Everything is a constructor argument of `GoalPlanningAgent`; with the default arguments the code
reproduces the baseline. No simulator state, scene seed or per-scene information is used at test
time: the planner sees only the RGB frame and the goal images, like the baseline. All random
numbers come from the agent's own generator, which the evaluator seeds per episode exactly as for
the baseline.

## Experiment A: ablation

**Adding the changes one at a time** (official setting, 900 episodes each; differences are paired
on scene and seed, ± one standard error). `agent_s` is the mean per episode; the ratio divides it by
the baseline run of the same session (72.46 s for the first four rows, 74.9 s for the last two),
so ratios from different sessions can differ by a few percent for the same work:

| Config | Mean boxes | Step gain | vs. baseline | `agent_s` | Compute |
|---|---|---|---|---|---|
| Baseline planner | 1.389 | | | 72.5 s | 1.00× |
| + path score | 1.730 | +0.341 ± 0.044 | +0.341 | 71.3 s | 0.98× |
| + dwell 24, skip 2 | 1.863 | +0.133 ± 0.028 | +0.474 | 71.5 s | 0.99× |
| + 256 candidates, execute 2 | 2.281 | +0.418 ± 0.052 | +0.892 | 136.2 s | 1.88× |
| + τ = 0.15 | 2.367 | +0.086 ± 0.044 | +0.978 | 139.6 s | 1.86× |
| + MPPI refinement (final) | **2.542** | +0.176 ± 0.050 | +1.153 | 191.9 s | 2.56× |

The τ step compares runs from two sessions; within one run (`results/tau015-official-4gpu`,
τ = 0.15 vs. a τ = 0.25 re-run) the gain is +0.074 ± 0.044. Replanning every 2 blocks instead of
every block costs no score but halves compute: 1.843 vs. 1.853 at 16 candidates and 2.213 vs.
2.223 at 128 candidates (300 scenes, seed 0); its gain in the table comes from the extra candidates
it pays for.

![Build-up](figures/20_buildup_waterfall.png)

*Figure 4. The table above as a chart: each bar adds one change (900 episodes each); grey: step
gain ± 1 s.e. `python report/make_ablation_figures.py`.*

**Removing one change from the final config** (300 scenes, sample seed 0; differences are paired
with the final config on the same 300 episodes, ± one standard error; compute is mean `agent_s` on
these episodes over the full-evaluation run's baseline (74.9 s), so the final row reads 2.55× here instead of
the 2.56× of all three seeds; the "− MPPI" row and the final row come from the full evaluation run
at commit `5e63c79`, the others from a separate run at commit `b394711`, which only adds the
`noise_scale` option, off by default; the planner code is otherwise identical):

| Config | Mean boxes | Diff vs. final | ≥1 / ≥2 / ≥3 / 4 boxes | Compute |
|---|---|---|---|---|
| **Final** | **2.630** | | 0.97 / 0.87 / 0.56 / 0.23 | 2.55× |
| − path score (final-latent score) | 1.457 | −1.173 ± 0.078 | 0.86 / 0.43 / 0.14 / 0.02 | 2.64× |
| − MPPI refinement (0 rounds)¹ | 2.400 | −0.230 ± 0.089 | 0.92 / 0.78 / 0.49 / 0.21 | 1.86× |
| 1 refinement round instead of 2 | 2.543 | −0.087 ± 0.079 | 0.95 / 0.84 / 0.55 / 0.21 | 2.23× |
| 128 candidates instead of 256 | 2.333 | −0.297 ± 0.076 | 0.93 / 0.80 / 0.45 / 0.15 | 1.61× |
| − dwell | 2.470 | −0.160 ± 0.045 | 0.90 / 0.82 / 0.50 / 0.25 | 2.54× |
| − skip | 2.630 | +0.000 ± 0.009 | 0.98 / 0.86 / 0.56 / 0.23 | 2.55× |

¹ Without refinement the proposals are also scored unclipped (step 2 of the Method).

![Leave-one-out ablation](figures/21_leave_one_out_diff.png)

*Figure 5. Leave-one-out ablation of the final config (300 scenes × seed 0), paired difference to
the final config ± 1 s.e., with each variant's mean and compute ratio.
`python report/make_ablation_figures.py`.*

**Earlier ablation without refinement** (τ = 0.25, 300 scenes, seed 0; baseline on the same
episodes 1.407):

| Config | Mean boxes | ≥1 / ≥2 / ≥3 / 4 boxes | Compute |
|---|---|---|---|
| Path + dwell + skip, 256 candidates, execute 2 | 2.347 | 0.92 / 0.77 / 0.46 / 0.20 | 1.88× |
| − path score (final-latent score) | 1.497 | 0.86 / 0.47 / 0.14 / 0.03 | 1.94× |
| − dwell | 2.207 | 0.86 / 0.73 / 0.42 / 0.20 | 1.88× |
| − skip | 2.360 | 0.92 / 0.77 / 0.47 / 0.20 | 1.87× |
| − dwell − skip (path only) | 2.167 | 0.83 / 0.73 / 0.41 / 0.19 | 1.88× |
| 128 / 64 / 16 candidates | 2.213 / 2.007 / 1.843 | — | 1.09× / 0.78× / 0.44× |
| 16 candidates, execute 1 | 1.853 | — | 0.99× |

Path scoring is still by far the most important change: without it the final config falls to
1.46, close to the baseline, even with 256 candidates and refinement. Next come the number of
candidates (−0.30 at 128), refinement (−0.23 without it) and the dwell timeout (−0.16 ± 0.05). A
second refinement round adds +0.09 ± 0.08 over one round, which is within noise. The skip rule has
no measurable effect: removing it changes the peak count in 8 of 300 episodes (re-running an
identical config changes about 0.5–1% of episodes) and leaves the mean unchanged (+0.000 ± 0.009).
It was also neutral in the earlier ablation above; we keep it in the config because it costs nothing and the reported runs
used it, but it should not be counted as a contribution. Refinement is not a cheaper substitute
for candidates: 128 candidates with two MPPI rounds (2.33 at 1.61×) do not beat 256 candidates
without refinement (2.40 at 1.86×; difference +0.07 ± 0.09).

**Refinement variants** (all on top of the τ = 0.15 config without refinement, 900 episodes each,
same run and commit):

| Variant | seed 0 / 2 / 3 | Mean | vs. no refinement | Compute |
|---|---|---|---|---|
| none | 2.400 / 2.310 / 2.390 | 2.367 | | 1.86× |
| time discount γ = 0.98 on the path cost | 2.377 / 2.310 / 2.497 | 2.394 | +0.028 ± 0.044 | 1.86× |
| CEM, 16 elites, 2 rounds | 2.557 / 2.423 / 2.447 | 2.476 | +0.109 ± 0.052 | 2.54× |
| CEM, 32 elites, 2 rounds | 2.270 / 2.423 / 2.283 | 2.326 | −0.041 ± 0.053 | 2.54× |
| **MPPI**, T = 1, noise 0.2, 2 rounds | 2.630 / 2.473 / 2.523 | **2.542** | **+0.176 ± 0.050** | 2.56× |

Only MPPI is clearly better than no refinement. It survives a correction for testing four variants
(Holm-adjusted p ≈ 0.002). MPPI vs. CEM-16 (+0.067 ± 0.051) is not significant. CEM fits a
diagonal Gaussian to the elites: it uses the same population as MPPI (incumbent, mean, 254 samples
`mean + std·ε`, all clipped), with the mean and per-dimension standard deviation (floored at 0.05
in normalised units) of the 16 or 32 lowest-cost plans of the current round. With the time
discount γ, the plan cost is `min_{t=1..16} [(1 + d_t)/γ^t − 1]` with `d_t = ‖ẑ_t − g_m‖²`.

## Experiment B: score vs. compute

![Score vs. compute](fig_compute.png)

*Figure 6. Score vs. compute (`python report/make_figures.py`).*

300 scenes, sample seed 0. Compute is mean `agent_s` per episode divided by the baseline planner's
72.46 s (32 workers on 4× RTX 5090, nothing else running); for the refinement runs this makes the
ratio about 3% higher than against the same-session baseline. The score rises steadily with the
number of candidates and saturates near 256. Replanning every 2 blocks moves the whole curve left
by 2×. At 0.44× of the baseline's compute our planner already scores 1.84. At about equal compute
(128 candidates, 1.09×) it scores 2.21. The purple curve is the final planner family
(τ = 0.15, execute 2), labelled with the number of candidates and MPPI rounds. Refinement is not a
cheaper substitute for candidates (128 candidates with 2 rounds is no better than 256 without), but
on top of 256 candidates two rounds add +0.23 ± 0.09 (2.40 → 2.54 → 2.63 at 1.92× → 2.30× → 2.63×;
each single round is within noise, +0.14 ± 0.08 and +0.09 ± 0.08). The
final config is the best point we measured under the 3× limit. A third round (about 2.97×, at the
limit) and refinement with more than 256 candidates (over the limit) were not tested.

## Analysis

**What changed.** Every stage is reached more often (fraction of the 900 episodes that reach
≥1 / ≥2 / ≥3 / 4 boxes):

| Agent | ≥1 | ≥2 | ≥3 | 4 | stall | stack lost | out of time | success | mean final count |
|---|---|---|---|---|---|---|---|---|---|
| Baseline planner | 0.854 | 0.410 | 0.100 | 0.024 | 74% | 20% | 3% | 2.0% | 1.14 |
| Ours without refinement | 0.928 | 0.778 | 0.460 | 0.201 | 46% | 34% | 4% | 16.0% | 1.88 |
| Ours (final, MPPI) | 0.963 | 0.846 | 0.537 | 0.197 | 41% | 40% | 5% | 14.1% | 1.98 |

Episode classes (a partition of all episodes): *success* = four boxes stacked at the end;
*stack lost* = the final count is below the peak; *out of time* = the last placement came within
450 steps of the horizon; *stall* = everything else (the stack is intact and the planner stopped
making progress with time left). Path scoring and more candidates mostly convert stalls into
progress. The median time per stage is close to the scripted pace (≈ 300 / 350 / 390 / 415 steps
for boxes 1–4, vs. 316 / 415 / 411 / 446 for the baseline).

![Outcome classes](figures/03_outcome_classes.png)

*Figure 7. How episodes end (900 episodes per agent, classes as defined above). Hatched: stalls
that never placed a box. `python report/make_outcome_figures.py`.*

![Placement times](figures/05_placement_time_cdf.png)

*Figure 8. Fraction of the 900 episodes that have placed box k by each step, with the scripted
placement times (dotted), for the baseline planner (blue), our planner without refinement (dashed)
and the final planner (red). Both of ours place every box at about the scripted pace when they place
it at all; the baseline's curves for boxes 2 and 3 climb slowly through the whole episode and end at
41% and 10%. `python report/make_outcome_figures.py`.*

![Episode timelines](figures/06_episode_timelines.png)

*Figure 9. The same 60 randomly chosen episodes (fixed random seed) under the baseline (left) and our
final planner (right): dots are placements, the coloured segment shows how the episode ended. Long
stall segments right after the first box dominate the baseline.*

**What MPPI adds, and what it costs.** MPPI raises the 1-, 2- and 3-box rates (+0.036, +0.068,
+0.077 over no refinement) but not the 4-box rate (0.197 vs. 0.201). It loses the stack more often:
40% vs. 34% of episodes end below their peak (+0.060 ± 0.022), and 3.6% vs. 2.2% drop a box on the
ground (+0.013 ± 0.008, not significant). Most of the extra stack losses come from reaching three
boxes more often: for a given peak count, the planners with and without MPPI lose the stack at the
same rate after one, two or three boxes (5 / 37–38 / 66%), and a three-box stack is lost about two
times in three. After four boxes MPPI ends below four more often (28% vs. 20% of 177 and 181
episodes, under 2 s.e.; Figure 11). With T = 1 the softmax weights are nearly uniform in mid-task states. In an exploratory offline
probe on 20 states from the scripted demonstration (its script is not in the repository, so the
numbers in this paragraph are indicative only), the effective sample size of the weights was 100–240
of 256. So `ā` is close to the plain average of the policy's
samples. The noise of 0.2 is about 2.6× the spread of the policy's own samples (std 0.077 per
action value). In practice MPPI here is a random search with wide noise around the average
proposal, not a local search around the best candidate. It finds plans with lower predicted cost,
but their actions are jerkier (about 4× the block-to-block jitter of policy samples). This seems to
help the hand leave a hover and start the next reach, and possibly to hurt the final placement (only
the loss rate after four boxes is higher, and not significantly; see above).
The metric counts the peak number of boxes, so the net effect is positive.

![MPPI by stage](figures/28_mppi_vs_none_by_stage.png)

*Figure 10. What MPPI changes: final config vs. the same config without refinement (900 episodes
each), stage rates, episode classes and ground falls (left) and paired differences ± 1 s.e. (right).
`python report/make_ablation_figures.py`.*

![Stack lost](figures/11_stack_lost.png)

*Figure 11. (a) Fraction of episodes that end below their peak, by peak count (grey numbers:
episodes with that peak). (b) Overall rates of ending below the peak and of a box falling to the
ground. 900 episodes per agent. `python report/make_outcome_figures.py`.*

**Remaining failures.** Stalls (41%) and lost stacks (40%) dominate. The frozen policy rarely
proposes a recovery motion after a failed grasp, and selection can only pick among proposals.
The best of three seeds per scene is 3.32 boxes, so sampling luck still matters a lot.
Figures 12–14 show a success and the two main failure modes of the final planner. In the stall
(Figure 13), after step ~650 the arrival test never fires again: the pointer only advances through
the dwell timeout (every 120 steps), and the arrival ratio stays near 1 (median 0.99). Apparently
none of the proposals takes the hand to the next box, so path scoring has nothing good to select.

![Success](cases/case-success-fast.png)

*Figure 12. Final planner, success (scene 102189, sample seed 2): boxes placed at steps
298 / 595 / 932 / 1347, slightly ahead of the scripted pace (grey lines). Bottom: boxes stacked (red) and arrival ratio (blue, log scale;
dashed: τ). The baseline places no box on this episode (video `cases/compare-nopl-base-final-s102189-sample2.mp4`).*

![Stall](cases/case-fail-stall.png)

*Figure 13. Final planner, stall (scene 102725, sample seed 0): two boxes by step ~550, then the hand
hovers for ~1250 steps with the stack intact.*

![Stack lost](cases/case-fail-stack-lost.png)

*Figure 14. Final planner, stack lost (scene 100035, sample seed 0): three boxes by step ~960; while
placing the fourth box on top (step ~1420) the tower topples and the episode ends with one box.*

Videos of these and 15 more episodes (both cameras, the agent's own 128-pixel view, its current
subgoal and a live timeline), side-by-side comparisons of the baseline, our planner without MPPI and
the final planner on the same episodes, and more figures are listed in `report/MEDIA.md`. The extra
camera views are for display only.

**What did not work.**

- *Scoring several upcoming subgoals* (`lookahead=1`): 1.11–1.27 vs. 1.52 on 100 scenes. Later
  subgoals pull the hand away before the current one is done.
- *Mean distance over the horizon* instead of the minimum: 1.25 vs. 1.52 (100 scenes).
- *Looser arrival threshold* (τ = 0.5): 1.42 vs. 1.52 (100 scenes). A tighter one (0.15) helped
  slightly (+0.086 ± 0.044 across sessions, +0.074 ± 0.044 within one run; 900 episodes).
- *Longer open-loop execution*: execute 4 / 8 gives 1.57 / 1.17 (vs. 1.84 for execute 2, 300 scenes).
- *Stall detection + forced commitment*: detect a stall from latents and execute 8–16 blocks open
  loop: 1.77–1.84 vs. 1.85 without it (300 scenes).
- *Fewer diffusion steps to afford more candidates*: with execute 1, 5 steps lose nothing
  (128 candidates: 2.22 at 1.34× vs. 2.22 at 2.35× with 10 steps; 256 at 5 steps: 2.35 at 2.22×).
  Combined with execute 2 they do: 256 candidates at 5 steps score 2.09 (vs. 2.35 at 10 steps,
  −0.26 ± 0.09); 512 at 5 steps 2.12; 1024 at 3 steps 1.96. Cheaper samples executed for longer
  are worse.
- *More than 256 candidates*: 384 scores 2.29 at 2.77×; no further gain.
- *Time discount on the path cost* (γ = 0.98) and *CEM with 32 elites*: no gain (table above).
- *Adaptive execution length* (`adaptive_execute`, with and without a γ = 0.95 discount): dropped
  after a 5-scene smoke test, before the full evaluation.
- *Lower initial noise for the policy's sampler* (an idea from other teams' presentations): start
  the flow sampler from `s·ε` instead of `ε` for some of the candidates. On top of MPPI (300 scenes,
  seed 0): s = 0.5 for half of the candidates 2.313, s = 0.7 for all 2.233, vs. 2.630 (−0.32 ± 0.08
  and −0.40 ± 0.08). Low-noise samples are near-duplicates: the spread across 256 candidates drops
  about 10× at s = 0.5. Path scoring and refinement need diverse proposals. Teams that reported a
  gain used 1–16 candidates.

![What did not work](figures/27_what_did_not_work.png)

*Figure 15. Every negative result as a paired difference to the config it modifies, on the same
episodes (± 1 s.e.; dark bars: more than 2 s.e. from zero). The reference differs per group and is
named in brackets. `python report/make_ablation_figures.py`.*

**Why the latent is a weak progress signal.** The latent is dominated by hand pose. Adding one box
to the stack changes it by about as much as the arrival tolerance, and the nearest other subgoal is
usually the same phase of the *next* pick-and-place cycle. So the planner cannot reliably tell
"box placed" from "hand near the stack", which is why the pointer sticks and why the dwell timeout helps.

**Other teams.** These numbers are taken from the other teams' presentations; we did not reproduce
them, and their machines and baselines differ. Several Planning-track teams reached the same
diagnosis independently: endpoint scoring is the main weakness, and a "closest point along the
predicted path" score is the main fix. Teams that kept endpoint scoring saw little gain from more
candidates, while with path scoring more candidates help monotonically for us. Among planners that
only select or refine proposals from the frozen models, the best other result we saw was 2.29 at
2.22× compute. Entries that scored higher (2.70–2.75) added scripted controllers or trained
perception heads.

## Disclosures

- **Frozen parts**: world model `checkpoints/jepa/smwm-c3/model.pt`, policy
  `checkpoints/policy/df-smwm-c1-sigma04/policy.pt` and `goals.npz` are unmodified. Scenes, seeds,
  horizon, target count and the metric in `evaluate.py` are unmodified. No extra training, no extra data.
- **`evaluate.py` was edited** (commit `5e63c79`), but only to log planner statistics per episode
  and to shorten very long output filenames with a hash. The final-config JSONs were written by
  this version. A baseline re-run with it gives the same mean as the untouched evaluator (1.389;
  99% of episodes identical).
- **Test time**: no privileged state, simulator, scene seed or scripted controller is used.
- **Offline analysis**: the failure analysis used per-step simulator signals (hand contact, lifted
  boxes) on 24 traced validation episodes. The thresholds of the stall detector were tuned on those
  traces; that detector is a negative result and is **not** part of the final config.
- **Selection on the official seeds**: there is no separate test set. Path scoring was screened on
  the first 100 validation scenes with sample seeds 0, 2 and 3. The other earlier choices
  (candidates, execute, dwell, skip) were made on validation scenes with sample seed 0, one of the
  three official seeds. τ = 0.15 and the refinement method (MPPI among four variants) were chosen
  on all three official seeds. The MPPI settings (T = 1, noise 0.2, 2 rounds) were not tuned; they
  came from a 5-scene smoke test (`results/planner-5080-smoke-gamma095`), which also screened
  adaptive execution. Shrinking the four variants' gains toward their mean (empirical Bayes,
  `τ² = max(0, var(g) − mean(se²))`, `g_i ← ḡ + τ²/(τ² + se_i²)·(g_i − ḡ)`;
  `python report/analysis/selection_adjust.py`) puts the MPPI gain at +0.145 instead of +0.176,
  i.e. a selection-adjusted score of about 2.51.
- **Baselines** were re-run on our machine (1.268 and 1.389; staff 1.27 and 1.41). Rendering was
  checked against the staff reference frames. The compute ratio uses a baseline run with the same
  worker count and GPUs, made in the same session as the final config (74.9 s; 72.5 s in the earlier
  baseline run).
- **Other teams' presentations** were read after our method was fixed. The one idea we took from them
  (lower sampler noise) did not help and is not in the final config.

## Reproducing the numbers

All result JSONs written by `evaluate.py` are in `results/` (each records its config and commit).

```bash
source .venv/bin/activate && export MUJOCO_GL=egl
python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --gpus 0,1,2,3 --workers 32 --out-dir runs/<name> \
  --configs '{"candidates":256,"generate":16,"execute":2,"n_steps":10,"tau":0.15,"score":"path","dwell":24,"skip":2,"optimizer":"mppi","refine_iters":2,"mppi_temperature":1.0,"mppi_noise":0.2}'
```

The final-config run and its same-session baseline, plus the refinement variants, were launched by
`results/planner-5090-full-gamma098/run_full_eval.sh`, which calls `scripts/run_planner_experiments.py`
with the experiments in `experiments/planner_variants.json`.

Rows marked "seed 0" used `--sample-seeds 0`; the 100-scene screens used `--scenes 100`; all other
flags are as above.

| Numbers | Config(s) passed to `--configs` | Episodes | JSONs |
|---|---|---|---|
| Baselines | `--kind df` with `{"generate":16,"execute":1}`; `--kind goal` with `{"candidates":16,"generate":16,"execute":1,"tau":0.25}` | 300 × 3 | `results/baselines-official-w32` |
| Final config, same-session baseline, refinement variants | the config above; `experiments/planner_variants.json` | 300 × 3 | `results/planner-5090-full-gamma098` |
| τ 0.15 vs. τ 0.25 within one run | the τ 0.25 config below, and the same with `"tau":0.15` | 300 × 3 | `results/tau015-official-4gpu` |
| 256 candidates, execute 2, τ 0.25 | `{"candidates":256,"generate":16,"execute":2,"tau":0.25,"score":"path","dwell":24,"skip":2}` | 300 × 3 | `results/official-final-c256-e2` |
| Path only / path + dwell + skip at 16 candidates | baseline config plus `"score":"path"` (and `"dwell":24,"skip":2`) | 300 × 3 | `results/official-path-w32` |
| Ablation of the final config | final config with `"score":"final"`, `"dwell":0`, `"skip":0`, `"candidates":128` or `"refine_iters":1` | 300, seed 0 | `results/ablation-mppi-n300` |
| Earlier ablation | τ 0.25 config with one option removed, or `candidates` 64 / 128 | 300, seed 0 | `results/ablation-final-n300` |
| Compute curve, execute and `n_steps` screens | `candidates` 4–384, `execute` 1–8, `n_steps` 3 / 5 | 300, seed 0 | `results/sweep-candidates-n300`, `sweep-execute-n300`, `screen-budget*-n300` |
| Negative results | `lookahead`, `"score":"mean"`, `tau`; `stall` / `retry`; `noise_scale` / `noise_frac` | 100 × 1–3; 300, seed 0 | `results/screen1-n100`, `screen2-n100`; `screen-retry-n300`; `noise-screen-n300` |
| Smoke test of the refinement variants (run by Spencer Li on an RTX 5080; used only to choose variants) | `experiments/planner_variants.json` with γ 0.95 | 5 | `results/planner-5080-smoke-gamma095` |

Figure 6 (`python report/make_figures.py`) plots every 300-scene, seed-0 JSON under `results/`
that matches one of its series. Besides the directories of the compute-curve row, it uses
`official-path-w32`, `screen-retry-n300`, `ablation-final-n300`, `official-final-c256-e2`,
`tau015-official-4gpu`, `planner-5090-full-gamma098` and `ablation-mppi-n300`. The `n_steps` runs
and execute 4 / 8 are quoted in the text only. The Analysis tables (stage rates, failure classes,
stage times, best of three seeds, paired MPPI deltas) come from
`python report/analysis/failure_classes.py`, and the selection-adjusted estimate from
`python report/analysis/selection_adjust.py`. The failure analysis of the baseline on 24 traced
episodes (hand contact, pointer traces, one-step world-model error) and the MPPI weight probe were
exploratory; their scripts are not included.

The other figures are drawn by `python report/make_outcome_figures.py` (Figures 1, 7–9, 11),
`python report/make_ablation_figures.py` (Figures 4, 5, 10, 15) and `python report/make_case_media.py`
(Figures 2, 3, 12–14 and all videos), the last after re-running the shown episodes with
`scripts/media/run_cases.sh` and `run_cases2.sh` (about two minutes on 4 GPUs; every re-run reproduced
its official episode exactly). `report/MEDIA.md` lists every figure and video.

Code version (each JSON records it): baselines at `9540172`; planner runs at `090996c` (100-scene
screens), `34e238f`, `e7ac2c5`, `8dcbd01`, `3df95b7` (smoke test, uncommitted edits), `5e63c79` and
`b394711`. The code of earlier options is unchanged in later commits, and the defaults reproduce
the baseline.

## AI-use statement

This project was carried out with Claude Code (Anthropic). Under Yifei Li's direction, the AI
assistant ran the baselines, analysed the failures, proposed and implemented the path score, the
pointer changes and the compute trade-offs, ran the experiments, and drafted this report. It also
used sub-agents to:

- review the teammate's code and check that it had no effect when switched off;
- recompute and check every statistic in this report;
- read the other teams' presentation slides.

Teammate Spencer Li implemented the time discount, CEM and MPPI options and the experiment launcher.
The authors chose the track and the directions to pursue, and reviewed the results and the text.
