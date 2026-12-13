# CIS 6280 final project — working notes

Handoff written 2026-11-30 from the session that set this machine up. It records the rules, the
measured baselines, and what is known so far. Update it when facts change.

## The task

Four-box stacking with a 22-joint simulated hand, RGB only. We are on the **Planning track**: the
world model, the policy and `goals.npz` stay frozen, and we write a better test-time planner.
The code to change is `GoalPlanningAgent` in `assignment/training/planning/agent.py` (and, if
needed, how `evaluate.py` builds the agent).

- Report (PDF) + code link due **2026-12-14**. Up to 2 days late at −10 points per day.
- A presentation comes earlier; work in progress and partial-scene numbers are fine there, as long
  as the number of scenes and seeds is stated.
- Source of the rules: the three Ed posts saved as PDFs in the user's Windows project folder
  (`C:\Users\liyifei\Documents\cis6280-project`), plus `assignment/planning/README.md`.

## Rules that must not be broken

- Do not change the frozen world model, policy or `goals.npz`. A planning team that does is graded
  on the Training scale (needs +1.0 instead of +0.3).
- Do not change scenes, seeds, horizon, target count or the metric in `evaluate.py`.
- Test-time shortcuts earn no performance points even if disclosed: a simulator inside the agent,
  reading simulator state, rebuilding the scene from the episode seed, hard-coding by scene.
- Report any privileged state, scripted controllers or extra data used.
- Open question for Ed before relying on it: whether a probe trained on world-model latents
  (extra trained module, frozen models untouched) still counts as Planning.

## Grading (100 points)

- Performance (20): `10 + 10 × (mean boxes − 1.41) / 0.3`, clipped to 0–20. Full marks at **1.71**.
  Mean boxes is `mean_max_placed` from `evaluate.py`.
- Compute limit: a config counts only if its mean `agent_s` per episode is at most **3×** the
  baseline planner's on the same GPU. Top three teams by mean boxes within the limit get
  +10/+6/+3, and must ship the JSON files `evaluate.py` wrote.
- Official results (10): all 300 validation scenes × sample seeds 0, 2, 3, shown next to both
  baselines (1.27 and 1.41), with our config and compute ratio.
- Experiment A (10): ablate each change to the planner.
- Experiment B (10): a score vs. compute curve.
- Problem and hypothesis (10), Method (20, precise enough to reimplement), Analysis (10, failure
  cases and what did not work), Writing (10: clear figures, code link, the command behind each
  number, and an AI-use statement).

## This machine

- vast.ai container, 4× RTX 5090, 128 cores. Repo: `/root/cis6280/cis6280-final-project`,
  cloned at `9540172` — the same commit the staff baselines were run at.
- Python env: `.venv` (Python 3.12, dependencies from `requirements-worldmodel-lock.txt`).
  Use `source .venv/bin/activate` and `export MUJOCO_GL=egl`.
- Rendering is native NVIDIA EGL and matches the staff's reference frames (no pixel differs by
  more than 2). Never install or upgrade the NVIDIA driver from apt here.
- `uv pip install -e .` needs `--no-build-isolation` on this box (isolated builds time out).
- **Nothing here is persistent.** The instance has no volume: recycle or destroy wipes the
  container. After each run copy the result JSONs off the box, and keep code in git.
- Git: `origin` is the course repo — never push there. The user still needs to create their own
  (private) GitHub repo and add it as a remote; the report needs a code link.
  `evaluate.py` records the commit (with `-dirty` if tracked files are modified) in every JSON, so
  commit before runs that will be reported.

## Running the benchmark

`/root/run_baselines.sh <scenes> "<seeds>" <workers>` runs both official baselines with the
unmodified evaluator. The official setting is:

```bash
python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
  --gpus 0,1,2,3 --workers 32 --out-dir runs/<name>
```

Each `--configs` entry is a JSON object of agent keyword arguments, so new planner options should
be constructor arguments. Use `nohup` or `tmux` for long runs.

## Measured so far

Staff reports are in `checkpoints/eval/planning-val300/` (per-episode results for both baselines,
seeds 0/2/3). Staff means over 300 scenes: no planning 1.213 / 1.28 / 1.31 (avg 1.27); baseline
planner 1.44 / 1.413 / 1.373 (avg 1.41).

On this machine, first 100 validation scenes, sample seed 0, 32 workers on 4 GPUs:

| Agent | Mean boxes | Staff, same scenes | Paired diff | `agent_s` / episode | Wall |
|---|---|---|---|---|---|
| no planning (`df`) | 1.14 | 1.23 | −0.09 ± 0.11 | 21.1 s | 135 s |
| baseline planner (`goal`, 16 candidates, τ 0.25) | 1.53 | 1.52 | +0.01 ± 0.12 | 71.8 s | 319 s |

- So this machine reproduces the staff numbers within noise.
- Compute budget at 32 workers: 3 × 71.8 ≈ **215 s** of `agent_s` per episode. `agent_s` depends
  heavily on GPU contention, so always compare against a baseline-planner run with the same
  worker count and GPU set.
- **Official baselines on this machine** (2026-11-30, 300 scenes × seeds 0/2/3, 32 workers, 4 GPUs,
  nothing else running, commit `9540172`). JSONs: `runs/baselines-official-w32/`, tracked copy in
  `results/baselines-official-w32/`.

  | Agent | seed 0 | seed 2 | seed 3 | mean | staff mean | `agent_s` / episode | wall |
  |---|---|---|---|---|---|---|---|
  | no planning | 1.197 | 1.327 | 1.280 | 1.268 | 1.268 | 21.0 s | 17 min |
  | baseline planner | 1.407 | 1.373 | 1.387 | 1.389 | 1.409 | **72.46 s** | 44 min |

  Compute limit for our configs: 3 × 72.46 = **217 s** mean `agent_s` per episode at 32 workers.
- Single-process component times on an idle 5090: encode 4 ms, `policy.sample` 33 ms for 1–64
  candidates (50 ms at 128; halves with `n_steps=5`), 16-step world-model rollout 39 ms for 1–256
  candidates. Batch size is nearly free up to 64; the cost is the number of sequential calls.
- Runs are almost deterministic here: 23 of 24 re-run episodes reproduced the official run exactly.
- Noise: per-episode standard deviation is about 0.93 box, and the same scene scores almost
  independently across sample seeds (correlation ≈ 0), so pairing on scenes barely reduces variance
  between different planners. Standard error of a difference: ≈ 0.13 on 100 scenes, ≈ 0.075 on 300,
  ≈ 0.044 on 900. Do not trust differences below ~0.25 from a 100-scene run.

## Why the baseline fails (analysis of 2026-11-30)

From the staff's 900 episodes, our own 900, subgoal latents and traces of 24 baseline episodes:

- Outcomes are sampling luck, not scene difficulty: best of three seeds per scene averages 2.18.
- 77% of unfinished episodes stall with the stack intact and more than 450 steps left (median
  ~1200 steps left after the last placement). 6% run out of time, 17% lose the stack.
- In a stall the hand is not frozen: it moves more than in productive phases (action energy 0.061
  vs 0.043) but touches a box 4% of the time (vs 53%). It hovers empty above the goal zone, after a
  placement or after a failed grasp, and never starts the next reach.
- The subgoal pointer ends at 6.3 of 18.9 on average and sticks at the placement subgoals
  (indices 2, 6–7, 11), where the gap, and so the τ threshold, is smallest. In stalls the latent
  stays ~4× the threshold away. The stale goal shows "hand at the stack", so the planner keeps
  picking candidates that hover there.
- The latent is dominated by hand pose: the nearest other subgoal is 4–5 steps away (same phase of
  the next pick-and-place cycle) 46% of the time, adjacent only 9%. One more stacked box changes
  the latent by 8–20 (squared L2), about the size of the τ tolerance (~10). The τ test cannot
  confirm that a box was placed, and nearest-subgoal localisation is ambiguous across cycles.
- On states from the scripted run the policy never idles and its 16 candidates are nearly
  identical; in stalls candidates are far more diverse (first-block std 0.35 vs 0.20).
- The world model's one-step error is small (0.4 vs 1.8–3.1 for "no change"), also in stalls.
- Scripted reference pace: boxes placed at steps ≈ 288 / 642 / 1027 / 1454, i.e. subgoal indices
  3 / 7 / 12 / 18. When the policy succeeds it keeps roughly this pace.

## Planner changes so far (2026-11-30)

`GoalPlanningAgent` has new constructor arguments, all off by default (defaults reproduce the
baseline: 30 of 32 episodes identical, the rest is run-to-run jitter):

- `dwell=D`: advance the subgoal index after D blocks without progress.
- `skip=J`: apply the arrival test to the next J subgoals too and jump past a hit.
- `score="path"`: reach-anytime score, min over the 16 predicted latents of the distance to the
  active subgoal (with `lookahead=L`, ordered visits to the next L subgoals, weighted by `discount`).
- `score="mean"`: mean distance over the predicted latents.

Screening, 100 scenes, 32 workers (JSONs in `results/screen1-n100`, `results/screen2-n100`):

| Config (rest as baseline) | Episodes | Mean boxes | Baseline, same episodes | Diff | Compute ratio |
|---|---|---|---|---|---|
| `score="path"` | 100 × seeds 0/2/3 | 1.693 | 1.417 | +0.277 ± 0.074 | 0.98 |
| `path`, `skip=2` | 100 × seed 0 | 2.01 | 1.52 | +0.49 ± 0.13 | 0.98 |
| `path`, `dwell=24`, `skip=2` | 100 × seed 0 | 1.98 | 1.52 | +0.46 ± 0.13 | 0.98 |
| `path`, `dwell=24` | 100 × seed 0 | 1.95 | 1.52 | +0.43 ± 0.13 | 0.97 |
| `dwell=24`, `skip=2` | 100 × seed 0 | 1.56 | 1.52 | +0.04 ± 0.08 | 1.00 |
| `dwell=24` | 100 × seed 0 | 1.55 | 1.52 | +0.03 ± 0.08 | 0.99 |
| `tau=0.5` | 100 × seed 0 | 1.42 | 1.52 | −0.10 ± 0.10 | 0.99 |
| `path`, `lookahead=1`, with `dwell` 16/24/32 + `skip=2` | 100 × seed 0 | 1.20–1.27 | 1.52 | −0.25 to −0.32 | 1.00 |
| `score="mean"`, `dwell=24`, `skip=2` | 100 × seed 0 | 1.25 | 1.52 | −0.27 ± 0.13 | 1.01 |
| `path`, `lookahead=1` | 100 × seed 0 | 1.11 | 1.52 | −0.41 ± 0.10 | 1.00 |

**Official runs** (300 scenes × seeds 0/2/3, 32 workers, commit `34e238f`, JSONs in
`results/official-path-w32`):

| Config | seed 0 | seed 2 | seed 3 | mean | baseline here | diff | compute ratio |
|---|---|---|---|---|---|---|---|
| `score="path"` | 1.723 | 1.727 | 1.740 | **1.730** | 1.389 | +0.341 ± 0.044 | 0.98 |
| `path`, `dwell=24`, `skip=2` | 1.853 | 1.823 | 1.913 | **1.863** | 1.389 | +0.474 ± 0.044 | 0.99 |

Remaining failures with `path` (900 episodes): 13.7% never place a box (first grasp fails, then
the hand hovers), 31% stop at one box with ~1490 steps left; best of 3 seeds per scene is 2.60.

Operational notes: run benchmarks from the frozen worktree `/root/cis6280/wt-run-<commit>` so code
edits do not leak into a running job, serialise GPU jobs with `flock /root/gpu.lock`, and launch
with `setsid nohup` (a session restart killed one run). Do not wait with `pgrep -f` on a string
that the waiting command line itself contains.

- `path` raises every stage transition (seed 0: 0.52→0.68, 0.28→0.47, 0.15→0.36) and shortens the
  second and third stages to the scripted pace.
- The dwell timeout alone moves the pointer to ~17 but does not reduce stalls: forcing the pointer
  forward does not make the hand start the next reach. It may add on top of `path` (not yet
  significant).
- `lookahead=1` and `score="mean"` hurt.
- Not yet tried: commitment (`execute` > 1, keep previous plan), more candidates / fewer
  `n_steps`, recovery after a failed grasp, CEM/MPPI.

## Sweeps of 2026-11-30 (300 scenes × seed 0, 32 workers; baseline on these episodes 1.407)

JSONs in `results/sweep-candidates-n300`, `results/sweep-execute-n300`, `results/screen-retry-n300`.
"P" = `score="path"`, "PDS" = P + `dwell=24` + `skip=2`.

| Config | Mean boxes | Compute ratio |
|---|---|---|
| P, candidates 4 / 16 / 32 / 64 / 128 | 1.39 / 1.72 / 1.87 / 2.05 / 2.16 | 0.56 / 0.98 / 1.15 / 1.70 / 2.33 |
| PDS, candidates 16 / 64 | 1.85 / 2.16 | 0.99 / 1.70 |
| PDS, execute 2 / 4 / 8 | 1.84 / 1.57 / 1.17 | 0.44 / 0.20 / 0.11 |
| PDS + stall retry (`stall=48`), `retry_exec` 8 / 16 / 8 with `retry="reach"` | 1.81 / 1.77 / 1.84 | 0.94 / 0.89 / 0.94 |

- More candidates help monotonically; this is the score-vs-compute curve.
- `execute=2` costs nothing in score and halves compute; longer open-loop execution hurts.
- Stall retry (open-loop commitment on a latent-only stall detector) does not help: negative result.
  The detector design and critique came from a subagent workflow; thresholds were tuned offline
  with privileged labels on 24 validation traces (disclose in the report).

## Final config and ablation (2026-11-30)

**Final config**: `{"candidates":256,"generate":16,"execute":2,"tau":0.25,"score":"path","dwell":24,"skip":2}`.
Official 300 × seeds 0/2/3 (commit `e7ac2c5`, JSONs in `results/official-final-c256-e2`):
2.347 / 2.200 / 2.297, mean **2.281** (+0.892 ± 0.049 vs. baseline here), `agent_s` 136.2 s = **1.88×**.
Reached ≥1..4 boxes: 0.933 / 0.746 / 0.428 / 0.174. Seed 0 was used for selection (disclosed in the report).

Budget screens, 300 × seed 0, PDS (`results/screen-budget*-n300`): execute 1: 128 cand 2.22 (2.35×),
128 `n_steps=5` 2.22 (1.34×), 256 `n_steps=5` 2.35 (2.22×). Execute 2: 256 `n_steps=5` 2.09, 512 `n_steps=5`
2.12, 512 / 1024 `n_steps=3` 1.91 / 1.96, 384 cand 2.29 (2.77×). Saturates at 256 with 10 diffusion steps.

Ablation of the final config, 300 × seed 0 (`results/ablation-final-n300`):

| Config (256 candidates, execute 2 unless noted) | Mean boxes | Compute ratio |
|---|---|---|
| full | 2.347 | 1.88 |
| no path score (final latent) | 1.497 | 1.94 |
| no dwell | 2.207 | 1.88 |
| no skip | 2.360 | 1.87 |
| path only | 2.167 | 1.88 |
| 128 / 64 candidates | 2.213 / 2.007 | 1.09 / 0.78 |

Path scoring is essential, candidates second, dwell ≈ +0.15, skip is neutral.

**Arrival threshold `tau=0.15`** (final config otherwise, 300 × seeds 0/2/3, commit `8dcbd01`, JSONs in
`results/tau015-official-4gpu`, which also holds a re-run of the baseline and of the final config):
2.387 / 2.300 / 2.390, mean **2.359**, compute ratio 1.86. Paired with the `tau=0.25` re-run (2.285):
+0.074 ± 0.044, under 2 standard errors (consistent in sign on all three seeds). Seeds 0 and 2 of this
run were started by someone else (not this session); seed 3 was added on 2026-12-01.

Presentation (2026-12-01): slide figures from `python report/make_slide_figures.py`, comparison video
from `report/render_video.py` + `report/make_video.py` (extra camera views only for display; the agent
still gets the 128-pixel frames).

The report is `report/REPORT.md` (figure from `python report/make_figures.py`). Code and results are
pushed to the user's private repo, remote `mine` (`git push mine planning`); never push to `origin`.

## New instance and Spencer's variants (2026-12-13)

- New instance, repo at `/workspace/cis6280/cis6280-final-project` (`/root/cis6280` → `/workspace/cis6280`),
  still not a persistent volume. A 32-scene smoke test reproduced the old numbers.
- Teammate Spencer's commit `5e63c79` adds `gamma` (discounted path cost), `adaptive_execute`,
  `optimizer="cem"|"mppi"` (2 extra world-model refinement rollouts), and the launcher
  `scripts/run_planner_experiments.py` with `experiments/planner_variants.json`. All options are off by
  default, and the defaults reproduce the old behaviour bit for bit. He also modified `evaluate.py`, but
  only for a filename hash for long names and per-episode `planning` logging; the metric is unchanged.
  Disclose this in the report.
- Full eval (300 × seeds 0/2/3, 32 workers, 4 GPUs, commit `5e63c79`; JSONs and log in
  `results/planner-5090-full-gamma098`). Base = final config with `tau=0.15`; diff is paired vs `fixed`:

  | Config | seed 0 / 2 / 3 | mean | diff vs fixed | `agent_s` | ratio (same-run baseline 74.9 s) |
  |---|---|---|---|---|---|
  | baseline planner | 1.400 / 1.377 / 1.390 | 1.389 | −0.978 | 74.9 | 1.00 |
  | fixed (γ=1, = τ0.15 final) | 2.400 / 2.310 / 2.390 | 2.367 | 0 | 139.6 | 1.86 |
  | discount γ=0.98 | 2.377 / 2.310 / 2.497 | 2.394 | +0.028 ± 0.044 | 139.4 | 1.86 |
  | cem16 | 2.557 / 2.423 / 2.447 | 2.476 | +0.109 ± 0.052 | 190.4 | 2.54 |
  | cem32 | 2.270 / 2.423 / 2.283 | 2.326 | −0.041 ± 0.053 | 190.6 | 2.54 |
  | **mppi** (T 1.0, noise 0.2) | 2.630 / 2.473 / 2.523 | **2.542** | +0.176 ± 0.050 | 191.9 | 2.56 (2.65 vs 72.46) |

  MPPI is ahead on all three seeds. mppi − cem16 is +0.067 ± 0.051, and cem16 − cem32 is +0.150 ± 0.052.
  MPPI raises the 1–3 box stages (reached ≥1..4: 0.963 / 0.846 / 0.537 / 0.197) but not the full
  4-box rate. The variants were compared on the official seeds themselves (selection; disclose).
  This run's `fixed` reproduces the old τ0.15 run (2.367 vs 2.359).
- Other teams' decks (2026-12-13; read by a subagent workflow from slides the user shared, not in the
  repo): among pure selection planners, our MPPI is the highest (Team 26: 2.29 at 2.22×, Team 32: 1.71,
  Team 14: 2.00 at 5.14×). Teams 16 (2.75) and 6 (2.70) add scripted controllers or trained readouts.
  Several teams independently found that path (min over trajectory) scoring is the key lever.
- Proposal-noise idea from Teams 26 and 20 (`noise_scale`, `noise_frac`, commit `b394711`; the agent-side
  sampler copy is bit-exact at scale 1). Tested on top of MPPI, 300 × seed 0 (`results/noise-screen-n300`),
  paired with MPPI's seed 0 (2.630). Both negative, so it was dropped and **MPPI stays the final config**:

  | Variant | mean | diff vs MPPI | reached ≥1..4 | ratio |
  |---|---|---|---|---|
  | `noise_scale` 0.5 on half the candidates | 2.313 | −0.317 ± 0.079 | 0.940 / 0.803 / 0.450 / 0.120 | 2.60 |
  | `noise_scale` 0.7 on all | 2.233 | −0.397 ± 0.077 | 0.933 / 0.747 / 0.413 / 0.140 | 2.59 |

  Lower initial noise makes the candidates near-duplicates (spread across 256 drops about 10× at
  s = 0.5). Path scoring and MPPI need that diversity. Not tested without MPPI.

## Original idea list

1. Score the whole predicted trajectory, or several upcoming subgoals, instead of the final latent.
2. Better subgoal switching: time prior (subgoals are 16 blocks apart), allow moving back after a
   fall.
3. Plan continuity: keep the remainder of the previously chosen chunk as a candidate.
4. Re-spend the compute budget: number of candidates vs. diffusion steps (`n_steps`) vs. blocks
   executed per replan (`execute`). This also produces the score-vs-compute curve.
5. CEM / MPPI refinement around the policy's samples.
6. Slip detection from latents (see the open Ed question above).

## Elsewhere

The user's Windows machine has a copy of this repo under WSL2. Its rendering goes through Mesa
D3D12 and scored low on the same check (1.03 vs. staff 1.23 on 100 scenes), so use it only for
debugging, never for reported numbers.

## Network quirk on this box (fixed 2026-11-30)

The path from here to `api.anthropic.com` only passes packets up to 1490 bytes and the ICMP
"fragmentation needed" reply is unreliable, so large API requests used to stall and end in
`API Error: Connection dropped (ECONNRESET)` in bursts. The container cannot change the MTU, so a
local CONNECT proxy caps the TCP segment size instead:

- `/root/claude-mss-proxy/proxy.py`, run by supervisor as `claude_mss_proxy`
  (`supervisorctl status claude_mss_proxy`), log in `/var/log/claude-mss-proxy.log`.
- `/root/.claude/settings.json` sets `HTTPS_PROXY=http://127.0.0.1:18080`, so Claude and the
  commands it runs (pip, hf, git over https) go through it. Only port 443 is allowed.
- If API errors come back: check the proxy is running, then `ip route get 160.79.104.10`.
- To remove: delete `/etc/supervisor/conf.d/claude_mss_proxy.conf`, run
  `supervisorctl reread && supervisorctl update`, and delete the `env` entry in settings.json.

## MPPI ablation and report update (2026-12-13)

Leave-one-out on the MPPI final config, 300 × seed 0, commit `b394711` (`results/ablation-mppi-n300`),
paired with MPPI seed 0 (2.630, 2.55× of the same-session baseline 74.9 s):

| Removed | mean | diff | ratio |
|---|---|---|---|
| path score | 1.457 | −1.173 ± 0.078 | 2.64 |
| MPPI (= `fixed` seed 0) | 2.400 | −0.230 ± 0.089 | 1.86 |
| 2nd round (`refine_iters` 1) | 2.543 | −0.087 ± 0.079 | 2.23 |
| 128 candidates | 2.333 | −0.297 ± 0.076 | 1.61 |
| dwell | 2.470 | −0.160 ± 0.045 | 2.54 |
| skip | 2.630 | +0.000 ± 0.009 | 2.55 |

- Skip is inert (8/300 episodes change; identical re-runs change 0.4–0.9%). Report says so.
- Refinement is not a substitute for candidates (128 + MPPI ≈ 256 without); on top of 256 it adds +0.23 ± 0.09.
- Re-run jitter on 900-episode re-runs is 0.4–0.9% of episodes, not the 1 in 25 from the old 24-episode check.
- `REPORT.md` was rewritten with MPPI as final and checked by a review workflow (numbers, method vs code,
  rubric). Analysis numbers are reproducible with `report/analysis/failure_classes.py` and
  `report/analysis/selection_adjust.py`. The ESS / jitter probe and the 24-trace failure analysis are
  marked as exploratory (no script in the repo).
- `make_figures.py`: the τ0.25 series now exclude τ0.15 / refinement / noise runs (they used to overwrite
  points by file order); the purple series is the τ0.15 family with 0/1/2 MPPI rounds.
- Open item for the user: the repo `LiYifei1218/cis6280-project` is private; graders need access.
