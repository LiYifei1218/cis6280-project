# Planner settings and new experiments

Repository inspection and implementation: 2026-12-10. Starting commit: `3df95b7`.
The implementation is in [agent.py](../assignment/training/planning/agent.py), the editable
experiment definitions are in [planner_variants.json](../experiments/planner_variants.json),
and the launcher is [run_planner_experiments.py](../scripts/run_planner_experiments.py).

## Handoff: full evaluation to run next

**For the colleague running the server evaluation:** rerun **CEM16, CEM32, and MPPI** on
the full benchmark, and **keep the discount experiment with gamma changed from 0.95 to
0.98**. Include `fixed` as our previous-method reference and `baseline` for compute
calibration. The manifest's new **`full_eval` suite** selects exactly these six configs:

| Config | Purpose for the next full run | Gamma | Execution |
|---|---|---:|---|
| `baseline` | Original course planner; measure compute budget on this server | 1.0 | Fixed 1 block |
| `fixed` | Our previous approach; performance reference | 1.0 | Fixed 2 blocks |
| `discount` | Retain discount, using the **new gamma 0.98** | **0.98** | Fixed 2 blocks |
| `cem16` | Rerun CEM with 16 elites, 2 refinement rounds | 1.0 | Fixed 2 blocks |
| `cem32` | Rerun CEM with 32 elites, 2 refinement rounds | 1.0 | Fixed 2 blocks |
| `mppi` | Rerun MPPI, 2 refinement rounds | 1.0 | Fixed 2 blocks |

- [ ] Run a short server check with `--suite full_eval`.
- [ ] Run 300 validation scenes × sample seeds `0 2 3` on all four RTX 5090s, with 32 workers.
- [ ] Compare peak-box scores to `fixed` and mean `agent_s` to the same-run `baseline`.
- [ ] Save all 18 evaluator JSON reports, the launcher log, and the summary off the server.

This is **5,400 episodes total**. The ready-to-run server commands are in
[Four RTX 5090s: screening and full evaluation](#four-rtx-5090s-screening-and-full-evaluation).
The full evaluation and gamma-0.98 results are **pending**; do not relabel the gamma-0.95
results below as gamma 0.98. CEM and MPPI remain undiscounted.

`adaptive` and `discount_adaptive` remain available in the optional `all`/`temporal`
suites, but are not part of the requested six-config handoff. The manifest also updates
`discount_adaptive` to gamma 0.98 so any future temporal factorial uses one discount value.
Use fresh output directories ending in `gamma098` to avoid mixing previous and new runs.

## Completed single-5080 smoke results (gamma 0.95)

**Measured setup:** one RTX 5080, one worker, five validation scenes, sample seed 0,
episode horizon 1795, target count 4. Scene seeds:
`100035, 100038, 100057, 100060, 100069`. Each configuration ran five episodes, 40 total.
Only `discount` and `discount_adaptive` used gamma **0.95**; all others used gamma 1.

The original evaluator reports are preserved unchanged under
[results/planner-5080-smoke-gamma095](../results/planner-5080-smoke-gamma095).
Their recorded code version is `3df95b791f9cdc0bb4aa58e8280b23967362e89a-dirty`.

| Experiment | Mean peak boxes ↑ | Successes / 5 | Mean planner seconds / episode ↓ | Compute / baseline | Mean selected window (blocks) |
|---|---:|---:|---:|---:|---:|
| `baseline` | 1.4 | 0 | 15.82 | 1.00× | 1.00 |
| `fixed` | 2.6 | 1 | 30.82 | 1.95× | 2.00 |
| `discount` (gamma 0.95) | 2.4 | 1 | 31.26 | 1.98× | 2.00 |
| `adaptive` | 2.4 | 0 | 12.52 | 0.79× | 6.00 |
| `discount_adaptive` (gamma 0.95) | 1.6 | 0 | 30.60 | 1.93× | 2.13 |
| **`cem16`** | **3.2** | 1 | 41.68 | 2.63× | 2.00 |
| `cem32` | 2.0 | 0 | 43.20 | 2.73× | 2.00 |
| `mppi` | 2.8 | 0 | 43.20 | 2.73× | 2.00 |

Mean peak boxes is `mean_max_placed`, the average maximum stack size reached during an
episode. Success is stricter: the target stack must be reached with the hand released
for 10 consecutive control steps. CEM16 reached four boxes in two episodes, but only one
satisfied that success condition. Timings above use the JSON's per-episode `agent_s`, not
`wall_s` (which also includes simulation and other overhead). Selected execution windows
are averaged over replans and can be cut short by episode termination.

**Interpretation:** CEM16 scored highest in this small test, improving over `fixed` by
0.6 boxes with about 35% more planner compute. MPPI improved by 0.2 boxes; CEM32 was lower
by 0.6. Adaptive execution reduced planner compute by about 59% with a 0.2-box decrease.
Discount at gamma 0.95 did not help here: 2.4 vs. 2.6 for fixed execution, and 1.6 vs. 2.4
for adaptive execution. **Five scenes with one seed are insufficient to establish a
winner**, so rerun both CEM elite sizes and MPPI and test the weaker discount, gamma 0.98.
The smoke compute ratios do not establish the compute ratios on four 5090s/32 workers.

The original final-summary error was caused by an older two-scene baseline JSON sharing
the output directory with the five-scene baseline. All eight five-scene runs completed.
The preserved results above exclude that older report and can be summarized directly:

```bash
python scripts/summarize_planner_experiments.py results/planner-5080-smoke-gamma095
```

## What we were using

There are two different meanings of “current settings”: constructor defaults still reproduce
the original course planner; our latest recorded experiment uses explicit overrides.

| Setting | Original planner defaults | Latest recorded configuration / new experiment reference |
|---|---|---|
| Policy | `checkpoints/policy/df-smwm-c1-sigma04/policy.pt` | Same, frozen |
| World model | `checkpoints/jepa/smwm-c3/model.pt` | Same, frozen |
| Goals | `dataset/goals/scripted-val300-every80/goals.npz` | Same, frozen |
| Candidates per batch | 16 | 256 |
| Prediction horizon, `generate` | 16 blocks | 16 blocks |
| Execution per replan, `execute` | 1 block | 2 blocks |
| Diffusion sampling steps, `n_steps` | 10 | 10 |
| Diffusion lag, `lag` | 0 | 0 |
| Objective, `score` | Squared distance at the final predicted latent | `path`: minimum squared distance anywhere in the predicted trajectory |
| Arrival threshold, `tau` | 0.25 | 0.15 (earlier report used 0.25) |
| Subgoal timeout, `dwell` | Disabled, 0 | Advance after 24 consecutive blocks without a pointer advance |
| Skip-ahead, `skip` | Disabled, 0 | Also test the next 2 subgoals for arrival |
| Future subgoal lookahead | 0 | 0 |
| Temporal discount | None | Previously none; new default `gamma=1` |
| Stall retry | Disabled, `stall=0` | Disabled |
| Candidate optimizer | Policy sampling + best candidate | Previously the same; new default `optimizer="none"` |

The selected configuration before these experiments is:

```json
{"candidates":256,"generate":16,"execute":2,"n_steps":10,"tau":0.15,"score":"path","dwell":24,"skip":2}
```

**Time units:** one control step is 0.1 simulated seconds. One policy/world-model block is
`STRIDE=5` control steps, or **0.5 seconds**. Thus we predict **16 blocks = 80 control steps =
8 seconds**, and usually execute **2 blocks = 10 control steps = 1 second**. “Frame 9” in
the new objective means the predicted observation after block 9, or 4.5 seconds ahead.
The 24-block dwell timeout corresponds to 12 simulated seconds. The evaluator calls the
agent at every block boundary, including while a queued plan is being executed.

The earlier changes you remembered were the reach-anytime objective, dwell timeout and
skip-ahead, followed by more candidates, execution of two blocks, and the smaller arrival
threshold. Arrival means `||z - goal[m]||² < tau * ||goal[m] - goal[m-1]||²` (the initial
frame supplies the predecessor for the first goal). The pointer only moves forward.

Historical results in [CLAUDE.md](../CLAUDE.md) and [REPORT.md](../report/REPORT.md): the
256-candidate configuration with `tau=0.25` averaged 2.281 peak boxes; the later `tau=0.15`
run averaged 2.359 over 300 scenes × seeds 0/2/3. These are existing results, **not results
of the new experiments**. The constructor's existing `discount=0.5` weights additional
subgoals when `lookahead>0`; it was inactive in our chosen configuration and is unrelated
to the new temporal `gamma`.

## Discount × execution: four experiments

For candidate `n` and predicted block `t`, define:

```text
t = 1, ..., 16                         # first future observation is t=1
d[n,t] = ||predicted_latent[n,t] - active_goal||²
s[n,t] = 1 / (1 + d[n,t])              # positive closeness, larger is better
discounted_score[n,t] = gamma**t * s[n,t]
(n*, t*) = argmax over candidates and timesteps of discounted_score
```

This implements multiplicative temporal discount on a positive score. For example, a
positive score of 7 at block 5 would become `7 * 0.98**5`; our actual closeness scores lie
in `(0, 1]`. Simply multiplying the existing *distance cost* by `gamma**t` would instead
reward late frames because the planner minimizes that cost.

The code minimizes the equivalent reciprocal cost:

```text
C[n] = min_t ((1 + d[n,t]) / gamma**t - 1)
```

At `gamma=1`, this is exactly the existing minimum squared distance, so disabling discount
preserves both the objective values and candidate ranking. The implementation takes that
original distance directly when gamma is 1. At the new `gamma=0.98`, block 5 gets a score
multiplier of about 0.904, block 9 about 0.834, and block 16 about 0.724. (The completed
gamma-0.95 smoke run used approximately 0.774, 0.630, and 0.440.) This is a **maximum over
discounted frame scores**, not a discounted sum of trajectory rewards. This explicit choice
of positive score matters: other distance-to-reward transformations define other experiments.

| Name | `gamma` | `adaptive_execute` | Execution window |
|---|---:|---|---|
| `fixed` | 1.0 | false | First 2 blocks |
| `discount` | 0.98 | false | First 2 blocks |
| `adaptive` | 1.0 | true | Blocks 1 through `t*`, inclusive |
| `discount_adaptive` | 0.98 | true | Blocks 1 through the **discounted** winning `t*`, inclusive |

Ties between timesteps select the earliest timestep. Ties between candidates select the
first candidate. Adaptive execution can use 1–16 blocks; it overrides `execute=2` and can
therefore be shorter or longer than the fixed window. A target at block 9 executes exactly
9 blocks before replanning. The evaluator still observes frames and updates latent/action
history and the subgoal pointer every block; it does not cancel the queued prefix when the
pointer changes. Episode success or termination can stop execution before the queue empties.

Temporal discount and adaptive execution currently require `score="path"`, `lookahead=0`,
and `stall=0`. This makes the objective-selected frame unambiguous. Unsupported combinations
raise an error. Gamma must be in `(0,1]`; extremely small values that overflow the reciprocal
cost are rejected during scoring.

## CEM and MPPI refinement

These configurations use the same undiscounted path objective, subgoal logic, 16-block
horizon, 256-candidate population, and **fixed 2-block / 1-second execution** as `fixed`.
They do not enable either temporal experiment.

| Name | Optimizer | Extra refinement rounds | Other settings |
|---|---|---:|---|
| `cem16` | Cross-entropy method (CEM) | 2 | 16 elites, minimum normalized std 0.05 |
| `cem32` | CEM | 2 | 32 elites, minimum normalized std 0.05 |
| `mppi` | MPPI-style weighted sampling | 2 | Temperature 1.0, normalized noise std 0.2 |

Each replan starts with one diffusion-policy call generating 256 plans. Refinement works
in the policy's normalized action coordinates: each plan has 16 blocks × 125 values
(5 raw control steps × 25 action dimensions per block). The world model scores that
population, then two additional populations:

1. **CEM:** choose the lowest-cost 16 or 32 plans. Fit their elementwise mean and population
   standard deviation (`unbiased=False`); floor the std at `cem_min_std=0.05`. No covariance
   coupling or smoothing is used. Draw new plans from this diagonal Gaussian.
2. **MPPI-style:** use `w[n] = softmax(-(C[n] - min(C)) / mppi_temperature)` and update the
   nominal sequence to `sum_n w[n] * plan[n]`. Draw Gaussian perturbations around it with
   fixed std `mppi_noise=0.2`. Temperature is in squared-distance cost units for these
   undiscounted experiments. This is the practical Boltzmann-weighted sampling variant;
   it has no dynamics-derived importance correction or extra control-effort penalty.
3. In either method, each new population contains the previous best plan, the new mean
   plan, and 254 random samples. **Evaluate all of them** before choosing. An average of
   good grasping plans can be a bad plan; the mean is never executed without evaluation.
   Retaining the incumbent prevents losing the best predicted plan between rounds.
4. Select the lowest-cost evaluated plan from the last population and execute its first
   two blocks. Resample from the policy at the next replan; no cross-replan warm start is used.

For refinement, initial policy proposals and newly generated proposals are mapped into
raw actions, clipped to `[-1,1]`, then normalized again **before prediction**, so the
optimizer evaluates executable actions. The retained incumbent is copied unchanged.
The historical `optimizer="none"` behavior is preserved, including clipping only at execution.
Thus refinement also changes prediction-time handling of any out-of-range policy proposals.
All refinement randomness uses the existing per-episode seeded generator.

Two refinement rounds mean **3 × 256 = 768 candidate trajectories evaluated per replan**,
versus 256 for `fixed`, but still only one diffusion-policy call. This is not necessarily
3× episode compute, and these settings are not yet established to meet the course compute
budget. Measure `agent_s` against the original planner on the same GPUs, worker count,
scenes and seeds. Try `refine_iters=1` if needed; the new parameters are initial experiment
choices, not tuned recommendations.

## Environment and assets

Run commands from the repository root. Use your existing working CUDA Python environment
if available. For a fresh environment, the repository's setup script installs its pinned
dependencies and hand assets:

```bash
bash scripts/setup.sh
source .venv/bin/activate
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
nvidia-smi
python -c 'import torch, mujoco; print(torch.__version__, mujoco.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

The setup helper uses Python 3.12 by default; select an installed interpreter with
`PYTHON_BIN=python3.12 bash scripts/setup.sh`. On the previously configured server, reuse
its `.venv`. If its editable install needs the previously recorded workaround, use
`python -m pip install -e . --no-build-isolation --no-deps` after dependencies are installed.
Use a CUDA-enabled PyTorch build that works on the installed GPU, as verified above.

If these files are missing, download only the frozen evaluation assets:

```bash
hf download YongYong/cis6280-stack-world-models-v2 \
  policy/df-smwm-c1-sigma04/policy.pt jepa/smwm-c3/model.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset \
  --include 'goals/scripted-val300-every80/*' --local-dir dataset
```

No training data or retraining is needed. The launcher keeps target count 4, episode
horizon 1795, resolution 128, validation split, and scene selection from seed 100000.
It invokes the existing evaluator and preserves its peak-box metric. Every config/sample
seed writes the evaluator's JSON into its own named experiment directory.

## Single RTX 5080: small checks

To run the entire small suite with one command, use the Bash wrapper:

```bash
bash scripts/run_planner_5080_smoke.sh
```

It runs all eight configurations on GPU 0 with five scenes, seed 0, and one worker,
then writes `launcher.log` and `summary.tsv` alongside the reports in
`runs/planner-5080-smoke-gamma098`. It uses `.venv/bin/python` if available, otherwise the active
`python`. Override the interpreter with `PYTHON_BIN` and the output directory with
`OUT_DIR`. Relative output paths are resolved from the repository root. For example:

```bash
bash scripts/run_planner_5080_smoke.sh --dry-run
PYTHON_BIN=python OUT_DIR=runs/planner-5080-smoke-gamma098-2 bash scripts/run_planner_5080_smoke.sh
```

First run the CPU unit tests and inspect the generated commands:

```bash
python -m unittest discover -s tests -p 'test_planner_experiments.py' -v
python -m unittest discover -s tests -p 'test_assignment.py' -v
python scripts/run_planner_experiments.py \
  --suite all --scenes 5 --sample-seeds 0 --gpus 0 --workers 1 \
  --out-dir runs/planner-5080-smoke-gamma098 --dry-run
```

Run all variants on five validation scenes and one policy seed, one process at a time:

```bash
python scripts/run_planner_experiments.py \
  --suite all --scenes 5 --sample-seeds 0 --gpus 0 --workers 1 \
  --out-dir runs/planner-5080-smoke-gamma098
python scripts/summarize_planner_experiments.py runs/planner-5080-smoke-gamma098
```

This is 40 full-length evaluation episodes total: 5 scenes × 8 configurations (the seven
new comparison entries plus the original course planner for timing calibration). It keeps
256 candidates and both CEM elite sizes intact. Reducing episode count instead of the
candidate population preserves the methods being tested. These runs validate behavior;
five scenes cannot establish a performance improvement.

For an even smaller targeted check, run just the combined temporal option and MPPI, one
scene each, with a video per configuration:

```bash
python scripts/run_planner_experiments.py \
  --names discount_adaptive mppi --scenes 1 --sample-seeds 0 \
  --gpus 0 --workers 1 --videos 1 --out-dir runs/planner-5080-targeted-gamma098
```

The evaluator assigns physical GPU IDs to workers. Start without an inherited
`CUDA_VISIBLE_DEVICES` restriction, and select devices with `--gpus`. Use native NVIDIA EGL
for numbers compared with server runs. The repository's historical notes recorded a
rendering discrepancy on a separate WSL/Mesa setup, so results from that setup were only
used for debugging.

## Four RTX 5090s: screening and full evaluation

Run configurations sequentially, sharing all four GPUs across their episode workers.
This keeps GPU contention comparable between configurations. The previous server used
32 workers (8 per GPU); check a small run before starting the requested `full_eval` suite:

```bash
python scripts/run_planner_experiments.py \
  --suite full_eval --scenes 32 --sample-seeds 0 --gpus 0,1,2,3 --workers 32 \
  --out-dir runs/planner-5090-screen-gamma098
python scripts/summarize_planner_experiments.py runs/planner-5090-screen-gamma098
```

For the requested full evaluation, 300 validation scenes × seeds 0/2/3 × 6 configurations
(`baseline`, `fixed`, `discount` at gamma 0.98, `cem16`, `cem32`, `mppi`):

```bash
mkdir -p runs/planner-5090-full-gamma098
nohup python -u scripts/run_planner_experiments.py \
  --suite full_eval --scenes 300 --sample-seeds 0 2 3 --gpus 0,1,2,3 --workers 32 \
  --out-dir runs/planner-5090-full-gamma098 \
  > runs/planner-5090-full-gamma098/launcher.log 2>&1 &
tail -f runs/planner-5090-full-gamma098/launcher.log
```

The requested suite is 5,400 episodes and produces 18 evaluator reports. The optional
`--suite all` also runs both adaptive variants (7,200 episodes, 24 reports); use a separate
output directory if running that broader suite. Run in a stable checkout
and record/commit the experiment code and manifest before collecting reportable results;
the evaluator stores the Git revision and a tracked-dirty marker. The `runs/` directory is
ignored by Git, so copy results off an ephemeral server explicitly. If memory requires
fewer workers, rerun the calibration baseline with that same worker count. Do not reuse
the historical 5090 timing ratio for a new hardware/concurrency setup.

To run just one family, select `--suite temporal` (four configs) or `--suite refinement`
(fixed reference, CEM16, CEM32, MPPI). To include timing calibration for a selected subset,
use explicit names, for example:

```bash
python scripts/run_planner_experiments.py \
  --names baseline fixed cem16 cem32 mppi --scenes 300 --sample-seeds 0 2 3 \
  --gpus 0,1,2,3 --workers 32 --out-dir runs/planner-5090-refinement
```

The launcher stops if an evaluator fails. Completed JSON files remain. It does not
automatically resume or skip completed reports; use `--names` and `--sample-seeds` to
select remaining work. An identical rerun overwrites its existing report. Use a fresh
output directory for each different screen, hardware setup, or modified configuration.

## Reading results and adding experiments

```bash
python scripts/summarize_planner_experiments.py runs/planner-5090-full-gamma098 \
  | tee runs/planner-5090-full-gamma098/summary.tsv
```

The summary pools episodes across sample seeds and prints mean peak boxes, mean `agent_s`
per episode, compute relative to `baseline`, and mean selected execution window. It only
prints a compute ratio when the baseline has exactly the same scene/sample-seed pairs.
It rejects duplicated episodes or mixed configurations/tasks inside an experiment folder.
Hardware and worker-count matching remain your responsibility.

Additional per-episode `planning` fields in the evaluator JSON:

- `replans`: number of newly selected plans.
- `rollout_batches`: number of world-model rollout calls (normally 1 per replan for
  temporal variants, 3 for the supplied refinement variants).
- `execution_window_hist`: histogram of **selected** commitment lengths in blocks.
  The final selected window can be cut short by episode termination. The summarized
  mean window is weighted by replans, not by episodes or actual executed control steps.

The evaluator shortens filenames exceeding 220 bytes with a deterministic hash so long
optimizer configs also work with filesystem filename limits. The full config is always
stored in JSON. Existing short filenames are unchanged.

To try additional gamma values, optimizer settings, or the older `tau=0.25`, copy the
manifest and add named overrides under `experiments`. Each override merges with `base`:

```bash
cp experiments/planner_variants.json experiments/my_planner_variants.json
# Edit my_planner_variants.json, for example add under "experiments":
# "discount_099": {"gamma": 0.99, "adaptive_execute": false}
# "cem16_once": {"optimizer": "cem", "elite_size": 16, "refine_iters": 1}
# "fixed_tau025": {"tau": 0.25}
python scripts/run_planner_experiments.py \
  --manifest experiments/my_planner_variants.json --names discount_099 cem16_once fixed_tau025 \
  --scenes 2 --sample-seeds 0 --gpus 0 --workers 1 --out-dir runs/planner-custom-smoke
```

You can also call the evaluator directly, with no launcher:

```bash
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 2 --target-count 4 --horizon 1795 --sample-seeds 0 \
  --gpus 0 --workers 1 --out-dir runs/direct-discount-adaptive-gamma098 \
  --configs '{"candidates":256,"generate":16,"execute":2,"tau":0.15,"score":"path","dwell":24,"skip":2,"gamma":0.98,"adaptive_execute":true}'
```

For fair temporal comparisons, keep every field except `gamma` and `adaptive_execute`
identical. For optimizer comparisons, use `fixed` as the performance reference and
`baseline` as the course compute reference. If combining refinement with discount later,
remember that `gamma<1` changes the scale of the costs used by MPPI weights, so its
temperature may need a separate sweep.

## Validation scope

The new CPU tests cover discount direction and indexing, legacy objectives, inclusive
adaptive execution, single-candidate adaptive planning, fixed windows, history pairing,
reset behavior, CEM/MPPI means, incumbent retention, bounds, reproducibility, configuration
validation, and long report filenames. The existing assignment tests also pass.

A CPU inference smoke check also loaded the real policy/world-model checkpoints and the
first validation scene's goal images for all eight configurations, using 32 candidates,
16 predicted blocks and 10 diffusion steps. All returned finite `(5,25)` action blocks
within bounds. The refinement variants each performed three rollout batches; the other
variants performed one. This was one planning call per configuration, not a closed-loop
simulator evaluation or a throughput benchmark.

The user subsequently completed the single-5080 five-scene GPU runs reported above at
gamma 0.95. Full server evaluation and the new gamma-0.98 evaluations are pending. Use
the smoke commands above before launching the server benchmark. Do not interpret unit-test
success or the small smoke sample as evidence of a general performance improvement or
compliance with the compute budget on a different hardware/concurrency setup.
