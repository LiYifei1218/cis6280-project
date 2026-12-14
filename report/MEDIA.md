# Figures and videos

Everything here is generated from files in this repository. The extra camera views in the videos are
for display only: the agent itself receives the 128-pixel frames, exactly as in `evaluate.py`.

## Data figures (`report/figures/`)

Drawn from the `evaluate.py` JSONs in `results/` (no GPU):

```bash
python report/make_outcome_figures.py    # 01-11
python report/make_ablation_figures.py   # 20-29
python report/make_figures.py            # report/fig_compute.png (the report's figure)
```

| File | Shows |
|---|---|
| `01_official_results.png` | per-seed and mean boxes, four agents, staff baselines, compute ratios |
| `02_stage_reach_rates.png` | % of episodes reaching ≥1 / ≥2 / ≥3 / 4 boxes |
| `03_outcome_classes.png` | how episodes end: success / stall / stack lost / out of time |
| `04_max_boxes_distribution.png` | distribution of the peak number of boxes |
| `05_placement_time_cdf.png` | when each box gets placed, against the scripted pace |
| `06_episode_timelines.png` | 60 random episodes, baseline vs. final, placement by placement |
| `07_per_scene_scatter.png` | per-scene score, baseline vs. final |
| `08_sampling_luck.png` | spread across sample seeds, worst / mean / best of three |
| `09_subgoal_pointer.png` | where the subgoal pointer ends |
| `10_compute_per_episode.png` | `agent_s` per episode and the 3× limit |
| `11_stack_lost.png` | how often a stack is lost, by peak count; ground falls |
| `20_buildup_waterfall.png` | adding the changes one at a time |
| `21_leave_one_out_diff.png`, `22_leave_one_out_stages.png` | leave-one-out ablation of the final config |
| `23_refinement_variants.png` | none / γ / CEM-16 / CEM-32 / MPPI |
| `24_score_vs_compute_slide.png` | score vs. compute (slide version) |
| `25_diffusion_steps_vs_candidates.png`, `26_execute_length.png` | compute trade-offs |
| `27_what_did_not_work.png` | every negative result against its own reference |
| `28_mppi_vs_none_by_stage.png` | what MPPI changes, stage by stage |
| `29_noise_scale_stages.png` | the proposal-noise screen |

## Episode recordings (`report/cases/`)

Each episode was re-run with `report/render_cases.py`, launched by `scripts/media/run_cases.sh` and
`scripts/media/run_cases2.sh` (about two minutes on 4 GPUs). Every re-run reproduced its official
evaluation episode exactly (same peak, final count and length). Then:

```bash
python report/make_case_media.py
```

| File | Shows |
|---|---|
| `case-success-*.mp4/.png` | six successful episodes of the final planner |
| `case-fail-stall*.mp4/.png` | stalls: the stack is intact, the hand hovers and never starts the next reach |
| `case-fail-no-grasp*.mp4/.png` | the first pick-and-place never completes |
| `case-fail-stack-lost*.mp4/.png` | the stack is knocked over |
| `case-fail-ground.mp4/.png` | boxes fall to the ground |
| `case-fail-out-of-time.mp4/.png` | three boxes, too slow for the fourth |
| `case-mppi-costs-stack.mp4/.png` | MPPI loses a stack that the planner without MPPI completes |
| `case-fixed-stall.mp4/.png` | the planner without MPPI stalls where MPPI succeeds |
| `case-baseline-*.mp4/.png` | typical baseline failures |
| `compare-*.mp4` | the same episode under 2–3 agents, side by side |
| `grid-successes.mp4`, `grid-failures.mp4` | several episodes at once |
| `trace-*.png` | planner internals over time: subgoal pointer, arrival ratio vs. τ, boxes |
| `subgoals-scene102189.png` | the goal images for one scene |

Each case video shows both cameras, what the agent sees, its current subgoal, and a live timeline.
Each `.png` is a filmstrip of key moments with the same timeline.
File names give the scene and sample seed (e.g. `s100072-sample0`).

Older presentation media (December 1, τ = 0.25 config, before MPPI): `fig_slide_*.png`,
`demo_baseline_vs_ours.mp4`.
