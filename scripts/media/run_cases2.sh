#!/usr/bin/env bash
# Second batch of case renders: 3-way comparisons with the no-refinement planner, more failure examples
cd "$(dirname "$0")/../.." && source .venv/bin/activate && export MUJOCO_GL=egl
FINAL='{"candidates":256,"generate":16,"execute":2,"n_steps":10,"tau":0.15,"score":"path","dwell":24,"skip":2,"optimizer":"mppi","refine_iters":2,"mppi_temperature":1.0,"mppi_noise":0.2}'
FIXED='{"adaptive_execute":false,"candidates":256,"dwell":24,"execute":2,"gamma":1.0,"generate":16,"n_steps":10,"score":"path","skip":2,"tau":0.15}'
BASE='{"candidates":16,"generate":16,"execute":1,"tau":0.25}'
JOBS=(
 "fixed goal 100795 0 $FIXED" "fixed goal 100306 0 $FIXED" "base goal 100306 0 $BASE" "final goal 100306 0 $FINAL"
 "fixed goal 100449 0 $FIXED" "base goal 100449 0 $BASE" "final goal 100449 0 $FINAL"
 "final goal 100183 0 $FINAL" "final goal 100169 0 $FINAL" "final goal 100463 2 $FINAL"
)
i=0
for j in "${JOBS[@]}"; do
  read -r name kind scene sample cfg <<< "$j"
  out=runs/cases/$name-s$scene-sample$sample
  python report/render_cases.py $((i%4)) $out.npz $kind $scene $sample "$cfg" > $out.log 2>&1 &
  i=$((i+1))
done
wait
echo "### done cases2 $(date +%T)"
