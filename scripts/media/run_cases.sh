#!/usr/bin/env bash
# Render success / failure case episodes for report/make_case_media.py
cd "$(dirname "$0")/../.." && source .venv/bin/activate && export MUJOCO_GL=egl
FINAL='{"candidates":256,"generate":16,"execute":2,"n_steps":10,"tau":0.15,"score":"path","dwell":24,"skip":2,"optimizer":"mppi","refine_iters":2,"mppi_temperature":1.0,"mppi_noise":0.2}'
BASE='{"candidates":16,"generate":16,"execute":1,"tau":0.25}'
NOPL='{"generate":16,"execute":1}'
JOBS=(
 "final goal 102189 2 $FINAL" "base goal 102189 2 $BASE" "nopl df 102189 2 $NOPL"
 "final goal 101064 3 $FINAL" "base goal 101064 3 $BASE"
 "final goal 100795 0 $FINAL" "base goal 100795 0 $BASE"
 "final goal 100072 0 $FINAL" "base goal 100072 0 $BASE"
 "final goal 101260 2 $FINAL" "final goal 102601 3 $FINAL"
 "final goal 102725 0 $FINAL" "final goal 101299 0 $FINAL" "final goal 100035 0 $FINAL"
 "final goal 100236 0 $FINAL" "final goal 100057 0 $FINAL"
)
i=0
for j in "${JOBS[@]}"; do
  read -r name kind scene sample cfg <<< "$j"
  out=runs/cases/$name-s$scene-sample$sample
  python report/render_cases.py $((i%4)) $out.npz $kind $scene $sample "$cfg" > $out.log 2>&1 &
  i=$((i+1))
done
wait
echo "### done cases $(date +%T)"
