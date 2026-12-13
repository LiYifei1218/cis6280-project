#!/usr/bin/env bash
# Full evaluation of Spencer's planner variants, one config at a time, from a frozen worktree.
W=/workspace/cis6280/wt-run-5e63c79
OUT=/workspace/cis6280/cis6280-final-project/runs/planner-5090-full-gamma098
cd $W && source .venv/bin/activate && export MUJOCO_GL=egl
mkdir -p $OUT
for name in cem16 mppi discount cem32 baseline fixed; do
  echo "### start $name $(date +%T)"
  python -u scripts/run_planner_experiments.py --names $name --scenes 300 --sample-seeds 0 2 3 \
    --gpus 0,1,2,3 --workers 32 --out-dir $OUT
  echo "### end $name exit $? $(date +%T)"
done
echo "### done full eval $(date +%T)"
