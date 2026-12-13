#!/usr/bin/env bash
W=/workspace/cis6280/wt-run-b394711
OUT=/workspace/cis6280/cis6280-final-project/runs/ablation-mppi-n300
cd $W && source .venv/bin/activate && export MUJOCO_GL=egl
mkdir -p $OUT
for cfg in \
 '{"candidates": 256, "generate": 16, "execute": 2, "n_steps": 10, "tau": 0.15, "score": "final", "dwell": 24, "skip": 2, "optimizer": "mppi", "refine_iters": 2, "mppi_temperature": 1.0, "mppi_noise": 0.2}' \
 '{"candidates": 256, "generate": 16, "execute": 2, "n_steps": 10, "tau": 0.15, "score": "path", "dwell": 0, "skip": 2, "optimizer": "mppi", "refine_iters": 2, "mppi_temperature": 1.0, "mppi_noise": 0.2}' \
 '{"candidates": 256, "generate": 16, "execute": 2, "n_steps": 10, "tau": 0.15, "score": "path", "dwell": 24, "skip": 0, "optimizer": "mppi", "refine_iters": 2, "mppi_temperature": 1.0, "mppi_noise": 0.2}' \
 '{"candidates": 128, "generate": 16, "execute": 2, "n_steps": 10, "tau": 0.15, "score": "path", "dwell": 24, "skip": 2, "optimizer": "mppi", "refine_iters": 2, "mppi_temperature": 1.0, "mppi_noise": 0.2}' \
 '{"candidates": 256, "generate": 16, "execute": 2, "n_steps": 10, "tau": 0.15, "score": "path", "dwell": 24, "skip": 2, "optimizer": "mppi", "refine_iters": 1, "mppi_temperature": 1.0, "mppi_noise": 0.2}' ; do
  echo "### start $cfg $(date +%T)"
  python -u -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
    --world-model checkpoints/jepa/smwm-c3/model.pt \
    --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
    --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 \
    --configs "$cfg" --gpus 0,1,2,3 --workers 32 --out-dir $OUT
  echo "### end exit $? $(date +%T)"
done
echo "### done mppi ablation $(date +%T)"
