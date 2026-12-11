#!/usr/bin/env bash
# All eight configurations, five scenes each, one seed, one GPU worker.
# Usage: bash scripts/run_planner_5080_smoke.sh [--dry-run]
# Optional environment variables: PYTHON_BIN and OUT_DIR.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -gt 1 ]]; then
  echo "Usage: $0 [--dry-run]" >&2
  exit 2
fi
case "${1:-}" in
  ""|--dry-run) ;;
  -h|--help)
    echo "Usage: $0 [--dry-run]"
    echo "Runs all eight configurations on GPU 0: five scenes, seed 0, one worker."
    echo "Set PYTHON_BIN to select Python, or OUT_DIR to select the results directory."
    exit 0
    ;;
  *) echo "Usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

planner_python="${PYTHON_BIN:-python}"
if [[ -z "${PYTHON_BIN:-}" && -x .venv/bin/python ]]; then
  planner_python=.venv/bin/python
fi
planner_out="${OUT_DIR:-runs/planner-5080-smoke-gamma098}"
export MUJOCO_GL=egl
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

planner_args=(
  --suite all --scenes 5 --sample-seeds 0 --gpus 0 --workers 1
  --out-dir "$planner_out"
)
if [[ "${1:-}" == --dry-run ]]; then
  "$planner_python" scripts/run_planner_experiments.py "${planner_args[@]}" --dry-run
  exit 0
fi

mkdir -p "$planner_out"
"$planner_python" -u scripts/run_planner_experiments.py "${planner_args[@]}" \
  2>&1 | tee "$planner_out/launcher.log"
"$planner_python" scripts/summarize_planner_experiments.py "$planner_out" \
  | tee "$planner_out/summary.tsv"
