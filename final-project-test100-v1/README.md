# Final Project Test Set (100 scenes)

Release: final-project-test100-v1

This is the 100-scene held-out evaluation set announced in [Ed #69](https://edstem.org/us/courses/104588/discussion/8569421). It is distinct from the repository's existing hash-based `test` split and from the validation sets. Use the supplied scene list; `--split test` alone does not select this set.

Download `final-project-test100-v1.zip` from Canvas Files: https://canvas.upenn.edu/courses/1950257/files

Submission: https://canvas.upenn.edu/courses/1950257/assignments/15306067
Deadline: December 17

## Contents and integrity

The release includes `scene_seeds.json`, `goals.npz`, `goals.json`, `baseline_scores.json`, `dataset_manifest.json`, `evaluation-harness.patch`, `validate_test_set.py`, and `SHA256SUMS`.

Check SHA-256 using `sha256sum -c SHA256SUMS` on Linux (or `shasum -a 256 -c SHA256SUMS` on macOS). Keep the original package and reports.

The script reached the fourth stage in 99 of the 100 selected scenes. All 100 scenes remain in the set; the remaining scene uses the original fallback goal behavior.

The goals use the released scripted nominal + recovery controller, 4 stages, horizon 1795, image resolution 128 (two views tiled to 128×256), and subgoal interval 80. Unreached stages follow the original generator's fallback behavior. Scenes are not removed based on baseline performance.

## Frozen code and evaluator integration

The Dec 14 student code freeze remains the reference required by the held-out announcement. Keep the frozen commit/notebook intact and record it with the submitted results. The staff generator's source version is a separate provenance item.

Keep the December 14 frozen commit/notebook and agent implementation unchanged. Apply the supplied evaluator patch in a separate evaluation copy after git apply --check, and retain the frozen version identifier plus the evaluator patch hash with your results. If it conflicts with your custom evaluator, preserve your frozen method and contact staff for integration assistance; do not replace your method with the baseline.

For a fresh official checkout, first follow the repository setup instructions, including the pinned Sharpa hand assets (scripts/fetch_assets.py). GPU rendering requires an EGL loader and NVIDIA EGL support. The release manifest records the actual generator/evaluator package versions and hand asset commit; use a comparable environment for reproducibility.

The supplied patch is based on official repository commit `9540172640099ac764e3eeca52d09265dbb018fb`. It adds explicit scene selection, manifest hashing, and synchronized reset-plus-step timing; it does not change the agent or simulator. A staff-approved application to a separate evaluation checkout starts with:

```bash
git apply --check "$TEST_SET/evaluation-harness.patch"
git apply "$TEST_SET/evaluation-harness.patch"
```

If it conflicts with your frozen implementation, preserve the original and contact staff for integration instructions. Do not silently replace your agent with the staff baseline.

## Evaluation command

Set `TEST_SET` to the extracted release directory, `POLICY` and `WORLD_MODEL` to your permitted checkpoint paths, `GPU_IDS` to available physical GPU IDs, and `OUT_DIR` to a new output directory. Run from your approved evaluation checkout with its Python environment.

The example below is the released goal-planning baseline configuration. A team's frozen method must retain its own frozen agent/configuration and use the supplied evaluation scenes and task settings.

```bash
python -m assignment.training.planning.evaluate "$POLICY" \
  --world-model "$WORLD_MODEL" --kind goal \
  --goals "$TEST_SET/goals.npz" \
  --seeds-file "$TEST_SET/scene_seeds.json" \
  --split final-project-test100-v1 --scenes 100 \
  --target-count 4 --horizon 1795 --resolution 128 \
  --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
  --sample-seeds 0 2 3 --gpus "$GPU_IDS" --workers 1 \
  --out-dir "$OUT_DIR"
```

Validate the three output files explicitly:

```bash
python "$TEST_SET/validate_test_set.py" \
  --scenes "$TEST_SET/scene_seeds.json" results \
  "$RESULT_SEED_0" "$RESULT_SEED_2" "$RESULT_SEED_3"
```

Use each JSON's `sample_seed`, not its filename: seed 0 does not receive a `.sample0` suffix in the evaluator's naming convention. Each report must contain exactly the supplied 100 distinct `episodes[].scene_seed` values. The checker rejects missing runs, duplicate scenes, duplicate sample seeds, mismatched task settings, and summary inconsistencies.

## Metric and compute budget

For each sample seed, calculate the arithmetic mean of `episodes[].max_placed`. Average the three seed means (0, 2, 3). This is `mean_max_placed`, not `final_count`. The baseline value and per-seed values are in `baseline_scores.json`.


Students submit their own evaluation JSONs. The remaining rubric and scoring rules are unchanged. The integrity checker computes raw metrics; it does not determine eligibility, grades, or ranking.

The existing 3× compute cap remains. Initial planning/decoding and servo computation count toward agent_s. The supplied evaluator synchronizes CUDA and includes reset plus step time. The released baseline was evaluated on NVIDIA B200 GPUs.

See the [rubric and metric clarification](https://edstem.org/us/courses/104588/discussion/8560833) for track definitions and scoring. No new submission, tuning, or code-change permission is created by this README.
