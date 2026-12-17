#!/usr/bin/env python3
"""CPU-only integrity checks. Computes raw metrics; never assigns grades or ranks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

SAMPLES = {0, 2, 3}
TASK = {"target_count": 4, "horizon": 1795, "terminate_on_ground": False}
BASELINE_CONFIG = {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()

def scenes(path):
    data = json.loads(Path(path).read_text())
    require(isinstance(data, list), "scene list must be a JSON array")
    require(len(data) == 100, "expected exactly 100 scenes")
    require(all(type(s) is int and 0 <= s <= 2144483647 for s in data), "invalid scene seed")
    require(len(set(data)) == len(data), "duplicate scene seed")
    return data

def goals(path, expected, metadata=None):
    import numpy as np
    with np.load(path, allow_pickle=False) as f:
        required = {"seeds", "frames", "steps", "init_frames", "sub_frames", "sub_steps", "sub_count"}
        require(required <= set(f.files), "missing goals arrays")
        data = {k: f[k] for k in required}
    require(data["seeds"].dtype.kind in "iu", "non-integer goals seeds")
    require(data["seeds"].tolist() == expected, "goals scene list/order differs")
    n, r = len(expected), 128
    for k, shape in [("frames", (n, 4, r, 2*r, 3)), ("init_frames", (n, r, 2*r, 3))]:
        require(data[k].shape == shape and data[k].dtype == np.uint8, k + " invalid shape/dtype")
    sub = data["sub_frames"]
    require(sub.ndim == 5 and sub.shape[0] == n and sub.shape[2:] == (r, 2*r, 3)
            and sub.dtype == np.uint8, "sub_frames invalid")
    width = sub.shape[1]
    require(data["sub_count"].shape == (n,) and data["sub_count"].dtype.kind in "iu", "sub_count invalid")
    require(data["sub_steps"].shape == (n, width) and data["sub_steps"].dtype.kind in "iu", "sub_steps invalid")
    require(data["steps"].shape == (n, 4) and data["steps"].dtype.kind in "iu", "steps invalid")
    require(np.all((data["steps"] == -1) | ((data["steps"] >= 1) & (data["steps"] <= 1795))), "stage steps out of range")
    for i, count in enumerate(data["sub_count"]):
        require(1 <= count <= width, "invalid sub_count value")
        steps = data["sub_steps"][i, :count]
        require(np.all((steps >= 1) & (steps <= 1795)) and np.all(np.diff(steps) > 0), "subgoal steps invalid")
        require(np.all(data["sub_steps"][i, count:] == -1), "subgoal padding invalid")
    if metadata:
        m = json.loads(Path(metadata).read_text())
        for k, value in {"scenes": 100, "stages": 4, "horizon": 1795, "every": 80}.items():
            require(type(m.get(k)) is int and m[k] == value, "goals metadata mismatch: " + k)
    return {"status": "PASS", "sha256": digest(path), "scenes": n,
            "stage_reached": {str(k+1): float((data["steps"][:, k] >= 0).mean()) for k in range(4)},
            "scope": "schema, identity, bounds; not a visual or physics correctness certificate"}

def results(paths, expected, baseline=False, scene_sha=None):
    require(len(paths) == 3, "supply exactly three result JSON files")
    by_seed, signatures = {}, []
    for path in paths:
        d = json.loads(Path(path).read_text())
        sample = d.get("sample_seed")
        require(type(sample) is int and sample in SAMPLES, "unexpected/missing sample_seed")
        require(sample not in by_seed, "duplicate/conflicting sample_seed: " + str(sample))
        require(d.get("task") == TASK, "task settings differ")
        eps = d.get("episodes")
        require(isinstance(eps, list) and len(eps) == len(expected), "episode count mismatch")
        found = [e.get("scene_seed") for e in eps]
        require(all(type(s) is int for s in found), "invalid scene_seed")
        require(len(set(found)) == len(found), "duplicate episode scene_seed")
        require(set(found) == set(expected), "episode scene set differs")
        values = [e.get("max_placed") for e in eps]
        require(all(type(v) is int and 0 <= v <= 4 for v in values), "invalid max_placed")
        times = [e.get("agent_s") for e in eps]
        require(all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in times), "invalid agent_s")
        mean = sum(values) / len(values)
        reported = d.get("summary", {}).get("mean_max_placed")
        require(type(reported) in (int, float) and math.isfinite(reported)
                and math.isclose(reported, mean, abs_tol=1e-8, rel_tol=0), "summary mean differs from episodes")
        require(d.get("summary", {}).get("episodes") == len(expected), "summary episode count differs")
        require(isinstance(d.get("code"), str) and bool(d["code"]), "code provenance missing")
        require(isinstance(d.get("config"), dict), "config missing")
        if baseline:
            require(d.get("kind") == "goal" and d["config"] == BASELINE_CONFIG, "wrong planner baseline/config")
            require(d.get("timing_protocol") == "reset_plus_step_cuda_synchronized_v1", "baseline timing protocol missing")
        if d.get("timing_protocol") == "reset_plus_step_cuda_synchronized_v1":
            for e in eps:
                for key in ("reset_s", "step_agent_s", "agent_total_s"):
                    require(type(e.get(key)) in (int, float) and math.isfinite(e[key]) and e[key] >= 0,
                            "invalid timing field: " + key)
                require(math.isclose(e["agent_s"], e["reset_s"] + e["step_agent_s"], abs_tol=3e-6, rel_tol=0), "agent_s must include reset and step time")
                require(math.isclose(e["agent_total_s"], e["agent_s"], abs_tol=3e-6, rel_tol=0), "total timing mismatch")
        if scene_sha is not None and "scene_manifest_sha256" in d:
            require(d["scene_manifest_sha256"] == scene_sha, "scene manifest hash differs")
        if "resolution" in d:
            require(d["resolution"] == 128, "resolution differs")
        signatures.append(json.dumps({k: d.get(k) for k in
                                      ("code", "kind", "config", "policy", "world_model", "goals", "split", "timing_protocol")}, sort_keys=True))
        row = {"sample_seed": sample, "file": str(path), "sha256": digest(path),
               "mean_max_placed": mean, "mean_agent_s": sum(times)/len(times)}
        if all("reset_s" in e and "agent_total_s" in e for e in eps):
            for key in ("reset_s", "agent_total_s"):
                require(all(type(e[key]) in (int, float) and math.isfinite(e[key]) and e[key] >= 0 for e in eps),
                        "invalid timing: " + key)
                row["mean_" + key] = sum(e[key] for e in eps)/len(eps)
        by_seed[sample] = row
    require(set(by_seed) == SAMPLES, "sample seeds must be 0, 2, 3")
    require(len(set(signatures)) == 1, "run provenance/config differs across sample seeds")
    return {"status": "PASS", "runs": [by_seed[s] for s in sorted(SAMPLES)],
            "mean_max_placed": sum(r["mean_max_placed"] for r in by_seed.values())/3,
            "mean_agent_s": sum(r["mean_agent_s"] for r in by_seed.values())/3,
            "scope": "raw metrics only; frozen-code attestation, timing eligibility and grading require staff review"}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes", type=Path, required=True)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("scenes")
    g = commands.add_parser("goals")
    g.add_argument("file", type=Path)
    g.add_argument("--metadata", type=Path, required=True)
    r = commands.add_parser("results")
    r.add_argument("files", nargs="+", type=Path)
    r.add_argument("--baseline", action="store_true")
    args = p.parse_args()
    try:
        seeds = scenes(args.scenes)
        if args.command == "scenes":
            out = {"status": "PASS", "scenes": len(seeds), "sha256": digest(args.scenes)}
        elif args.command == "goals":
            out = goals(args.file, seeds, args.metadata)
        else:
            out = results(args.files, seeds, args.baseline, digest(args.scenes))
        print(json.dumps(out, indent=2))
        return 0
    except (ValueError, KeyError, TypeError, OSError) as e:
        print(json.dumps({"status": "FAIL", "error": str(e)}))
        return 1

if __name__ == "__main__":
    sys.exit(main())
