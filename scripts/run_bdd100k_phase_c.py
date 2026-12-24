# -*- coding: utf-8 -*-
"""Multi-seed Phase C confirmatory BN intervention suite + label-free safety observables launcher for BDD100K."""
from __future__ import annotations
import os, sys, json, time, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_VER = "bdd100k_v1_day2night_2026-12-23"
DEFAULT_SPLIT_SHA = "6286638140827a41c44a5209ec974533a5885c0d895d99b6fab0e179907710f3"


def run_one(tag: str, run_dir: str, out_dir: str, workers: int, batch_size: int,
            dataset_root: str, manifest_csv: str, split_csv: str, annotation_jsonl: str,
            data_version: str, split_sha256: str, gzip_preds: bool = True):
    eval_json = os.path.join(out_dir, f"{tag}_eval_suite.json")
    safe_json = os.path.join(out_dir, f"{tag}_safety_obs.json")
    preds_dir = os.path.join(out_dir, "preds", tag)
    log_path = os.path.join(out_dir, f"{tag}_phase_c.log")
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    rc1 = 0
    rc2 = 0
    with open(log_path, "a", encoding="utf-8") as lf:
        if not os.path.exists(eval_json):
            cmd1 = [
                sys.executable, os.path.join(ROOT, "scripts", "bdd100k_eval_suite.py"),
                "--run", run_dir,
                "--dataset", "bdd100k",
                "--dataset_root", dataset_root,
                "--manifest_csv", manifest_csv,
                "--split_csv", split_csv,
                "--annotation_jsonl", annotation_jsonl,
                "--data-version", data_version,
                "--split-sha256", split_sha256,
                "--main_calib_size", "32",
                "--sens_calib_sizes", "8,32,128",
                "--seed", "20261218",
                "--batch_size", str(batch_size),
                "--workers", str(workers),
                "--save_preds_dir", preds_dir,
                "--out", eval_json,
            ]
            if gzip_preds:
                cmd1.append("--gzip_preds")
            lf.write("=== EVAL SUITE ===\n" + " ".join(cmd1) + "\n")
            lf.flush()
            rc1 = subprocess.call(cmd1, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if rc1 == 0 and not os.path.exists(safe_json):
            cmd2 = [
                sys.executable, os.path.join(ROOT, "scripts", "bn_safety_observables.py"),
                "--run", run_dir,
                "--dataset", "bdd100k",
                "--dataset_root", dataset_root,
                "--manifest_csv", manifest_csv,
                "--split_csv", split_csv,
                "--annotation_jsonl", annotation_jsonl,
                "--source_split", "val",
                "--target_split", "calib_night",
                "--eval_source_retention",
                "--out", safe_json,
            ]
            lf.write("\n=== SAFETY OBSERVABLES ===\n" + " ".join(cmd2) + "\n")
            lf.flush()
            rc2 = subprocess.call(cmd2, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return {"tag": tag, "rc_eval": rc1, "rc_safe": rc2, "wall_sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", default="runs/p2_bdd100k_r640")
    ap.add_argument("--out_dir", default="runs/p2_bdd100k_r640/phase_c")
    ap.add_argument("--tag_prefix", default="pre640")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--photometrics", default="none,brightness")
    ap.add_argument("--dataset_root", default=os.path.join(ROOT, "data", "BDD100K"))
    ap.add_argument("--manifest_csv", default=os.path.join(ROOT, "deliverables", "bdd100k_manifest.csv"))
    ap.add_argument("--split_csv", default=os.path.join(ROOT, "deliverables", "bdd100k_split.csv"))
    ap.add_argument("--annotation_jsonl", default=os.path.join(ROOT, "deliverables", "bdd100k_annotations.jsonl"))
    ap.add_argument("--data_version", default=DEFAULT_DATA_VER)
    ap.add_argument("--split_sha256", default=DEFAULT_SPLIT_SHA)
    ap.add_argument("--max_parallel", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--no_gzip", action="store_true")
    args = ap.parse_args()

    modes = [m.strip() for m in args.photometrics.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tags = [f"{args.tag_prefix}_{mode}_s{s}" for mode in modes for s in seeds]
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.max_parallel)) as ex:
        futs = {
            ex.submit(
                run_one, tag, os.path.join(args.runs_root, tag), args.out_dir,
                args.workers, args.batch_size,
                args.dataset_root, args.manifest_csv, args.split_csv, args.annotation_jsonl,
                args.data_version, args.split_sha256, not args.no_gzip,
            ): tag
            for tag in tags
        }
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(json.dumps(r), flush=True)
    json.dump({"results": results}, open(os.path.join(args.out_dir, "phase_c_summary.json"), "w", encoding="utf-8"), indent=2)
    if any(r["rc_eval"] != 0 or r["rc_safe"] != 0 for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
