# -*- coding: utf-8 -*-
"""Resumable, isolated multi-seed training queue runner for BDD100K Phase B experiments.

Features:
  - Skips completed runs (`metrics_final.json` present) and automatically resumes interrupted runs
    when `last.pt` exists (clearing stale `.run.lock` only after verifying no live PID).
  - Enforces `--eval_splits val` (blind confirmatory protocol) and data-version / split SHA-256 locks.
  - Supports controlled concurrency (`--max_parallel`) and records wall times, exit codes, and per-run logs.
"""
from __future__ import annotations
import os, sys, json, time, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _clean_stale_lock(run_dir: str):
    lp = os.path.join(run_dir, ".run.lock")
    if os.path.exists(lp):
        try:
            pid = int(open(lp, encoding="utf-8").read().strip())
        except Exception:
            pid = -1
        if pid <= 0 or not _is_pid_alive(pid):
            os.remove(lp)


def run_one_train(job: dict, common: dict):
    out_dir = job["out"]
    mf = os.path.join(out_dir, "metrics_final.json")
    if os.path.exists(mf):
        return {"tag": job["tag"], "status": "skipped_done", "rc": 0, "wall_sec": 0.0}
    if os.path.exists(out_dir):
        _clean_stale_lock(out_dir)
    last_pt = os.path.join(out_dir, "last.pt")
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "train_pilot.py"),
        "--dataset", "bdd100k",
        "--condition", "rgb_full",
        "--imgsz", str(job["imgsz"]),
        "--batch", str(common["batch"]),
        "--workers", str(common["workers"]),
        "--epochs", str(job["epochs"]),
        "--seed", str(job["seed"]),
        "--photometric", job["photometric"],
        "--eval_splits", "val",
        "--dataset_root", common["dataset_root"],
        "--manifest_csv", common["manifest_csv"],
        "--split_csv", common["split_csv"],
        "--annotation_jsonl", common["annotation_jsonl"],
        "--out", out_dir,
    ]
    if common.get("data_version"):
        cmd += ["--data-version", common["data_version"]]
    if common.get("split_sha256"):
        cmd += ["--split-sha256", common["split_sha256"]]
    if os.path.exists(last_pt):
        cmd += ["--resume", last_pt, "--allow_overwrite"]
    elif common.get("init_weights"):
        cmd += ["--init_weights", common["init_weights"]]
        if os.path.exists(out_dir) and any(os.scandir(out_dir)):
            cmd += ["--allow_overwrite"]

    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    log_path = os.path.join(os.path.dirname(out_dir), f"{job['tag']}.log")
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {job['tag']} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        lf.write("CMD: " + " ".join(cmd) + "\n")
        lf.flush()
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT)
    wall = round(time.time() - t0, 2)
    return {"tag": job["tag"], "status": "ok" if rc == 0 else "failed", "rc": rc, "wall_sec": wall, "out": out_dir}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--manifest_csv", required=True)
    ap.add_argument("--split_csv", required=True)
    ap.add_argument("--annotation_jsonl", required=True)
    ap.add_argument("--data_version", default=None)
    ap.add_argument("--split_sha256", default=None)
    ap.add_argument("--init_weights", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--photometrics", default="none,brightness")
    ap.add_argument("--max_parallel", type=int, default=2)
    ap.add_argument("--out_root", required=True)
    args = ap.parse_args()

    common = {
        "dataset_root": args.dataset_root,
        "manifest_csv": args.manifest_csv,
        "split_csv": args.split_csv,
        "annotation_jsonl": args.annotation_jsonl,
        "data_version": args.data_version,
        "split_sha256": args.split_sha256,
        "init_weights": args.init_weights,
        "batch": args.batch,
        "workers": args.workers,
    }
    jobs = []
    for pm in [s.strip() for s in args.photometrics.split(",") if s.strip()]:
        for s in [int(x) for x in args.seeds.split(",") if x.strip()]:
            tag = f"pre{args.imgsz}_{pm}_s{s}"
            jobs.append({
                "tag": tag, "imgsz": args.imgsz, "epochs": args.epochs,
                "seed": s, "photometric": pm,
                "out": os.path.join(args.out_root, tag),
            })

    os.makedirs(args.out_root, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.max_parallel)) as ex:
        futs = {ex.submit(run_one_train, j, common): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(json.dumps(r), flush=True)
    summary_p = os.path.join(args.out_root, "queue_summary.json")
    json.dump({"jobs": results}, open(summary_p, "w", encoding="utf-8"), indent=2)
    if any(r["rc"] != 0 for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
