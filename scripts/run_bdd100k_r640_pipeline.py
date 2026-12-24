# -*- coding: utf-8 -*-
"""Unified end-to-end BDD100K R=640 Phase B (training) + optional Phase C + compact archive pipeline.

Supports both the primary 20-epoch R=640 control (`--epochs 20`) and Pre-registered Addendum A
40-epoch source-domain convergence control (`--epochs 40`), with optional live TensorBoard syncing
(`scripts/tb_sync.py`), OpenMP/BLAS thread caps for high-core hosts, and `--skip_phase_c` to offload
CPU-bound COCOeval Phase C onto a local workstation.
"""
from __future__ import annotations
import os, sys, json, time, shutil, tarfile, argparse, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_VER = "bdd100k_v1_day2night_2026-12-23"
DEFAULT_SPLIT_SHA = "6286638140827a41c44a5209ec974533a5885c0d895d99b6fab0e179907710f3"


def probe_vram_r640(env: dict, data_root: str, manifest: str, split: str, ann: str, init_w: str) -> float:
    probe_dir = os.path.join(ROOT, "work", "_r640_vram_probe")
    if os.path.exists(probe_dir):
        shutil.rmtree(probe_dir)
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "train_pilot.py"),
        "--dataset", "bdd100k", "--condition", "rgb_full",
        "--imgsz", "640", "--batch", "64", "--workers", "4",
        "--epochs", "1", "--seed", "999",
        "--limit_train", "256", "--limit_val", "64", "--eval_splits", "val",
        "--dataset_root", data_root, "--manifest_csv", manifest,
        "--split_csv", split, "--annotation_jsonl", ann,
        "--init_weights", init_w, "--out", probe_dir,
    ]
    t0 = time.time()
    rc = subprocess.call(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    if rc != 0:
        raise RuntimeError(f"VRAM probe failed rc={rc}")
    mf = json.load(open(os.path.join(probe_dir, "metrics_final.json"), encoding="utf-8"))
    peak_mb = float(mf.get("peak_gpu_mem_mb", 16000.0))
    shutil.rmtree(probe_dir, ignore_errors=True)
    print(f"[probe] R=640 batch=64 FP32 peak_gpu_mem_mb={peak_mb:.1f} MB ({time.time()-t0:.1f}s)", flush=True)
    return peak_mb


def pack_results(out_root: str, out_tar: str):
    os.makedirs(os.path.dirname(os.path.abspath(out_tar)), exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for dp, _, fns in os.walk(out_root):
            if os.path.sep + "preds" in dp or dp.endswith(os.path.sep + "preds"):
                continue
            for fn in fns:
                if fn == "last.pt":
                    continue
                fp = os.path.join(dp, fn)
                tf.add(fp, arcname=os.path.relpath(fp, out_root))
    print(f"[pack] Created {out_tar}: {os.path.getsize(out_tar)/1e6:.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out_root", default=None)
    ap.add_argument("--dataset_root", default=os.path.join(ROOT, "data", "BDD100K"))
    ap.add_argument("--manifest_csv", default=os.path.join(ROOT, "deliverables", "bdd100k_manifest.csv"))
    ap.add_argument("--split_csv", default=os.path.join(ROOT, "deliverables", "bdd100k_split.csv"))
    ap.add_argument("--annotation_jsonl", default=os.path.join(ROOT, "deliverables", "bdd100k_annotations.jsonl"))
    ap.add_argument("--init_weights", default=os.path.join(ROOT, "work", "pretrained", "yolo11n.pt"))
    ap.add_argument("--data_version", default=DEFAULT_DATA_VER)
    ap.add_argument("--split_sha256", default=DEFAULT_SPLIT_SHA)
    ap.add_argument("--max_parallel", type=int, default=0, help="0 = auto via VRAM probe")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--phase_c_parallel", type=int, default=3)
    ap.add_argument("--skip_phase_c", action="store_true")
    ap.add_argument("--tb_dir", default=None, help="Optional TensorBoard logdir for live tb_sync.py")
    ap.add_argument("--archive_out", default=None, help="Optional compact .tar.gz output path")
    args = ap.parse_args()

    out_root = args.out_root or os.path.join(
        ROOT, "runs", "p2_bdd100k_r640" if args.epochs == 20 else f"p2_bdd100k_r640_ep{args.epochs}"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")

    tb_proc = None
    if args.tb_dir:
        os.makedirs(args.tb_dir, exist_ok=True)
        tb_proc = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "scripts", "tb_sync.py"),
             "--runs_root", out_root, "--tb_dir", args.tb_dir, "--watch", "10"],
            env=env,
        )

    t_all = time.time()
    try:
        all_done = all(
            os.path.exists(os.path.join(out_root, f"pre640_{m}_s{s}", "metrics_final.json"))
            for m in ("none", "brightness") for s in (42, 43, 44)
        )
        if not all_done:
            mp = args.max_parallel
            if mp <= 0:
                peak_mb = probe_vram_r640(env, args.dataset_root, args.manifest_csv, args.split_csv, args.annotation_jsonl, args.init_weights)
                mp = 6 if peak_mb <= 13500 else (3 if peak_mb <= 21000 else 2)
            cmd_b = [
                sys.executable, os.path.join(ROOT, "scripts", "run_bdd100k_queue.py"),
                "--dataset_root", args.dataset_root,
                "--manifest_csv", args.manifest_csv,
                "--split_csv", args.split_csv,
                "--annotation_jsonl", args.annotation_jsonl,
                "--data_version", args.data_version,
                "--split_sha256", args.split_sha256,
                "--init_weights", args.init_weights,
                "--imgsz", "640", "--epochs", str(args.epochs), "--batch", "64",
                "--workers", str(args.workers),
                "--seeds", "42,43,44",
                "--photometrics", "none,brightness",
                "--max_parallel", str(mp),
                "--out_root", out_root,
            ]
            rc = subprocess.call(cmd_b, env=env)
            if rc != 0:
                raise RuntimeError(f"Phase B queue failed rc={rc}")

        sup = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "traffic sign"]
        for mode in ("none", "brightness"):
            vals, sups, best_eps = [], [], []
            for s in (42, 43, 44):
                d = json.load(open(os.path.join(out_root, f"pre640_{mode}_s{s}", "metrics_final.json"), encoding="utf-8"))
                m = d["evaluations"]["val|primary"]
                vals.append(m["AP50_95_macro"] * 100.0)
                sups.append(float(np.mean([m["per_class"][c]["AP50_95"] for c in sup])) * 100.0)
                best_eps.append(d.get("best_epoch", -1))
            print(
                f"  val_day_dev ep{args.epochs} pre640_{mode:10s}: 10-cls={np.mean(vals):.2f}+-{np.std(vals,ddof=1):.2f}% | "
                f"9-cls_sup={np.mean(sups):.2f}+-{np.std(sups,ddof=1):.2f}% | best_eps={best_eps}",
                flush=True,
            )

        if not args.skip_phase_c:
            cmd_c = [
                sys.executable, os.path.join(ROOT, "scripts", "run_bdd100k_phase_c.py"),
                "--runs_root", out_root,
                "--out_dir", os.path.join(out_root, "phase_c"),
                "--tag_prefix", "pre640",
                "--dataset_root", args.dataset_root,
                "--manifest_csv", args.manifest_csv,
                "--split_csv", args.split_csv,
                "--annotation_jsonl", args.annotation_jsonl,
                "--data_version", args.data_version,
                "--split_sha256", args.split_sha256,
                "--max_parallel", str(args.phase_c_parallel),
                "--workers", "4",
                "--batch_size", "64",
            ]
            rc = subprocess.call(cmd_c, env=env)
            if rc != 0:
                raise RuntimeError(f"Phase C failed rc={rc}")

        if args.archive_out:
            pack_results(out_root, args.archive_out)
        print(f"ALL_R640_EP{args.epochs}_COMPLETE in {(time.time()-t_all)/60:.1f} min", flush=True)
    finally:
        if tb_proc is not None:
            time.sleep(12)
            tb_proc.terminate()


if __name__ == "__main__":
    main()
