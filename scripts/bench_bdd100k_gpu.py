# -*- coding: utf-8 -*-
"""Phase A real throughput, peak VRAM, GPU utilization & concurrency benchmark for BDD100K.

Measures real wall-clock throughput on a 2,048-image subset of BDD100K (2 epochs so epoch 1
reflects steady-state DataLoader throughput without startup bias) across batch sizes, DataLoader
workers, FP32 vs BF16, and concurrent training jobs.
"""
from __future__ import annotations
import os, sys, json, time, shutil, threading, subprocess, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class GpuMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thr = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                     "--format=csv,noheader,nounits"],
                    text=True, stderr=subprocess.DEVNULL,
                ).strip().splitlines()[0]
                u, m, p = [float(x.strip()) for x in out.split(",")[:3]]
                self.samples.append((u, m, p))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=2.0)
        if not self.samples:
            return {"gpu_util_mean": None, "gpu_util_p90": None, "vram_peak_mb": None, "power_mean_w": None}
        arr = np.array(self.samples, dtype=np.float64)
        return {
            "n_samples": len(self.samples),
            "gpu_util_mean": round(float(arr[:, 0].mean()), 1),
            "gpu_util_p90": round(float(np.quantile(arr[:, 0], 0.90)), 1),
            "vram_peak_mb": round(float(arr[:, 1].max()), 1),
            "power_mean_w": round(float(arr[:, 2].mean()), 1),
        }


def run_train_case(name, n_proc, batch, workers, amp_mode, imgsz, n_train, n_val, epochs,
                   dataset_root, manifest_csv, split_csv, ann_jsonl, init_weights, tmp_root):
    case_dir = os.path.join(tmp_root, name)
    if os.path.exists(case_dir):
        shutil.rmtree(case_dir)
    os.makedirs(case_dir, exist_ok=True)
    mon = GpuMonitor(0.5)
    mon.start()
    t0 = time.time()
    procs = []
    for k in range(n_proc):
        odir = os.path.join(case_dir, f"p{k}")
        cmd = [
            sys.executable, os.path.join(ROOT, "scripts", "train_pilot.py"),
            "--dataset", "bdd100k",
            "--condition", "rgb_full",
            "--imgsz", str(imgsz),
            "--batch", str(batch),
            "--workers", str(workers),
            "--amp_mode", amp_mode,
            "--epochs", str(epochs),
            "--seed", str(100 + k),
            "--limit_train", str(n_train),
            "--limit_val", str(n_val),
            "--eval_splits", "val",
            "--dataset_root", dataset_root,
            "--manifest_csv", manifest_csv,
            "--split_csv", split_csv,
            "--annotation_jsonl", ann_jsonl,
            "--out", odir,
        ]
        if init_weights:
            cmd += ["--init_weights", init_weights]
        logf = open(os.path.join(case_dir, f"p{k}.log"), "w", encoding="utf-8")
        procs.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT), logf, odir))
    rcs = []
    for p, logf, _ in procs:
        rcs.append(p.wait())
        logf.close()
    wall = time.time() - t0
    gpu = mon.stop()
    train_loop_secs = []
    for _, _, odir in procs:
        lp = os.path.join(odir, "train_log.jsonl")
        if os.path.exists(lp):
            ep_lines = [json.loads(line) for line in open(lp, encoding="utf-8") if line.strip()]
            if len(ep_lines) >= 2:
                train_loop_secs.append(float(np.mean([e.get("train_sec", e.get("sec", 0)) for e in ep_lines[1:]])))
    res = {
        "name": name,
        "n_proc": n_proc,
        "batch": batch,
        "workers": workers,
        "amp_mode": amp_mode,
        "imgsz": imgsz,
        "n_train": n_train,
        "epochs": epochs,
        "exit_codes": rcs,
        "all_ok": all(rc == 0 for rc in rcs),
        "wall_sec": round(wall, 2),
        "aggregate_img_per_sec_wall": round((n_proc * n_train * epochs) / max(wall, 1e-6), 1),
        "steady_epoch_sec_mean": round(float(np.mean(train_loop_secs)), 2) if train_loop_secs else None,
        "est_full_10k_20ep_6runs_min": round(((wall / max(n_proc, 1)) * (10000.0 / n_train) * (20.0 / epochs) * 6.0) / 60.0, 1),
        "gpu": gpu,
    }
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--manifest_csv", required=True)
    ap.add_argument("--split_csv", required=True)
    ap.add_argument("--annotation_jsonl", required=True)
    ap.add_argument("--init_weights", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--n_train", type=int, default=2048)
    ap.add_argument("--n_val", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--tmp_root", default="/tmp/visage_bench_gpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    hw = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0,
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    print("HW:", json.dumps(hw), flush=True)

    cases = [
        ("tr_1p_b32_w4_fp32", 1, 32, 4, "fp32"),
        ("tr_1p_b64_w2_fp32", 1, 64, 2, "fp32"),
        ("tr_1p_b64_w4_fp32", 1, 64, 4, "fp32"),
        ("tr_1p_b64_w8_fp32", 1, 64, 8, "fp32"),
        ("tr_1p_b64_w4_bf16", 1, 64, 4, "bf16"),
        ("tr_2p_b64_w4_fp32", 2, 64, 4, "fp32"),
        ("tr_3p_b64_w3_fp32", 3, 64, 3, "fp32"),
    ]
    results = []
    for name, np_, bs, wk, amp in cases:
        results.append(run_train_case(
            name, np_, bs, wk, amp, args.imgsz, args.n_train, args.n_val, args.epochs,
            args.dataset_root, args.manifest_csv, args.split_csv, args.annotation_jsonl,
            args.init_weights, args.tmp_root,
        ))
    out = {"hardware": hw, "results": results}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("BENCHMARK SAVED ->", args.out, flush=True)


if __name__ == "__main__":
    main()
