# -*- coding: utf-8 -*-
"""Throughput benchmark for train_pilot configurations (short subset; reference vs throughput modes).
Records train-loop images/s and wall time; optional concurrency test with independent processes.
This is an infrastructure benchmark only and must not be mixed into scientific comparisons.
"""
import os, sys, json, time, subprocess, argparse, shutil, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")


def run_cmd(outdir, extra, timeout=600):
    if os.path.exists(outdir):
        shutil.rmtree(outdir)
    cmd = [PY, os.path.join(ROOT, "scripts", "train_pilot.py"), "--condition", "rgb_full", "--seed", "42", "--epochs", "1", "--batch", "64",
           "--limit_train", "512", "--limit_val", "16", "--workers", "4", "--eval_every", "1000", "--eval_splits", "", "--out", outdir] + extra
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    wall = time.time() - t0
    if p.returncode != 0:
        return {"error": p.stderr[-800:], "wall_sec": wall}
    log = os.path.join(outdir, "train_log.jsonl")
    recs = [json.loads(l) for l in open(log, encoding="utf-8")]
    train_sec = sum(r["sec"] for r in recs)
    cfg = json.load(open(os.path.join(outdir, "config.json"), encoding="utf-8"))
    return {"wall_sec": round(wall, 2), "train_loop_sec": round(train_sec, 2), "images": 512,
            "train_images_per_s": round(512 / max(train_sec, 1e-6), 1), "amp": cfg.get("amp_mode"), "channels_last": cfg.get("channels_last"),
            "workers": cfg.get("workers"), "cache": bool(cfg.get("cache_npy_path"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "deliverables", "THROUGHPUT_BENCHMARK.json"))
    ap.add_argument("--concurrency", action="store_true")
    args = ap.parse_args()
    configs = [
        ("baseline_w0_fp32", ["--workers", "0", "--amp_mode", "fp32"]),
        ("workers4_fp32", ["--workers", "4", "--amp_mode", "fp32"]),
        ("workers8_fp32", ["--workers", "8", "--amp_mode", "fp32"]),
        ("workers4_fp16", ["--workers", "4", "--amp_mode", "fp16"]),
        ("workers4_bf16", ["--workers", "4", "--amp_mode", "bf16"]),
        ("workers4_fp32_cl", ["--workers", "4", "--amp_mode", "fp32", "--channels_last"]),
        ("workers4_fp16_cl", ["--workers", "4", "--amp_mode", "fp16", "--channels_last"]),
        ("cache_w4_fp32", ["--workers", "4", "--amp_mode", "fp32", "--cache_dir", os.path.join(ROOT, "work", "cache")]),
        ("cache_w4_fp16_cl", ["--workers", "4", "--amp_mode", "fp16", "--channels_last", "--cache_dir", os.path.join(ROOT, "work", "cache")]),
    ]
    res = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "subset_train_images": 512, "batch": 64, "note": "short benchmark; includes per-epoch val on 16 images; wall includes Python/torch import; compare train_images_per_s", "configs": {}}
    for name, extra in configs:
        outdir = os.path.join(ROOT, "work", "bench", name)
        r = run_cmd(outdir, extra)
        res["configs"][name] = r
        print(name, r, flush=True)
    if args.concurrency:
        conc = {}
        for n in [1, 2, 4]:
            procs = []; t0 = time.time()
            for k in range(n):
                outdir = os.path.join(ROOT, "work", "bench", f"conc_{n}_{k}")
                if os.path.exists(outdir): shutil.rmtree(outdir)
                cmd = [PY, os.path.join(ROOT, "scripts", "train_pilot.py"), "--condition", "rgb_full", "--seed", str(42 + k), "--epochs", "1", "--batch", "64",
                       "--limit_train", "512", "--limit_val", "16", "--workers", "2", "--eval_every", "1000", "--eval_splits", "",
                       "--amp_mode", "fp16", "--out", outdir]
                procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"}))
            ok = 0; errs = []
            for k, p in enumerate(procs):
                try:
                    _, err = p.communicate(timeout=600)
                except Exception:
                    p.kill(); _, err = p.communicate(); errs.append(err[-300:]); continue
                outdir = os.path.join(ROOT, "work", "bench", f"conc_{n}_{k}")
                log = os.path.join(outdir, "train_log.jsonl")
                if p.returncode == 0 and os.path.exists(log):
                    ok += 1
                else:
                    errs.append((err or "")[-300:])
            wall = time.time() - t0
            conc[n] = {"requested": n, "succeeded": ok, "failed": n - ok, "wall_sec": round(wall, 2),
                       "runs_per_min": round(ok / wall * 60, 3) if ok else 0.0, "images_per_s_aggregate": round(ok * 512 / wall, 1) if ok else 0.0,
                       "errors": errs}
            print("concurrency", n, conc[n], flush=True)
        res["concurrency_fp16_workers2_subset512"] = conc
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
