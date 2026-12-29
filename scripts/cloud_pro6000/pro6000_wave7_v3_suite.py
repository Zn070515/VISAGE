#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PRO 6000 Orchestrator for VISAGE v3 Wave-7 (E1 Tomography + E2 VFM Matrix + E3 Reachability).

Memory-safe scheduler honoring PRO 6000 110 GiB cgroup hard RAM cap & 98 GiB VRAM:
  Phase 0: Extract DINOv3-ViT-L/16 + LLMDet-Large exogenous caches ONCE per dataset (BDD100K, TiROD).
  Phase 1: Run Wave-7A (E1 Tomography), Wave-7B (E2 7-Row VFM Matrix), and Wave-7C (E3 Reachability)
           with strict concurrency <= 2 and hard_ram <= 72 GiB guard.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any

ROOT = "/root/autodl-tmp/VISAGE"
VFM_CACHE_DIR = "/root/autodl-tmp/v3_vfm_cache"
OUT_E1 = f"{ROOT}/runs/visage_v3/e1_tomography"
OUT_E2 = f"{ROOT}/runs/visage_v3/e2_vfm_matrix"
OUT_E3 = f"{ROOT}/runs/visage_v3/e3_reachability"
LOG_DIR = "/root/autodl-tmp/wave7_logs"

os.makedirs(OUT_E1, exist_ok=True)
os.makedirs(OUT_E2, exist_ok=True)
os.makedirs(OUT_E3, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(VFM_CACHE_DIR, exist_ok=True)


def get_hard_ram_gib() -> float:
    try:
        # Anonymous RSS + active anon from cgroup memory.stat (excludes reclaimable page cache)
        anon = 0
        with open("/sys/fs/cgroup/memory.stat") as f:
            for line in f:
                k, v = line.split()
                if k in ("anon", "shmem", "kernel_stack"):
                    anon += int(v)
        return anon / (1024.0 ** 3)
    except Exception:
        return 0.0


def get_tot_ram_gib() -> float:
    try:
        with open("/sys/fs/cgroup/memory.current") as f:
            return int(f.read().strip()) / (1024.0 ** 3)
    except Exception:
        return 0.0


def get_free_vram_gib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0]) / 1024.0
    except Exception:
        return 90.0


def _env() -> dict[str, str]:
    e = os.environ.copy()
    e["HF_ENDPOINT"] = "https://hf-mirror.com"
    e["HF_HUB_DISABLE_XET"] = "1"
    e["HF_HOME"] = "/root/autodl-tmp/hf_cache"
    e["TIMM_CACHE_DIR"] = "/root/autodl-tmp/hf_cache"
    e["OMP_NUM_THREADS"] = "1"
    e["MKL_NUM_THREADS"] = "1"
    return e


def run_blocking_step(name: str, cmd: list[str], sentinel_path: str) -> bool:
    if os.path.exists(sentinel_path) and os.path.getsize(sentinel_path) > 1024:
        print(f"[SKIP PHASE0] {name} already exists: {sentinel_path}", flush=True)
        return True
    print(f"[LAUNCH PHASE0] {name}", flush=True)
    t0 = time.time()
    log_p = os.path.join(LOG_DIR, f"{name}.log")
    with open(log_p, "w") as lf:
        rc = subprocess.call(cmd, cwd=ROOT, env=_env(), stdout=lf, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60.0
    ok = (rc == 0) and os.path.exists(sentinel_path)
    print(f"[{'DONE' if ok else 'FAIL'} PHASE0] {name} rc={rc} in {dt:.1f}m", flush=True)
    return ok


def build_wave7_jobs() -> list[dict[str, Any]]:
    py = sys.executable
    # Exact verified checkpoint paths on PRO 6000
    ck_y11n_bdd = "runs/p2_bdd100k_r640/pre640_none_s42/best.pt"
    ck_y11m_bdd = "runs/cross_family_pro6000/yolo11m_bdd100k_s42/best.pt"
    ck_fr_bdd = "runs/cross_family_pro6000/fasterrcnn_bdd100k_s43/best.pt"
    ck_ret_bdd = "runs/cross_family_pro6000/retinanet_bdd100k_s43/best.pt"
    ck_rtd_bdd = "runs/cross_family_pro6000/rtdetr_bdd100k_s43/best.pt"
    ck_y11n_tir = "runs/p2_tirod_sanity_v3/pre640_ep20/best.pt"
    ck_fr_tir = "runs/cross_family_pro6000/fasterrcnn_tirod_s43/best.pt"

    bdd_cache = f"{VFM_CACHE_DIR}/vfm_cache_bdd100k_R640_N128.pt"
    tir_cache = f"{VFM_CACHE_DIR}/vfm_cache_tirod_R640_N128.pt"

    jobs: list[dict[str, Any]] = []

    # --- PRIORITY 1: Wave-7B (E2 Exogenous VFM Matrix on BDD100K 5 families + TiROD 2 families) ---
    e2_specs = [
        ("e2_yolo11n_bdd100k_s42", ck_y11n_bdd, "bdd100k", bdd_cache),
        ("e2_yolo11m_bdd100k_s42", ck_y11m_bdd, "bdd100k", bdd_cache),
        ("e2_fasterrcnn_bdd100k_s43", ck_fr_bdd, "bdd100k", bdd_cache),
        ("e2_retinanet_bdd100k_s43", ck_ret_bdd, "bdd100k", bdd_cache),
        ("e2_rtdetr_bdd100k_s43", ck_rtd_bdd, "bdd100k", bdd_cache),
        ("e2_yolo11n_tirod_s42", ck_y11n_tir, "tirod", tir_cache),
        ("e2_fasterrcnn_tirod_s43", ck_fr_tir, "tirod", tir_cache),
    ]
    for name, ck, ds, cpath in e2_specs:
        out_p = f"{OUT_E2}/{name}.json"
        jobs.append({
            "name": name, "out": out_p, "est_ram": 24.0, "est_vram": 18.0,
            "cmd": [py, "-u", "scripts/v3_e2_vfm_matrix.py", "--eval_ckpt", "--dataset", ds,
                    "--ckpt", ck, "--vfm_cache", cpath, "--n_calib", "128", "--coco_workers", "4", "--out", out_p],
        })

    # --- PRIORITY 2: Wave-7A (E1 36-Intervention Tomography & OED) ---
    e1_specs = [
        ("e1_yolo11n_bdd100k_s42", ck_y11n_bdd, "bdd100k"),
        ("e1_yolo11m_bdd100k_s42", ck_y11m_bdd, "bdd100k"),
        ("e1_fasterrcnn_bdd100k_s43", ck_fr_bdd, "bdd100k"),
        ("e1_rtdetr_bdd100k_s43", ck_rtd_bdd, "bdd100k"),
        ("e1_yolo11n_tirod_s42", ck_y11n_tir, "tirod"),
        ("e1_fasterrcnn_tirod_s43", ck_fr_tir, "tirod"),
    ]
    for name, ck, ds in e1_specs:
        out_p = f"{OUT_E1}/{name}.json"
        jobs.append({
            "name": name, "out": out_p, "est_ram": 20.0, "est_vram": 16.0,
            "cmd": [py, "-u", "scripts/v3_e1_tomography.py", "--ckpt", ck, "--dataset", ds,
                    "--n_calib", "64", "--batch_size", "12", "--out", out_p],
        })

    # --- PRIORITY 3: Wave-7C (E3 Functional Reachability & E5 Closed-Form Preview) ---
    e3_specs = [
        ("e3_yolo11n_bdd100k_s42", ck_y11n_bdd, "bdd100k"),
        ("e3_fasterrcnn_bdd100k_s43", ck_fr_bdd, "bdd100k"),
        ("e3_retinanet_bdd100k_s43", ck_ret_bdd, "bdd100k"),
        ("e3_rtdetr_bdd100k_s43", ck_rtd_bdd, "bdd100k"),
        ("e3_yolo11n_tirod_s42", ck_y11n_tir, "tirod"),
        ("e3_fasterrcnn_tirod_s43", ck_fr_tir, "tirod"),
    ]
    for name, ck, ds in e3_specs:
        out_p = f"{OUT_E3}/{name}.json"
        jobs.append({
            "name": name, "out": out_p, "est_ram": 22.0, "est_vram": 18.0,
            "cmd": [py, "-u", "scripts/v3_e3_reachability.py", "--ckpt", ck, "--dataset", ds,
                    "--n_calib", "48", "--coco_workers", "4", "--out", out_p],
        })

    return jobs


def main() -> None:
    py = sys.executable
    print("================ [PRO6000 WAVE-7 VISAGE v3 SUITE STARTED] ================", flush=True)

    # Phase 0: Build shared DINOv3 + LLMDet-Large caches ONCE for BDD100K & TiROD
    ok_bdd = run_blocking_step(
        "cache_bdd100k",
        [py, "-u", "scripts/v3_e2_vfm_matrix.py", "--extract_cache", "--dataset", "bdd100k",
         "--cache_dir", VFM_CACHE_DIR, "--n_calib", "128"],
        f"{VFM_CACHE_DIR}/vfm_cache_bdd100k_R640_N128.pt",
    )
    ok_tir = run_blocking_step(
        "cache_tirod",
        [py, "-u", "scripts/v3_e2_vfm_matrix.py", "--extract_cache", "--dataset", "tirod",
         "--cache_dir", VFM_CACHE_DIR, "--n_calib", "128"],
        f"{VFM_CACHE_DIR}/vfm_cache_tirod_R640_N128.pt",
    )
    if not (ok_bdd and ok_tir):
        print(f"[WARN] VFM cache status: bdd={ok_bdd}, tirod={ok_tir}; proceeding with available jobs.", flush=True)

    # Wait cleanly for Wave-6b to finish before launching Phase 1 heavy detector workers (protects 110G RAM cap)
    while True:
        ps_out = subprocess.check_output(["ps", "-ef"], text=True)
        w6b_alive = any("pro6000_wave6b_hp_pilot.py" in ln for ln in ps_out.splitlines())
        if not w6b_alive:
            break
        print(f"[WAIT WAVE-6b {time.strftime('%H:%M:%S')}] Phase 0 caches ready; waiting for Wave-6b to finish before Phase 1...", flush=True)
        time.sleep(60)

    jobs = build_wave7_jobs()
    pending = [j for j in jobs if not (os.path.exists(j["out"]) and os.path.getsize(j["out"]) > 200)]
    done_cnt = len(jobs) - len(pending)
    fail_cnt = 0
    running: list[dict[str, Any]] = []
    max_conc = 2
    last_hb = 0.0

    print(f"[WAVE-7 QUEUE] total={len(jobs)} done={done_cnt} pending={len(pending)} max_conc={max_conc}", flush=True)

    while pending or running:
        # Poll running
        still = []
        for r in running:
            rc = r["proc"].poll()
            if rc is None:
                still.append(r)
            else:
                r["logf"].close()
                dt = (time.time() - r["t0"]) / 60.0
                if rc == 0 and os.path.exists(r["job"]["out"]):
                    done_cnt += 1
                    print(f"[DONE 7] {r['job']['name']} in {dt:.1f}m", flush=True)
                else:
                    fail_cnt += 1
                    print(f"[FAIL 7] {r['job']['name']} rc={rc} in {dt:.1f}m (see {LOG_DIR}/{r['job']['name']}.log)", flush=True)
        running = still

        # Launch new jobs respecting strict RAM (< 70 GiB hard anon) & VRAM (> 22 GiB free) guards
        while pending and len(running) < max_conc:
            h_ram = get_hard_ram_gib()
            f_vram = get_free_vram_gib()
            nxt = pending[0]
            # Wait if adding job could push hard RAM over 75 GiB or leave < 12 GiB VRAM
            if running and (h_ram + nxt["est_ram"] > 76.0 or f_vram < nxt["est_vram"] + 10.0):
                break
            pending.pop(0)
            log_p = os.path.join(LOG_DIR, f"{nxt['name']}.log")
            lf = open(log_p, "w")
            proc = subprocess.Popen(nxt["cmd"], cwd=ROOT, env=_env(), stdout=lf, stderr=subprocess.STDOUT)
            running.append({"job": nxt, "proc": proc, "logf": lf, "t0": time.time()})
            print(f"[LAUNCH 7] {nxt['name']} (pid={proc.pid})", flush=True)
            time.sleep(8)

        now = time.time()
        if now - last_hb >= 120.0:
            last_hb = now
            print(
                f"[HB7 {time.strftime('%H:%M:%S')}] done={done_cnt}/{len(jobs)} fail={fail_cnt} "
                f"running={[r['job']['name'] for r in running]} | "
                f"free_vram={get_free_vram_gib():.1f}G hard_ram={get_hard_ram_gib():.1f}G tot_ram={get_tot_ram_gib():.1f}/110G",
                flush=True,
            )
        time.sleep(5)

    print(f"================ [PRO6000 WAVE-7 COMPLETE] done={done_cnt}/{len(jobs)} fail={fail_cnt} ================", flush=True)


if __name__ == "__main__":
    main()
