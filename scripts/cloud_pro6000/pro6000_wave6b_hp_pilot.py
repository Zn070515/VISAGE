#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PRO 6000 Wave-6b Orchestrator: 8-Model High-Precision VISAGE v2.6b Pilot (~30-40 min total!)."""
from __future__ import annotations

import os
import subprocess
import time

ROOT = "/root/autodl-tmp/VISAGE"
PY = "/root/miniconda3/bin/python"
OUT_DIR = os.path.join(ROOT, "runs", "cross_family_pro6000", "visage_v26b_hp_pilot")
LOG_DIR = "/root/autodl-tmp/wave6b_logs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

JOBS = [
    # BDD100K ALL 6 detector models (YOLO11n, YOLO11m, RetinaNet, Faster R-CNN, RT-DETR, FCOS) + TiROD 2 controls
    ("v26b_yolo11n_bdd100k_s42",    "bdd100k", "runs/p2_bdd100k_r640/pre640_none_s42/best.pt",            128, 16, 18),
    ("v26b_yolo11m_bdd100k_s42",    "bdd100k", "runs/cross_family_pro6000/yolo11m_bdd100k_s42/best.pt",   128, 18, 18),
    ("v26b_yolo11n_tirod_s42",      "tirod",   "runs/p2_tirod_sanity_v3/pre640_ep20/best.pt",             128, 14, 14),
    ("v26b_retinanet_bdd100k_s43",  "bdd100k", "runs/cross_family_pro6000/retinanet_bdd100k_s43/best.pt", 128, 20, 20),
    ("v26b_fasterrcnn_bdd100k_s43", "bdd100k", "runs/cross_family_pro6000/fasterrcnn_bdd100k_s43/best.pt",128, 20, 20),
    ("v26b_rtdetr_bdd100k_s43",     "bdd100k", "runs/cross_family_pro6000/rtdetr_bdd100k_s43/best.pt",    128, 20, 20),
    ("v26b_fcos_bdd100k_s42",       "bdd100k", "runs/cross_family_pro6000/fcos_bdd100k_s42/best.pt",      128, 18, 20),
    ("v26b_fasterrcnn_tirod_s43",   "tirod",   "runs/cross_family_pro6000/fasterrcnn_tirod_s43/best.pt",  128, 18, 16),
]


def _free_vram_gb() -> float:
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip()
        return float(o.splitlines()[0]) / 1024.0
    except Exception:
        return 0.0


def _cgroup_ram_gb() -> tuple[float, float]:
    try:
        cur = int(open("/sys/fs/cgroup/memory.current").read().strip())
        stat = dict(line.split()[:2] for line in open("/sys/fs/cgroup/memory.stat") if len(line.split()) >= 2)
        hard = max(0, cur - int(stat.get("file", 0))) / (1024 ** 3)
        return hard, cur / (1024 ** 3)
    except Exception:
        return 0.0, 0.0


def main() -> None:
    t_all = time.time()
    pending = [j for j in JOBS if not os.path.exists(os.path.join(OUT_DIR, f"{j[0]}.json"))]
    done_n = len(JOBS) - len(pending)
    fail_n = 0
    running: dict[str, tuple[tuple, subprocess.Popen, object, float]] = {}
    last_hb = 0.0
    print(f"================ [PRO6000 WAVE-6b HP PILOT STARTED] total={len(JOBS)} pending={len(pending)} ================", flush=True)

    while pending or running:
        for nm in list(running.keys()):
            j, proc, fh, t0 = running[nm]
            rc = proc.poll()
            if rc is not None:
                fh.close()
                dt_m = (time.time() - t0) / 60.0
                oj = os.path.join(OUT_DIR, f"{nm}.json")
                if rc == 0 and os.path.exists(oj):
                    done_n += 1
                    print(f"[DONE 6b] {nm} in {dt_m:.1f}m", flush=True)
                else:
                    fail_n += 1
                    print(f"[FAIL 6b rc={rc}] {nm} in {dt_m:.1f}m", flush=True)
                del running[nm]

        fv = _free_vram_gb()
        hr, tr = _cgroup_ram_gb()
        n_bdd = sum(1 for v in running.values() if v[0][1] == "bdd100k")
        launched = False
        for j in list(pending):
            nm, ds, ck, nc, vg, rg = j
            if len(running) >= 3:
                break
            if ds == "bdd100k" and n_bdd >= 2:
                continue
            if fv < (vg + 6.0) or (hr + rg) > 84.0:
                continue
            oj = os.path.join(OUT_DIR, f"{nm}.json")
            cmd = [
                PY, "-u", "scripts/eval_visage_v26b_hp_pilot.py",
                "--ckpt", ck, "--dataset", ds, "--n_calib", str(nc),
                "--real_only", "--coco_workers", "4", "--out", oj,
            ]
            fh = open(os.path.join(LOG_DIR, f"{nm}.log"), "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
            running[nm] = (j, proc, fh, time.time())
            pending.remove(j)
            fv -= vg
            hr += rg
            if ds == "bdd100k":
                n_bdd += 1
            launched = True
            print(f"[LAUNCH 6b] {nm} (pid={proc.pid})", flush=True)

        now = time.time()
        if (now - last_hb) >= 120.0:
            fv2 = _free_vram_gb()
            hr2, tr2 = _cgroup_ram_gb()
            print(f"[HB6b {time.strftime('%H:%M:%S')}] done={done_n}/{len(JOBS)} fail={fail_n} running={list(running.keys())} | free_vram={fv2:.1f}G hard_ram={hr2:.1f}G tot_ram={tr2:.1f}/110G", flush=True)
            last_hb = now
        if not launched:
            time.sleep(4.0)

    print(f"================ [PRO6000 WAVE-6b HP PILOT FINISHED] done={done_n}/{len(JOBS)} fail={fail_n} wall={(time.time()-t_all)/60:.1f}m ================", flush=True)


if __name__ == "__main__":
    main()
