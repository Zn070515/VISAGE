#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PRO 6000 Wave-6 Unified Orchestrator:
  - Priority 100 (Track 1): P0 Audit Verification (Sec 7.1 resolution + Sec 5.4/7.2/7.4/7.5 step control)
  - Priority  90 (Track 2): P1-A 4-Layer True-MS + Tile Oracle + Same-Bank GLSE + Dual-Channel Rescue Diag
  - Priority  80 (Track 3): P1-B VISAGE v2.6 Dual-Channel True-MS + Gated-GLSE + Strict-Budget Student Pilot
  - Priority  70 (Track 0): Migrated Local RTX 4090 Stage C (6 BDD100K v2.5 jobs; auto-waits for upload completion)

Strict PRO 6000 Guards: 97.9 GiB VRAM (cap 76G), 110 GiB cgroup v2 RAM (cap 74G), max 4 concurrent (<=3 BDD100K).
"""
from __future__ import annotations

import os
import subprocess
import time
import zipfile
from dataclasses import dataclass

ROOT = "/root/autodl-tmp/VISAGE"
PY = "/root/miniconda3/bin/python"
OUT_ROOT = os.path.join(ROOT, "runs", "cross_family_pro6000")
P0_OUT = os.path.join(OUT_ROOT, "p0_audit_v26")
DIAG_OUT = os.path.join(OUT_ROOT, "diag_v26_multiscale")
V26_OUT = os.path.join(OUT_ROOT, "visage_v26_pilot")
V25_OUT = os.path.join(OUT_ROOT, "visage_v25_decorr_lora")
LOG_DIR = "/root/autodl-tmp/wave6_logs"
for d in (P0_OUT, DIAG_OUT, V26_OUT, V25_OUT, LOG_DIR):
    os.makedirs(d, exist_ok=True)

MAX_RES_VRAM_GB = 76
MAX_RES_RAM_GB = 74
MAX_CONCURRENT = 4
MAX_BDD_CONCURRENT = 3


@dataclass
class Job:
    name: str
    track: str
    dataset: str
    priority: int
    vram_gb: int
    ram_gb: int
    ckpts: list[str]
    out_json: str
    cmd: list[str]


def _free_vram_gb() -> float:
    try:
        o = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
        ).strip()
        return float(o.splitlines()[0]) / 1024.0
    except Exception:
        return 0.0


def _cgroup_ram_gb() -> tuple[float, float]:
    try:
        cur = int(open("/sys/fs/cgroup/memory.current").read().strip())
        stat = dict(line.split()[:2] for line in open("/sys/fs/cgroup/memory.stat") if len(line.split()) >= 2)
        file_b = int(stat.get("file", 0))
        hard = max(0, cur - file_b) / (1024 ** 3)
        tot = cur / (1024 ** 3)
        return hard, tot
    except Exception:
        return 0.0, 0.0


def _ckpts_ready(ckpts: list[str], size_cache: dict[str, tuple[int, float]]) -> bool:
    """Verify every required checkpoint exists, is >=15MB, size stable >=12s, and valid PyTorch zip."""
    now = time.time()
    for p in ckpts:
        full = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.exists(full):
            return False
        sz = os.path.getsize(full)
        if sz < 4_000_000:
            return False
        prev = size_cache.get(full)
        if prev is None or prev[0] != sz:
            size_cache[full] = (sz, now)
            return False
        if (now - prev[1]) < 12.0:
            return False
        if not zipfile.is_zipfile(full):
            return False
    return True


def build_jobs() -> list[Job]:
    jobs: list[Job] = []

    # --- Track 1: P0 Audit Verification (Priority 100) ---
    res_cks = [
        "runs/p2_bdd100k_r640/pre640_none_s42/best.pt",
        "runs/cross_family_pro6000/yolo11m_bdd100k_s42/best.pt",
        "runs/cross_family_pro6000/rtdetr_bdd100k_s43/best.pt",
        "runs/cross_family_pro6000/fasterrcnn_bdd100k_s43/best.pt",
        "runs/cross_family_pro6000/retinanet_bdd100k_s43/best.pt",
        "runs/cross_family_pro6000/fcos_bdd100k_s42/best.pt",
    ]
    out_p0_res = os.path.join(P0_OUT, "p0_res_audit_bdd100k.json")
    jobs.append(Job(
        name="p0_res_audit_bdd100k", track="P0", dataset="bdd100k", priority=105,
        vram_gb=18, ram_gb=18, ckpts=res_cks, out_json=out_p0_res,
        cmd=[PY, "-u", "scripts/audit_p0_res_and_step_control.py", "--mode", "resolution",
             "--dataset", "bdd100k", "--n_eval_imgs", "256", "--out", out_p0_res, "--ckpts", *res_cks],
    ))

    step_specs = [
        ("p0_step_yolo11m_bdd100k_s42",   "bdd100k", "runs/cross_family_pro6000/yolo11m_bdd100k_s42/best.pt",   128, True,  14, 20),
        ("p0_step_yolo11n_tirod_s42",     "tirod",   "runs/p2_tirod_sanity_v3/pre640_ep20/best.pt",             128, True,  12, 14),
        ("p0_step_yolo11m_tirod_s42",     "tirod",   "runs/cross_family_pro6000/yolo11m_tirod_s42/best.pt",     128, True,  14, 14),
        ("p0_step_fasterrcnn_tirod_s43",  "tirod",   "runs/cross_family_pro6000/fasterrcnn_tirod_s43/best.pt",  128, True,  16, 16),
    ]
    for i, (nm, ds, ck, nc, ro, vg, rg) in enumerate(step_specs):
        oj = os.path.join(P0_OUT, f"{nm}.json")
        cmd = [PY, "-u", "scripts/audit_p0_res_and_step_control.py", "--mode", "step_control",
               "--dataset", ds, "--n_calib", str(nc), "--coco_workers", "4", "--out", oj, "--ckpts", ck]
        if ro:
            cmd.append("--real_only")
        jobs.append(Job(nm, "P0", ds, 104 - i, vg, rg, [ck], oj, cmd))

    # --- Track 2: P1-A 4-Layer Oracle + Same-Bank GLSE + Dual-Channel Rescue Diag (Priority 90) ---
    diag_specs = [
        ("diag_v26_yolo11n_bdd100k_s42",    "bdd100k", "runs/p2_bdd100k_r640/pre640_none_s42/best.pt",            14, 18),
        ("diag_v26_yolo11m_bdd100k_s42",    "bdd100k", "runs/cross_family_pro6000/yolo11m_bdd100k_s42/best.pt",   16, 18),
        ("diag_v26_fasterrcnn_bdd100k_s43", "bdd100k", "runs/cross_family_pro6000/fasterrcnn_bdd100k_s43/best.pt",20, 18),
        ("diag_v26_rtdetr_bdd100k_s43",     "bdd100k", "runs/cross_family_pro6000/rtdetr_bdd100k_s43/best.pt",    20, 18),
        ("diag_v26_fcos_bdd100k_s42",       "bdd100k", "runs/cross_family_pro6000/fcos_bdd100k_s42/best.pt",      18, 18),
        ("diag_v26_yolo11n_tirod_s42",      "tirod",   "runs/p2_tirod_sanity_v3/pre640_ep20/best.pt",             12, 14),
        ("diag_v26_fasterrcnn_tirod_s43",   "tirod",   "runs/cross_family_pro6000/fasterrcnn_tirod_s43/best.pt",  18, 16),
    ]
    for i, (nm, ds, ck, vg, rg) in enumerate(diag_specs):
        oj = os.path.join(DIAG_OUT, f"{nm}.json")
        cmd = [PY, "-u", "scripts/diag_v26_multiscale_and_dualchan.py",
               "--ckpt", ck, "--dataset", ds, "--n_eval_imgs", "256", "--real_only", "--out", oj]
        jobs.append(Job(nm, "P1A", ds, 95 - i, vg, rg, [ck], oj, cmd))

    # --- Track 3: P1-B VISAGE v2.6 Dual-Channel True-MS + Gated-GLSE + Strict-Budget Pilot (Priority 80) ---
    pilot_specs = [
        ("v26_pilot_yolo11n_bdd100k_s42",    "bdd100k", "runs/p2_bdd100k_r640/pre640_none_s42/best.pt",            128, 16, 22),
        ("v26_pilot_yolo11m_bdd100k_s42",    "bdd100k", "runs/cross_family_pro6000/yolo11m_bdd100k_s42/best.pt",   128, 18, 22),
        ("v26_pilot_fasterrcnn_bdd100k_s43", "bdd100k", "runs/cross_family_pro6000/fasterrcnn_bdd100k_s43/best.pt",128, 22, 22),
        ("v26_pilot_rtdetr_bdd100k_s43",     "bdd100k", "runs/cross_family_pro6000/rtdetr_bdd100k_s43/best.pt",    128, 22, 22),
        ("v26_pilot_fcos_bdd100k_s42",       "bdd100k", "runs/cross_family_pro6000/fcos_bdd100k_s42/best.pt",      128, 20, 22),
        ("v26_pilot_yolo11n_tirod_s42",      "tirod",   "runs/p2_tirod_sanity_v3/pre640_ep20/best.pt",             128, 14, 16),
        ("v26_pilot_yolo11m_tirod_s42",      "tirod",   "runs/cross_family_pro6000/yolo11m_tirod_s42/best.pt",     128, 16, 16),
        ("v26_pilot_fasterrcnn_tirod_s43",   "tirod",   "runs/cross_family_pro6000/fasterrcnn_tirod_s43/best.pt",  128, 20, 18),
    ]
    for i, (nm, ds, ck, nc, vg, rg) in enumerate(pilot_specs):
        oj = os.path.join(V26_OUT, f"{nm}.json")
        cmd = [PY, "-u", "scripts/eval_visage_v26_dualchan_pilot.py",
               "--ckpt", ck, "--dataset", ds, "--n_calib", str(nc), "--real_only",
               "--coco_workers", "4", "--out", oj]
        jobs.append(Job(nm, "P1B", ds, 85 - i, vg, rg, [ck], oj, cmd))

    # --- Track 0: Migrated Local RTX 4090 Stage C (6 BDD100K v2.5 jobs, Priority 70) ---
    stage_c = [
        ("v25_real_n128_rtdetr_bdd100k_s42",     "runs/cross_family_pro6000/rtdetr_bdd100k_s42/best.pt",     128, 18, 22),
        ("v25_real_n128_rtdetr_bdd100k_s44",     "runs/cross_family_pro6000/rtdetr_bdd100k_s44/best.pt",     128, 18, 22),
        ("v25_real_n256_yolo11n_bdd100k_s43",    "runs/p2_bdd100k_r640/pre640_none_s43/best.pt",             256, 16, 22),
        ("v25_real_n256_yolo11n_bdd100k_s44",    "runs/p2_bdd100k_r640/pre640_none_s44/best.pt",             256, 16, 22),
        ("v25_real_n128_fasterrcnn_bdd100k_s42", "runs/cross_family_pro6000/fasterrcnn_bdd100k_s42/best.pt", 128, 20, 22),
        ("v25_real_n128_retinanet_bdd100k_s42",  "runs/cross_family_pro6000/retinanet_bdd100k_s42/best.pt",  128, 20, 22),
    ]
    for i, (nm, ck, nc, vg, rg) in enumerate(stage_c):
        oj = os.path.join(V25_OUT, f"{nm}.json")
        cmd = [PY, "-u", "scripts/eval_visage_v25_decorr_lora.py",
               "--ckpt", ck, "--dataset", "bdd100k", "--n_calib", str(nc), "--real_only",
               "--eval_batch_size", "32", "--coco_workers", "4", "--out", oj]
        jobs.append(Job(nm, "STGC", "bdd100k", 75 - i, vg, rg, [ck], oj, cmd))

    return sorted(jobs, key=lambda j: -j.priority)


def main() -> None:
    t_start = time.time()
    jobs = build_jobs()
    pending = [j for j in jobs if not os.path.exists(j.out_json)]
    done_n = len(jobs) - len(pending)
    fail_n = 0
    running: dict[str, tuple[Job, subprocess.Popen, object, float]] = {}
    size_cache: dict[str, tuple[int, float]] = {}
    last_hb = 0.0

    print(f"================ [PRO6000 WAVE-6 V2.6 + STAGE-C STARTED] total={len(jobs)} skip_done={done_n} pending={len(pending)} ================", flush=True)

    while pending or running:
        # 1) Reap finished
        for nm in list(running.keys()):
            j, proc, fh, t0 = running[nm]
            rc = proc.poll()
            if rc is not None:
                fh.close()
                dt_m = (time.time() - t0) / 60.0
                ok = (rc == 0 and os.path.exists(j.out_json))
                if ok:
                    done_n += 1
                    print(f"[DONE {j.track}] {nm} in {dt_m:.1f}m", flush=True)
                else:
                    fail_n += 1
                    print(f"[FAIL {j.track} rc={rc}] {nm} in {dt_m:.1f}m (see {LOG_DIR}/{nm}.log)", flush=True)
                del running[nm]

        # 2) Launch ready jobs respecting strict VRAM + RAM + BDD concurrency caps
        res_v = sum(v[0].vram_gb for v in running.values())
        res_r = sum(v[0].ram_gb for v in running.values())
        n_bdd = sum(1 for v in running.values() if v[0].dataset == "bdd100k")
        free_v = _free_vram_gb()
        hard_r, _ = _cgroup_ram_gb()

        launched_any = False
        for j in list(pending):
            if len(running) >= MAX_CONCURRENT:
                break
            if j.dataset == "bdd100k" and n_bdd >= MAX_BDD_CONCURRENT:
                continue
            if (res_v + j.vram_gb) > MAX_RES_VRAM_GB or (res_r + j.ram_gb) > MAX_RES_RAM_GB:
                continue
            if free_v < (j.vram_gb + 4.0) or (hard_r + j.ram_gb) > 96.0:
                continue
            if not _ckpts_ready(j.ckpts, size_cache):
                continue
            log_p = os.path.join(LOG_DIR, f"{j.name}.log")
            fh = open(log_p, "w", encoding="utf-8")
            proc = subprocess.Popen(j.cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
            running[j.name] = (j, proc, fh, time.time())
            pending.remove(j)
            res_v += j.vram_gb
            res_r += j.ram_gb
            if j.dataset == "bdd100k":
                n_bdd += 1
            free_v -= j.vram_gb
            launched_any = True
            print(f"[LAUNCH {j.track}] {j.name} (pid={proc.pid}) | res_vram={res_v}/{MAX_RES_VRAM_GB}G res_ram={res_r}/{MAX_RES_RAM_GB}G", flush=True)

        # 3) Periodic heartbeat every 120s
        now = time.time()
        if (now - last_hb) >= 120.0:
            fv = _free_vram_gb()
            hr, tr = _cgroup_ram_gb()
            rnames = [k for k in running.keys()]
            ts = time.strftime("%H:%M:%S")
            print(f"[HB {ts}] done={done_n}/{len(jobs)} fail={fail_n} pend={len(pending)} running={rnames} | free_vram={fv:.1f}G hard_ram={hr:.1f}G tot_ram={tr:.1f}/110G", flush=True)
            last_hb = now

        if not launched_any:
            time.sleep(4.0)

    wall_h = (time.time() - t_start) / 3600.0
    print(f"================ [PRO6000 WAVE-6 V2.6 + STAGE-C FINISHED] done={done_n}/{len(jobs)} fail={fail_n} wall={wall_h:.2f}h ================", flush=True)


if __name__ == "__main__":
    main()
