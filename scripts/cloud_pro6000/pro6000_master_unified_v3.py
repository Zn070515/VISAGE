#!/usr/bin/env python
"""Unified PRO 6000 Master Scheduler v3 — Wave 4 Tail + Wave 5 VISAGE v2.5 (Decorr+ClsLoc+LoRA).

Adopts all currently running Wave 4 GPU jobs with zero interruption, skips redundant 2nd-seed
`ctta2_retinanet_bdd100k_s42`, and launches Wave 5 VISAGE v2.5:
  - Wave 5A (P0/P1 BDD100K Real-Domain Breakthrough, --real_only --n_calib 128):
      3-seed YOLO11n + 3-seed cloud YOLO11m + RT-DETR + Faster R-CNN + RetinaNet + FCOS (10 ckpts)
  - Wave 5B (P1 TiROD Cross-Architecture + Cloud 3-Seed YOLO11m, --n_calib 128):
      3-seed cloud YOLO11m + RT-DETR + Faster R-CNN + RetinaNet (6 ckpts)
  - Wave 5C (P2 Sample-Efficiency N_calib in {32, 64, 256} on Cloud YOLO11m BDD100K & TiROD):
      6 jobs (N=128 already covered by 5A/5B!)
Strict hardware guards preserved: VRAM <= 78 GiB / 95.6 GiB, Hard-RAM <= 76 GiB / 110 GiB.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass

ROOT = "/root/autodl-tmp/VISAGE"
OUT_ROOT = os.path.join(ROOT, "runs", "cross_family_pro6000")
CTTA_OUT = os.path.join(OUT_ROOT, "ctta_v2_ablations")
V25_OUT = os.path.join(OUT_ROOT, "visage_v25_decorr_lora")
LOG_DIR = os.path.join(OUT_ROOT, "logs")
PY = "/root/miniconda3/bin/python"

for d in (LOG_DIR, CTTA_OUT, V25_OUT):
    os.makedirs(d, exist_ok=True)

ENV = os.environ.copy()
ENV["PYTHONPATH"] = os.path.join(ROOT, "src")
ENV["OMP_NUM_THREADS"] = "1"
ENV["MKL_NUM_THREADS"] = "1"
ENV["OPENBLAS_NUM_THREADS"] = "1"
ENV["PYTHONIOENCODING"] = "utf-8"
ENV["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

MAX_VRAM_RESERVE_GB = 78.0
MAX_RAM_RESERVE_GB = 76.0
MIN_FREE_VRAM_GB = 8.0
MAX_LIVE_HARD_RAM_GB = 86.0


def get_free_vram_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        return float(out) / 1024.0
    except Exception:
        return 0.0


def get_cgroup_ram_gb() -> tuple[float, float, float]:
    cur = 0.0
    anon = shmem = slab = 0.0
    try:
        with open("/sys/fs/cgroup/memory.current") as f:
            cur = int(f.read().strip()) / (1024 ** 3)
        with open("/sys/fs/cgroup/memory.stat") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2:
                    if parts[0] == "anon":
                        anon = int(parts[1]) / (1024 ** 3)
                    elif parts[0] == "shmem":
                        shmem = int(parts[1]) / (1024 ** 3)
                    elif parts[0] == "slab":
                        slab = int(parts[1]) / (1024 ** 3)
    except Exception:
        pass
    return cur, anon + shmem + slab, 110.0


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            st = f.read().split()[2]
        return st != "Z"
    except Exception:
        return False


def find_live_root_pid(match_keys: list[str]) -> int | None:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,ppid,args"], text=True, timeout=5)
    except Exception:
        return None
    matched = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
        if pid == os.getpid():
            continue
        if all(k in cmd for k in match_keys):
            matched.append((pid, ppid))
    if not matched:
        return None
    pids = {p for p, _ in matched}
    roots = [p for p, pp in matched if pp not in pids]
    return min(roots) if roots else min(pids)


@dataclass
class Job:
    name: str
    wave: int
    dataset: str
    kind: str
    priority: int
    vram_gb: float
    ram_gb: float
    out_marker: str
    cmd: list[str]
    match_keys: list[str]
    needs_ckpt: str | None = None
    status: str = "pending"
    proc: subprocess.Popen | None = None
    adopted_pid: int | None = None
    log_fh: object | None = None
    start_t: float = 0.0
    retries: int = 0

    def is_ready(self) -> bool:
        if self.needs_ckpt and not os.path.exists(self.needs_ckpt):
            return False
        return True


def build_all_jobs() -> list[Job]:
    jobs: list[Job] = []

    # 1. Adopt the 3 finishing Wave 4 BDD100K jobs (skip redundant retinanet_bdd100k_s42!)
    w4_finish = [
        ("fasterrcnn_bdd100k_s43", os.path.join(OUT_ROOT, "fasterrcnn_bdd100k_s43/best.pt")),
        ("retinanet_bdd100k_s43",  os.path.join(OUT_ROOT, "retinanet_bdd100k_s43/best.pt")),
        ("fcos_bdd100k_s42",       os.path.join(OUT_ROOT, "fcos_bdd100k_s42/best.pt")),
    ]
    for idx, (tag, ck) in enumerate(w4_finish):
        out_j = os.path.join(CTTA_OUT, f"ctta_v2_{tag}.json")
        jobs.append(Job(
            name=f"ctta2_{tag}", wave=4, dataset="bdd100k", kind="ctta_v2", priority=100 - idx,
            vram_gb=12.0, ram_gb=25.0, out_marker=out_j, needs_ckpt=ck,
            match_keys=["eval_ctta_v2_ablation.py", out_j],
            cmd=[PY, "-u", "scripts/eval_ctta_v2_ablation.py", "--ckpt", ck, "--dataset", "bdd100k",
                 "--eval_batch_size", "64", "--coco_workers", "8", "--out", out_j],
        ))

    # 2. WAVE 5A: BDD100K Real-Domain Breakthrough (3-seed YOLO11n + 3-seed cloud YOLO11m + 4 Non-YOLO)
    w5a_bdd = [
        ("yolo11m_bdd100k_s42",    os.path.join(OUT_ROOT, "yolo11m_bdd100k_s42/best.pt")),
        ("yolo11m_bdd100k_s43",    os.path.join(OUT_ROOT, "yolo11m_bdd100k_s43/best.pt")),
        ("yolo11m_bdd100k_s44",    os.path.join(OUT_ROOT, "yolo11m_bdd100k_s44/best.pt")),
        ("rtdetr_bdd100k_s43",     os.path.join(OUT_ROOT, "rtdetr_bdd100k_s43/best.pt")),
        ("yolo11n_bdd100k_s42",    os.path.join(ROOT, "runs/p2_bdd100k_r640/pre640_none_s42/best.pt")),
        ("yolo11n_bdd100k_s43",    os.path.join(ROOT, "runs/p2_bdd100k_r640/pre640_none_s43/best.pt")),
        ("yolo11n_bdd100k_s44",    os.path.join(ROOT, "runs/p2_bdd100k_r640/pre640_none_s44/best.pt")),
        ("fasterrcnn_bdd100k_s43", os.path.join(OUT_ROOT, "fasterrcnn_bdd100k_s43/best.pt")),
        ("retinanet_bdd100k_s43",  os.path.join(OUT_ROOT, "retinanet_bdd100k_s43/best.pt")),
        ("fcos_bdd100k_s42",       os.path.join(OUT_ROOT, "fcos_bdd100k_s42/best.pt")),
    ]
    for idx, (tag, ck) in enumerate(w5a_bdd):
        out_j = os.path.join(V25_OUT, f"v25_real_n128_{tag}.json")
        jobs.append(Job(
            name=f"v25_{tag}", wave=5, dataset="bdd100k", kind="v25", priority=90 - idx,
            vram_gb=12.0, ram_gb=22.0, out_marker=out_j, needs_ckpt=ck,
            match_keys=["eval_visage_v25_decorr_lora.py", out_j],
            cmd=[PY, "-u", "scripts/eval_visage_v25_decorr_lora.py", "--ckpt", ck, "--dataset", "bdd100k",
                 "--n_calib", "128", "--real_only", "--eval_batch_size", "64", "--coco_workers", "4", "--out", out_j],
        ))

    # 3. WAVE 5B: TiROD Cross-Architecture + Cloud 3-Seed YOLO11m (ALL 6 domains, N=128)
    w5b_tirod = [
        ("yolo11m_tirod_s42",    os.path.join(OUT_ROOT, "yolo11m_tirod_s42/best.pt")),
        ("yolo11m_tirod_s43",    os.path.join(OUT_ROOT, "yolo11m_tirod_s43/best.pt")),
        ("yolo11m_tirod_s44",    os.path.join(OUT_ROOT, "yolo11m_tirod_s44/best.pt")),
        ("rtdetr_tirod_s43",     os.path.join(OUT_ROOT, "rtdetr_tirod_s43/best.pt")),
        ("fasterrcnn_tirod_s43", os.path.join(OUT_ROOT, "fasterrcnn_tirod_s43/best.pt")),
        ("retinanet_tirod_s43",  os.path.join(OUT_ROOT, "retinanet_tirod_s43/best.pt")),
    ]
    for idx, (tag, ck) in enumerate(w5b_tirod):
        out_j = os.path.join(V25_OUT, f"v25_all_n128_{tag}.json")
        jobs.append(Job(
            name=f"v25_{tag}", wave=5, dataset="tirod", kind="v25", priority=78 - idx,
            vram_gb=12.0, ram_gb=13.0, out_marker=out_j, needs_ckpt=ck,
            match_keys=["eval_visage_v25_decorr_lora.py", out_j],
            cmd=[PY, "-u", "scripts/eval_visage_v25_decorr_lora.py", "--ckpt", ck, "--dataset", "tirod",
                 "--n_calib", "128", "--eval_batch_size", "64", "--coco_workers", "4", "--out", out_j],
        ))

    # 4. WAVE 5C: Sample Efficiency N_calib in {32, 64, 256} on Cloud YOLO11m (BDD100K Real & TiROD)
    w5c_ncal = [
        ("yolo11m_bdd100k_s42", "bdd100k", os.path.join(OUT_ROOT, "yolo11m_bdd100k_s42/best.pt"), 32,  True),
        ("yolo11m_bdd100k_s42", "bdd100k", os.path.join(OUT_ROOT, "yolo11m_bdd100k_s42/best.pt"), 64,  True),
        ("yolo11m_bdd100k_s42", "bdd100k", os.path.join(OUT_ROOT, "yolo11m_bdd100k_s42/best.pt"), 256, True),
        ("yolo11m_tirod_s42",   "tirod",   os.path.join(OUT_ROOT, "yolo11m_tirod_s42/best.pt"),   32,  False),
        ("yolo11m_tirod_s42",   "tirod",   os.path.join(OUT_ROOT, "yolo11m_tirod_s42/best.pt"),   64,  False),
        ("yolo11m_tirod_s42",   "tirod",   os.path.join(OUT_ROOT, "yolo11m_tirod_s42/best.pt"),   256, False),
    ]
    for idx, (tag, ds, ck, nc_v, r_only) in enumerate(w5c_ncal):
        out_j = os.path.join(V25_OUT, f"v25_{'real' if r_only else 'all'}_n{nc_v}_{tag}.json")
        cmd = [PY, "-u", "scripts/eval_visage_v25_decorr_lora.py", "--ckpt", ck, "--dataset", ds,
               "--n_calib", str(nc_v), "--eval_batch_size", "64", "--coco_workers", "4", "--out", out_j]
        if r_only:
            cmd.append("--real_only")
        jobs.append(Job(
            name=f"v25_n{nc_v}_{tag}", wave=5, dataset=ds, kind="v25", priority=65 - idx,
            vram_gb=12.0, ram_gb=(24.0 if ds == "bdd100k" else 13.0), out_marker=out_j, needs_ckpt=ck,
            match_keys=["eval_visage_v25_decorr_lora.py", out_j], cmd=cmd,
        ))
    return jobs


def main() -> None:
    t0 = time.time()
    print(f"================ [PRO6000 VISAGE v2.5 MASTER v3] STARTED {time.strftime('%Y-%m-%d %H:%M:%S')} ================", flush=True)
    jobs = build_all_jobs()

    for j in jobs:
        if os.path.exists(j.out_marker):
            j.status = "done"
            print(f"  [skip_done] {j.name}", flush=True)
            continue
        live_pid = find_live_root_pid(j.match_keys)
        if live_pid is not None:
            j.status = "running"
            j.adopted_pid = live_pid
            j.start_t = time.time()
            print(f"  [ADOPTED] {j.name} (pid={live_pid}) | vram={j.vram_gb:.0f}G ram={j.ram_gb:.0f}G", flush=True)

    last_hb = 0.0
    while True:
        for j in jobs:
            if j.status != "running":
                continue
            done_now = False
            rc = 0
            if j.proc is not None:
                ret = j.proc.poll()
                if ret is not None:
                    done_now = True
                    rc = int(ret)
                    try:
                        if j.log_fh:
                            j.log_fh.close()
                    except Exception:
                        pass
            elif j.adopted_pid is not None:
                if not pid_alive(j.adopted_pid):
                    done_now = True
                    rc = 0 if os.path.exists(j.out_marker) else 1
            if done_now:
                dt = time.time() - j.start_t
                if rc == 0 and os.path.exists(j.out_marker):
                    j.status = "done"
                    print(f"[DONE W{j.wave}] {j.name} in {dt/60:.1f}m", flush=True)
                elif j.retries < 1:
                    j.retries += 1
                    j.status = "pending"
                    j.proc = None
                    j.adopted_pid = None
                    print(f"[RETRY W{j.wave}] {j.name} rc={rc} after {dt:.0f}s (attempt {j.retries})", flush=True)
                else:
                    j.status = "failed"
                    print(f"[FAIL W{j.wave}] {j.name} rc={rc} after {dt:.0f}s", flush=True)

        running = [j for j in jobs if j.status == "running"]
        pending = [j for j in jobs if j.status == "pending"]
        if not running and not pending:
            break

        res_vram = sum(j.vram_gb for j in running)
        res_ram = sum(j.ram_gb for j in running)
        free_vram = get_free_vram_gb()
        tot_ram, hard_ram, max_ram = get_cgroup_ram_gb()

        cand = [j for j in pending if j.is_ready()]
        cand.sort(key=lambda x: (-x.priority, x.wave))
        for j in cand:
            if len(running) >= 4:
                break
            if res_vram + j.vram_gb > MAX_VRAM_RESERVE_GB:
                continue
            if res_ram + j.ram_gb > MAX_RAM_RESERVE_GB:
                continue
            if free_vram < j.vram_gb + MIN_FREE_VRAM_GB:
                continue
            if hard_ram + j.ram_gb > MAX_LIVE_HARD_RAM_GB:
                continue
            log_path = os.path.join(LOG_DIR, f"{j.name}.log")
            fh = open(log_path, "a", encoding="utf-8")
            fh.write(f"\n=== START {j.name} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\nCMD: {' '.join(j.cmd)}\n")
            fh.flush()
            j.proc = subprocess.Popen(j.cmd, cwd=ROOT, env=ENV, stdout=fh, stderr=subprocess.STDOUT)
            j.log_fh = fh
            j.status = "running"
            j.start_t = time.time()
            running.append(j)
            res_vram += j.vram_gb
            res_ram += j.ram_gb
            free_vram -= j.vram_gb
            hard_ram += j.ram_gb
            print(
                f"[LAUNCH W{j.wave}] {j.name} (pid={j.proc.pid}) | "
                f"res_vram={res_vram:.0f}/{MAX_VRAM_RESERVE_GB:.0f}G res_ram={res_ram:.0f}/{MAX_RAM_RESERVE_GB:.0f}G",
                flush=True,
            )
            time.sleep(4.0)

        now = time.time()
        if now - last_hb >= 120.0:
            n_done = sum(1 for j in jobs if j.status == "done")
            n_fail = sum(1 for j in jobs if j.status == "failed")
            tot_r, hard_r, max_r = get_cgroup_ram_gb()
            fv = get_free_vram_gb()
            rnames = [j.name for j in running]
            print(
                f"[HB {time.strftime('%H:%M:%S')}] done={n_done}/{len(jobs)} fail={n_fail} "
                f"running={rnames} | free_vram={fv:.1f}G hard_ram={hard_r:.1f}G tot_ram={tot_r:.1f}/{max_r:.0f}G",
                flush=True,
            )
            last_hb = now
        time.sleep(10.0)

    n_done = sum(1 for j in jobs if j.status == "done")
    n_fail = sum(1 for j in jobs if j.status == "failed")
    print(f"================ [PRO6000 VISAGE v2.5 MASTER v3 FINISHED] done={n_done}/{len(jobs)} fail={n_fail} wall={(time.time()-t0)/3600:.2f}h ================", flush=True)


if __name__ == "__main__":
    main()
