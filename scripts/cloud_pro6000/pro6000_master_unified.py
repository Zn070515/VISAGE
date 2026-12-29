#!/usr/bin/env python
"""Unified Overnight Master Scheduler v2 — Audit-Aligned Vertical P0/P1 Edition for PRO 6000.

Calibrated from LIVE PRO 6000 measurements (97.9 GiB VRAM, 110.0 GiB cgroup v2 RAM, 50 GB disk):
  - Wave 1 (Finish in-progress): Complete TiROD/BDD100K s43 (FasterRCNN, RetinaNet, RT-DETR) + s42 supps.
  - Wave 2 (P0 Audit Fix #1)   : Fair Sequential/Online AdaBN & MixNorm control (`eval_seq_adabn_control.py`)
                                 across ALL 5 BN families on TiROD & BDD100K (zero retraining).
  - Wave 3 (P0+P1 C-TTA v2)    : Full 9-method C-TTA v1/v2 vertical ablation (`eval_ctta_v2_ablation.py`:
                                 no_anchor, single_state_pl, v1_keep, v1_a025, v2_traj_w, v2_traj_ign,
                                 v2_auto_init vs bn_a025 & tent_n64) on 3-seed YOLO11n + 3-seed cloud
                                 high-perf YOLO11m across TiROD & BDD100K (12 checkpoints, zero retraining).
  - Wave 4 (P1 Cross-Family)   : Full 9-method C-TTA v1/v2 across ALL non-YOLO architectures
                                 (Faster R-CNN, RetinaNet, FCOS, RT-DETR-L) on TiROD & BDD100K (8 ckpts).

Strict hardware guards:
  - Reservation caps: VRAM <= 78 GiB / 95.6 GiB, Hard-RAM <= 76 GiB / 110.0 GiB
  - Live guards: free_vram >= job + 8 GiB, (anon + shmem + slab) + job <= 86 GiB / 110 GiB
  - Adopts already-running GPU child PIDs on startup (0 seconds wasted, 0 jobs killed).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass

ROOT = "/root/autodl-tmp/VISAGE"
OUT_ROOT = os.path.join(ROOT, "runs", "cross_family_pro6000")
SEQ_OUT = os.path.join(OUT_ROOT, "seq_adabn_controls")
CTTA_OUT = os.path.join(OUT_ROOT, "ctta_v2_ablations")
LOG_DIR = os.path.join(OUT_ROOT, "logs")
CACHE_DIR = "/root/autodl-tmp/cache_u8"
PY = "/root/miniconda3/bin/python"

for d in (LOG_DIR, SEQ_OUT, CTTA_OUT, CACHE_DIR):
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


def get_cgroup_hard_ram_gb() -> tuple[float, float]:
    try:
        cur = int(open("/sys/fs/cgroup/memory.current").read().strip())
        st = {}
        if os.path.exists("/sys/fs/cgroup/memory.stat"):
            for line in open("/sys/fs/cgroup/memory.stat"):
                parts = line.split()
                if len(parts) == 2:
                    st[parts[0]] = int(parts[1])
        hard = st.get("anon", 0) + st.get("shmem", 0) + st.get("slab", 0)
        return hard / (1024 ** 3), cur / (1024 ** 3)
    except Exception:
        return 0.0, 0.0


def find_live_root_pid(match_substrings: list[str]) -> int | None:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,ppid,args"], text=True, timeout=5)
    except Exception:
        return None
    matched = {}
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
        if pid == os.getpid():
            continue
        if all(s in cmd for s in match_substrings):
            matched[pid] = ppid
    for pid, ppid in sorted(matched.items()):
        if ppid not in matched:
            return pid
    return None


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        stat_p = f"/proc/{pid}/stat"
        if os.path.exists(stat_p):
            st = open(stat_p).read().split()
            if len(st) >= 3 and st[2] == "Z":
                return False
        return True
    except OSError:
        return False


def maybe_extract_yolo_ckpts() -> None:
    tar_p = "/root/autodl-tmp/ctta_yolo_ckpts.tar"
    if os.path.exists(tar_p):
        print(f"[EXTRACT] Extracting {tar_p}...", flush=True)
        rc = subprocess.call(["tar", "-xf", tar_p, "-C", ROOT])
        if rc == 0:
            os.remove(tar_p)
            print("[EXTRACT] YOLO11n + cloud YOLO11m checkpoints ready!", flush=True)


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
    needs_done: str | None = None
    needs_ckpt: str | None = None
    status: str = "pending"
    proc: subprocess.Popen | None = None
    adopted_pid: int | None = None
    log_f: object = None
    start_t: float = 0.0
    retries: int = 0


def build_all_jobs() -> list[Job]:
    jobs: list[Job] = []

    # =========================================================================
    # WAVE 1: Finish in-progress s43 backfill + 2 missing s42 BDD100K supps
    # =========================================================================
    for tag in ("fcos_bdd100k_s42", "retinanet_bdd100k_s42"):
        odir = os.path.join(OUT_ROOT, tag)
        ck = os.path.join(odir, "best.pt")
        out_j = os.path.join(odir, "eval_supplements.json")
        jobs.append(Job(
            name=f"supp_{tag}", wave=1, dataset="bdd100k", kind="supp", priority=92,
            vram_gb=11.0, ram_gb=25.0, out_marker=out_j, needs_ckpt=ck,
            match_keys=["eval_supplements.py", out_j],
            cmd=[PY, "-u", "scripts/eval_supplements.py", "--ckpt", ck, "--dataset", "bdd100k",
                 "--batch_size", "64", "--eval_batch_size", "64", "--coco_workers", "8", "--out", out_j],
        ))

    w1_specs = [
        ("fasterrcnn_bdd100k_s43", "fasterrcnn_r50_v2", "bdd100k", 43,  9, 3, 21.0, 16.0, 100),
        ("retinanet_bdd100k_s43",  "retinanet_r50_v2",  "bdd100k", 43,  9, 3, 19.0, 16.0,  99),
        ("rtdetr_bdd100k_s43",     "rtdetr_l",          "bdd100k", 43, 12, 4, 24.0, 16.0,  98),
        ("fasterrcnn_tirod_s43",   "fasterrcnn_r50_v2", "tirod",   43, 15, 5, 21.0, 10.0,  96),
        ("retinanet_tirod_s43",    "retinanet_r50_v2",  "tirod",   43, 15, 5, 19.0, 10.0,  95),
        ("rtdetr_tirod_s43",       "rtdetr_l",          "tirod",   43, 18, 6, 24.0, 10.0,  94),
    ]
    for tag, fam, ds, seed, ep, ee, tvram, tram, prio in w1_specs:
        odir = os.path.join(OUT_ROOT, tag)
        ck = os.path.join(odir, "best.pt")
        done_j = os.path.join(odir, "done.json")
        jobs.append(Job(
            name=f"train_{tag}", wave=1, dataset=ds, kind="train", priority=prio,
            vram_gb=tvram, ram_gb=tram, out_marker=done_j,
            match_keys=["train_cross_family.py", odir],
            cmd=[PY, "-u", "scripts/train_cross_family.py",
                 "--family", fam, "--dataset", ds, "--imgsz", "640",
                 "--batch", "32", "--eval_batch", "64", "--epochs", str(ep), "--eval_every", str(ee),
                 "--photometric", "none", "--workers", "6", "--seed", str(seed),
                 "--u8_cache_dir", CACHE_DIR, "--out", odir, "--allow_overwrite"],
        ))
        eval_ram = 25.0 if ds == "bdd100k" else 12.0
        pofa_j = os.path.join(odir, "eval_pofa.json")
        supp_j = os.path.join(odir, "eval_supplements.json")
        jobs.append(Job(
            name=f"pofa_{tag}", wave=1, dataset=ds, kind="pofa", priority=prio - 1,
            vram_gb=11.0, ram_gb=eval_ram, out_marker=pofa_j, needs_done=done_j, needs_ckpt=ck,
            match_keys=["eval_cross_family_pofa.py", pofa_j],
            cmd=[PY, "-u", "scripts/eval_cross_family_pofa.py", "--ckpt", ck, "--dataset", ds,
                 "--batch_size", "64", "--eval_batch_size", "64", "--coco_workers", "8", "--out", pofa_j],
        ))
        jobs.append(Job(
            name=f"supp_{tag}", wave=1, dataset=ds, kind="supp", priority=prio - 2,
            vram_gb=11.0, ram_gb=eval_ram, out_marker=supp_j, needs_done=done_j, needs_ckpt=ck,
            match_keys=["eval_supplements.py", supp_j],
            cmd=[PY, "-u", "scripts/eval_supplements.py", "--ckpt", ck, "--dataset", ds,
                 "--batch_size", "64", "--eval_batch_size", "64", "--coco_workers", "8", "--out", supp_j],
        ))

    # =========================================================================
    # WAVE 2 (P0 Audit Fix #1): Fair Sequential/Online AdaBN & MixNorm Control
    # =========================================================================
    seq_targets = [
        ("yolo11m_tirod_s42",      "tirod",   os.path.join(OUT_ROOT, "yolo11m_tirod_s42", "best.pt"),      None),
        ("fasterrcnn_tirod_s43",   "tirod",   os.path.join(OUT_ROOT, "fasterrcnn_tirod_s43", "best.pt"),   os.path.join(OUT_ROOT, "fasterrcnn_tirod_s43", "done.json")),
        ("retinanet_tirod_s43",    "tirod",   os.path.join(OUT_ROOT, "retinanet_tirod_s43", "best.pt"),    os.path.join(OUT_ROOT, "retinanet_tirod_s43", "done.json")),
        ("rtdetr_tirod_s43",       "tirod",   os.path.join(OUT_ROOT, "rtdetr_tirod_s43", "best.pt"),       os.path.join(OUT_ROOT, "rtdetr_tirod_s43", "done.json")),
        ("yolo11m_bdd100k_s42",    "bdd100k", os.path.join(OUT_ROOT, "yolo11m_bdd100k_s42", "best.pt"),    None),
        ("fcos_bdd100k_s42",       "bdd100k", os.path.join(OUT_ROOT, "fcos_bdd100k_s42", "best.pt"),       None),
        ("fasterrcnn_bdd100k_s43", "bdd100k", os.path.join(OUT_ROOT, "fasterrcnn_bdd100k_s43", "best.pt"), os.path.join(OUT_ROOT, "fasterrcnn_bdd100k_s43", "done.json")),
        ("retinanet_bdd100k_s43",  "bdd100k", os.path.join(OUT_ROOT, "retinanet_bdd100k_s43", "best.pt"),  os.path.join(OUT_ROOT, "retinanet_bdd100k_s43", "done.json")),
        ("rtdetr_bdd100k_s43",     "bdd100k", os.path.join(OUT_ROOT, "rtdetr_bdd100k_s43", "best.pt"),     os.path.join(OUT_ROOT, "rtdetr_bdd100k_s43", "done.json")),
    ]
    for idx, (tag, ds, ck, need_d) in enumerate(seq_targets):
        out_j = os.path.join(SEQ_OUT, f"seq_adabn_{tag}.json")
        jobs.append(Job(
            name=f"seqadabn_{tag}", wave=2, dataset=ds, kind="seq_adabn", priority=85 - idx,
            vram_gb=11.0, ram_gb=(25.0 if ds == "bdd100k" else 12.0),
            out_marker=out_j, needs_done=need_d, needs_ckpt=ck,
            match_keys=["eval_seq_adabn_control.py", out_j],
            cmd=[PY, "-u", "scripts/eval_seq_adabn_control.py", "--ckpt", ck, "--dataset", ds,
                 "--eval_batch_size", "64", "--coco_workers", "8", "--out", out_j],
        ))

    # =========================================================================
    # WAVE 3 (P0+P1): C-TTA v1/v2 Vertical Ablation on 3-Seed YOLO11n & Cloud YOLO11m
    # =========================================================================
    w3_targets = [
        # 3-seed YOLO11n (TiROD + BDD100K) — direct P0 ablation on IVC models
        ("yolo11n_tirod_s42",   "tirod",   os.path.join(ROOT, "runs/p2_tirod_sanity_v3/pre640_ep20/best.pt")),
        ("yolo11n_tirod_s43",   "tirod",   os.path.join(ROOT, "runs/p2_tirod_sanity_v3/pre640_ep20_s43/best.pt")),
        ("yolo11n_tirod_s44",   "tirod",   os.path.join(ROOT, "runs/p2_tirod_sanity_v3/pre640_ep20_s44/best.pt")),
        ("yolo11n_bdd100k_s42", "bdd100k", os.path.join(ROOT, "runs/p2_bdd100k_r640/pre640_none_s42/best.pt")),
        ("yolo11n_bdd100k_s43", "bdd100k", os.path.join(ROOT, "runs/p2_bdd100k_r640/pre640_none_s43/best.pt")),
        ("yolo11n_bdd100k_s44", "bdd100k", os.path.join(ROOT, "runs/p2_bdd100k_r640/pre640_none_s44/best.pt")),
        # 3-seed Cloud High-Perf YOLO11m (TiROD + BDD100K) — P1-2 eliminates weak-model caveat!
        ("yolo11m_tirod_s42",   "tirod",   os.path.join(OUT_ROOT, "yolo11m_tirod_s42/best.pt")),
        ("yolo11m_tirod_s43",   "tirod",   os.path.join(OUT_ROOT, "yolo11m_tirod_s43/best.pt")),
        ("yolo11m_tirod_s44",   "tirod",   os.path.join(OUT_ROOT, "yolo11m_tirod_s44/best.pt")),
        ("yolo11m_bdd100k_s42", "bdd100k", os.path.join(OUT_ROOT, "yolo11m_bdd100k_s42/best.pt")),
        ("yolo11m_bdd100k_s43", "bdd100k", os.path.join(OUT_ROOT, "yolo11m_bdd100k_s43/best.pt")),
        ("yolo11m_bdd100k_s44", "bdd100k", os.path.join(OUT_ROOT, "yolo11m_bdd100k_s44/best.pt")),
    ]
    for idx, (tag, ds, ck) in enumerate(w3_targets):
        out_j = os.path.join(CTTA_OUT, f"ctta_v2_{tag}.json")
        jobs.append(Job(
            name=f"ctta2_{tag}", wave=3, dataset=ds, kind="ctta_v2", priority=74 - idx,
            vram_gb=11.0, ram_gb=(25.0 if ds == "bdd100k" else 12.0),
            out_marker=out_j, needs_ckpt=ck,
            match_keys=["eval_ctta_v2_ablation.py", out_j],
            cmd=[PY, "-u", "scripts/eval_ctta_v2_ablation.py", "--ckpt", ck, "--dataset", ds,
                 "--eval_batch_size", "64", "--coco_workers", "8", "--out", out_j],
        ))

    # =========================================================================
    # WAVE 4 (P1-3): Cross-Architecture C-TTA v1/v2 on Non-YOLO Detectors (ZERO Retraining!)
    # =========================================================================
    w4_targets = [
        ("rtdetr_tirod_s43",       "tirod",   os.path.join(OUT_ROOT, "rtdetr_tirod_s43/best.pt"),       os.path.join(OUT_ROOT, "rtdetr_tirod_s43/done.json")),
        ("fasterrcnn_tirod_s43",   "tirod",   os.path.join(OUT_ROOT, "fasterrcnn_tirod_s43/best.pt"),   os.path.join(OUT_ROOT, "fasterrcnn_tirod_s43/done.json")),
        ("retinanet_tirod_s43",    "tirod",   os.path.join(OUT_ROOT, "retinanet_tirod_s43/best.pt"),    os.path.join(OUT_ROOT, "retinanet_tirod_s43/done.json")),
        ("rtdetr_bdd100k_s43",     "bdd100k", os.path.join(OUT_ROOT, "rtdetr_bdd100k_s43/best.pt"),     os.path.join(OUT_ROOT, "rtdetr_bdd100k_s43/done.json")),
        ("fasterrcnn_bdd100k_s43", "bdd100k", os.path.join(OUT_ROOT, "fasterrcnn_bdd100k_s43/best.pt"), os.path.join(OUT_ROOT, "fasterrcnn_bdd100k_s43/done.json")),
        ("retinanet_bdd100k_s43",  "bdd100k", os.path.join(OUT_ROOT, "retinanet_bdd100k_s43/best.pt"),  os.path.join(OUT_ROOT, "retinanet_bdd100k_s43/done.json")),
        ("fcos_bdd100k_s42",       "bdd100k", os.path.join(OUT_ROOT, "fcos_bdd100k_s42/best.pt"),       None),
        ("retinanet_bdd100k_s42",  "bdd100k", os.path.join(OUT_ROOT, "retinanet_bdd100k_s42/best.pt"),  None),
    ]
    for idx, (tag, ds, ck, need_d) in enumerate(w4_targets):
        out_j = os.path.join(CTTA_OUT, f"ctta_v2_{tag}.json")
        jobs.append(Job(
            name=f"ctta2_{tag}", wave=4, dataset=ds, kind="ctta_v2", priority=58 - idx,
            vram_gb=12.0, ram_gb=(25.0 if ds == "bdd100k" else 12.0),
            out_marker=out_j, needs_done=need_d, needs_ckpt=ck,
            match_keys=["eval_ctta_v2_ablation.py", out_j],
            cmd=[PY, "-u", "scripts/eval_ctta_v2_ablation.py", "--ckpt", ck, "--dataset", ds,
                 "--eval_batch_size", "64", "--coco_workers", "8", "--out", out_j],
        ))
    return jobs


def pack_snapshot(label: str) -> None:
    try:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import run_cross_family_pro6000 as M
        M.aggregate_summary(OUT_ROOT)
        M.pack_archive(OUT_ROOT, os.path.join(ROOT, "work", f"visage_overnight_p0p1_{label}.tar.gz"), include_best_pt=False)
    except Exception as e:
        print(f"[WARN] pack_snapshot({label}) failed: {e}", flush=True)


def main() -> None:
    t0 = time.time()
    print(f"================ [PRO6000 VERTICAL P0/P1 MASTER v2] STARTED {time.strftime('%Y-%m-%d %H:%M:%S')} ================", flush=True)
    jobs = build_all_jobs()

    for j in jobs:
        if os.path.exists(j.out_marker) and (j.kind != "train" or os.path.exists(os.path.join(os.path.dirname(j.out_marker), "best.pt"))):
            j.status = "done"
            print(f"  [skip_done] {j.name}", flush=True)
            continue
        live_pid = find_live_root_pid(j.match_keys)
        if live_pid is not None:
            j.status = "running"
            j.adopted_pid = live_pid
            j.start_t = time.time()
            print(f"  [ADOPTED] {j.name} (pid={live_pid}) | vram={j.vram_gb:.0f}G ram={j.ram_gb:.0f}G", flush=True)

    packed_waves: set[int] = set()
    cleaned_cache = False
    last_hb = 0.0

    while True:
        maybe_extract_yolo_ckpts()

        for j in [x for x in jobs if x.status == "running"]:
            finished = False
            rc = 0
            if j.proc is not None:
                p_rc = j.proc.poll()
                if p_rc is not None:
                    finished = True
                    rc = p_rc
                    if j.log_f:
                        j.log_f.close()
            elif j.adopted_pid is not None:
                if not pid_alive(j.adopted_pid):
                    finished = True
                    rc = 0 if os.path.exists(j.out_marker) else 1
            if finished:
                dt = time.time() - j.start_t
                if rc == 0 and os.path.exists(j.out_marker):
                    j.status = "done"
                    print(f"[DONE W{j.wave}] {j.name} in {dt/60.0:.1f}m", flush=True)
                else:
                    if j.retries < 1:
                        j.retries += 1
                        j.status = "pending"
                        j.proc = None
                        j.adopted_pid = None
                        print(f"[RETRY W{j.wave}] {j.name} rc={rc} after {dt:.0f}s (attempt {j.retries})", flush=True)
                    else:
                        j.status = "failed"
                        print(f"[FAIL W{j.wave}] {j.name} rc={rc} after {dt:.0f}s", flush=True)

        # Delete 15 GB u8 training caches once ALL Wave 1 trainings complete!
        if (not cleaned_cache) and all(j.status in ("done", "failed") for j in jobs if j.kind == "train"):
            subprocess.call(["rm", "-rf", CACHE_DIR])
            cleaned_cache = True
            print("[CLEAN] All training done -> freed 15 GB cache_u8!", flush=True)

        for w in (1, 2, 3, 4):
            if w not in packed_waves and all(j.status in ("done", "failed") for j in jobs if j.wave == w):
                packed_waves.add(w)
                pack_snapshot(f"upto_wave{w}")

        pending = [j for j in jobs if j.status == "pending"]
        running = [j for j in jobs if j.status == "running"]
        if not pending and not running:
            break

        res_vram = sum(j.vram_gb for j in running)
        res_ram = sum(j.ram_gb for j in running)
        free_vram = get_free_vram_gb()
        hard_ram, tot_ram = get_cgroup_hard_ram_gb()

        for j in sorted(pending, key=lambda x: -x.priority):
            if j.needs_done and not os.path.exists(j.needs_done):
                continue
            if j.needs_ckpt and not os.path.exists(j.needs_ckpt):
                continue
            if res_vram + j.vram_gb > MAX_VRAM_RESERVE_GB:
                continue
            if res_ram + j.ram_gb > MAX_RAM_RESERVE_GB:
                continue
            if running and free_vram < j.vram_gb + MIN_FREE_VRAM_GB:
                continue
            if running and (hard_ram + j.ram_gb > MAX_LIVE_HARD_RAM_GB):
                continue
            if j.kind == "train":
                lp = os.path.join(os.path.dirname(j.out_marker), ".run.lock")
                if os.path.exists(lp):
                    try:
                        os.remove(lp)
                    except OSError:
                        pass
            log_p = os.path.join(LOG_DIR, f"{j.name}.log")
            lf = open(log_p, "a", encoding="utf-8")
            lf.write(f"\n=== START {j.name} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\nCMD: {' '.join(j.cmd)}\n")
            lf.flush()
            j.proc = subprocess.Popen(j.cmd, cwd=ROOT, env=ENV, stdout=lf, stderr=subprocess.STDOUT)
            j.log_f = lf
            j.status = "running"
            j.start_t = time.time()
            res_vram += j.vram_gb
            res_ram += j.ram_gb
            free_vram -= j.vram_gb
            hard_ram += j.ram_gb
            running.append(j)
            print(
                f"[LAUNCH W{j.wave}] {j.name} (pid={j.proc.pid}) | res_vram={res_vram:.0f}/78G res_ram={res_ram:.0f}/76G",
                flush=True,
            )
            time.sleep(3.0)

        now = time.time()
        if now - last_hb >= 120.0:
            done_n = sum(1 for j in jobs if j.status == "done")
            fail_n = sum(1 for j in jobs if j.status == "failed")
            hr, tr = get_cgroup_hard_ram_gb()
            print(
                f"[HB {time.strftime('%H:%M:%S')}] done={done_n}/{len(jobs)} fail={fail_n} "
                f"running={[j.name for j in running]} | free_vram={get_free_vram_gb():.1f}G "
                f"hard_ram={hr:.1f}G tot_ram={tr:.1f}/110G",
                flush=True,
            )
            last_hb = now
        time.sleep(5.0)

    pack_snapshot("full_results")
    done_n = sum(1 for j in jobs if j.status == "done")
    fail_n = sum(1 for j in jobs if j.status == "failed")
    with open("/root/autodl-tmp/OVERNIGHT_ALL_DONE.flag", "w") as f:
        f.write(f"done={done_n}/{len(jobs)} fail={fail_n} elapsed_min={(time.time()-t0)/60.0:.1f}\n")
    print(f"================ [ALL P0/P1 W1-W4 DONE] done={done_n}/{len(jobs)} fail={fail_n} in {(time.time()-t0)/60.0:.1f} min ================", flush=True)


if __name__ == "__main__":
    main()
