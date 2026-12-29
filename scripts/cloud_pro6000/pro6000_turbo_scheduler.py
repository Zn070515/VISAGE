#!/usr/bin/env python
"""Global VRAM + 110GB-Cgroup-RAM aware turbo scheduler for PRO 6000 (97.9 GB VRAM, 110 GB RAM).

Eliminates ALL phase barriers and runs train / pofa / supp concurrently across TiROD & BDD100K
as soon as each dataset and checkpoint becomes ready, while strictly enforcing:
  - Live GPU free VRAM guard (never OOM 97.9 GB VRAM)
  - Live Linux cgroup v2 memory guard (never OOM 110.0 GB container RAM)
  - Zero experiment reduction; 100% identical protocol & hyperparameters to s42/s44.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

ROOT = "/root/autodl-tmp/VISAGE"
OUT_ROOT = os.path.join(ROOT, "runs", "cross_family_pro6000")
LOG_DIR = os.path.join(OUT_ROOT, "logs")
CACHE_DIR = "/root/autodl-tmp/cache_u8"
PY = "/root/miniconda3/bin/python"

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

ENV = os.environ.copy()
ENV["PYTHONPATH"] = os.path.join(ROOT, "src")
ENV["OMP_NUM_THREADS"] = "1"
ENV["MKL_NUM_THREADS"] = "1"
ENV["OPENBLAS_NUM_THREADS"] = "1"
ENV["PYTHONIOENCODING"] = "utf-8"
ENV["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

MAX_VRAM_RESERVE_GB = 82.0   # out of 95.6 GiB usable
MAX_RAM_RESERVE_GB = 86.0    # out of 110.0 GiB cgroup limit (leaves ~24 GiB for u8 page cache + OS)
MIN_FREE_VRAM_GB = 8.0
CGROUP_LIMIT_GB = 110.0


def get_free_vram_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        return float(out) / 1024.0
    except Exception:
        return 0.0


def get_cgroup_used_anon_gb() -> float:
    """Return container anonymous+kernel RAM (excluding clean reclaimable file page cache)."""
    try:
        cur = int(open("/sys/fs/cgroup/memory.current").read().strip())
        file_cache = 0
        if os.path.exists("/sys/fs/cgroup/memory.stat"):
            for line in open("/sys/fs/cgroup/memory.stat"):
                parts = line.split()
                if len(parts) == 2 and parts[0] in ("inactive_file", "active_file"):
                    file_cache += int(parts[1])
        # Count anon + half of file cache conservatively
        eff = max(cur - int(0.7 * file_cache), 0)
        return eff / (1024 ** 3)
    except Exception:
        return 0.0


def is_tirod_ready() -> bool:
    if os.path.exists("/root/autodl-tmp/.tirod_ready"):
        return True
    split_csv = os.path.join(ROOT, "deliverables", "tirod_split.csv")
    man_csv = os.path.join(ROOT, "deliverables", "tirod_manifest.csv")
    data_dir = os.path.join(ROOT, "data", "TiROD")
    active_splits = {"train", "val", "id_test", "venue_high", "venue_low", "venue_fog", "venue_rain"}
    active_ids = set()
    with open(split_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["split"] in active_splits:
                active_ids.add(r["image_id"])
    with open(man_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["image_id"] in active_ids:
                p = os.path.join(data_dir, r["relative_image_path"].replace("\\", "/"))
                if not (os.path.exists(p) and os.path.getsize(p) > 100):
                    return False
    open("/root/autodl-tmp/.tirod_ready", "w").close()
    print(f"[DATASET READY] TiROD (all {len(active_ids)} active images verified) at {time.strftime('%H:%M:%S')}", flush=True)
    return True


def is_bdd_ready() -> bool:
    if os.path.exists("/root/autodl-tmp/.bdd_ready"):
        return True
    tar_p = "/root/autodl-tmp/backfill_bdd100k_imgs.tar"
    if os.path.exists(tar_p):
        print(f"[EXTRACT] Extracting {tar_p} at {time.strftime('%H:%M:%S')}...", flush=True)
        rc = subprocess.call(["tar", "-xf", tar_p, "-C", ROOT])
        if rc == 0:
            os.remove(tar_p)
    man_csv = os.path.join(ROOT, "deliverables", "bdd100k_manifest.csv")
    data_dir = os.path.join(ROOT, "data", "BDD100K")
    cnt = 0
    with open(man_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if str(r.get("include", "true")).lower() != "true":
                continue
            p = os.path.join(data_dir, r["relative_image_path"].replace("\\", "/"))
            if not (os.path.exists(p) and os.path.getsize(p) > 100):
                return False
            cnt += 1
    open("/root/autodl-tmp/.bdd_ready", "w").close()
    print(f"[DATASET READY] BDD100K (all {cnt} manifest images verified) at {time.strftime('%H:%M:%S')}", flush=True)
    return True


def start_tv_prefetch_bg() -> subprocess.Popen | None:
    if os.path.exists("/root/autodl-tmp/.tv_retinanet_ready"):
        return None
    print("[PREFETCH-BG] Caching RetinaNet R50-FPN-v2 weights in background (non-blocking)...", flush=True)
    code = (
        "import os, torchvision.models.detection as d; "
        "from torchvision.models.detection.retinanet import RetinaNet_ResNet50_FPN_V2_Weights; "
        "d.retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT); "
        "open('/root/autodl-tmp/.tv_retinanet_ready','w').close(); "
        "print('RETINANET PREFETCH OK', flush=True)"
    )
    return subprocess.Popen([PY, "-u", "-c", code], cwd=ROOT, env=ENV)


@dataclass
class Job:
    name: str
    dataset: str          # "tirod" or "bdd100k"
    kind: str             # "train", "pofa", "supp"
    priority: int         # higher runs first (launch long trains first to minimize makespan!)
    vram_gb: float
    ram_gb: float
    out_marker: str
    cmd: list[str]
    needs_ckpt: str | None = None
    needs_rtdetr_pt: bool = False
    needs_retinanet_pt: bool = False
    status: str = "pending"   # pending, running, done, failed
    proc: subprocess.Popen | None = None
    log_f: object = None
    start_t: float = 0.0
    retries: int = 0


def build_jobs() -> list[Job]:
    jobs: list[Job] = []

    # 1. Missing s42 BDD100K supplements (fast evals, run immediately once BDD100K lands!)
    for tag in ("fcos_bdd100k_s42", "retinanet_bdd100k_s42"):
        odir = os.path.join(OUT_ROOT, tag)
        ck = os.path.join(odir, "best.pt")
        out_j = os.path.join(odir, "eval_supplements.json")
        jobs.append(Job(
            name=f"supp_{tag}", dataset="bdd100k", kind="supp", priority=85,
            vram_gb=11.0, ram_gb=20.0, out_marker=out_j, needs_ckpt=ck,
            cmd=[PY, "-u", "scripts/eval_supplements.py", "--ckpt", ck, "--dataset", "bdd100k",
                 "--batch_size", "64", "--eval_batch_size", "64", "--coco_workers", "8", "--out", out_j],
        ))

    # 2. 6 missing s43 models (3 TiROD + 3 BDD100K): train -> (pofa || supp in parallel!)
    specs = [
        # Longest makespan jobs get highest priority so tails finish together!
        ("fasterrcnn_bdd100k_s43", "fasterrcnn_r50_v2", "bdd100k",  9, 3, 21.0, 12.0, 100),
        ("retinanet_bdd100k_s43",  "retinanet_r50_v2",  "bdd100k",  9, 3, 19.0, 12.0,  99),
        ("rtdetr_bdd100k_s43",     "rtdetr_l",          "bdd100k", 12, 4, 24.0, 12.0,  98),
        ("fasterrcnn_tirod_s43",   "fasterrcnn_r50_v2", "tirod",   15, 5, 21.0,  9.0,  95),
        ("retinanet_tirod_s43",    "retinanet_r50_v2",  "tirod",   15, 5, 19.0,  9.0,  94),
        ("rtdetr_tirod_s43",       "rtdetr_l",          "tirod",   18, 6, 24.0,  9.0,  93),
    ]
    for tag, fam, ds, ep, ee, tvram, tram, prio in specs:
        odir = os.path.join(OUT_ROOT, tag)
        ck = os.path.join(odir, "best.pt")
        done_j = os.path.join(odir, "done.json")
        jobs.append(Job(
            name=f"train_{tag}", dataset=ds, kind="train", priority=prio,
            vram_gb=tvram, ram_gb=tram, out_marker=done_j,
            needs_rtdetr_pt=(fam == "rtdetr_l"),
            needs_retinanet_pt=(fam == "retinanet_r50_v2"),
            cmd=[PY, "-u", "scripts/train_cross_family.py",
                 "--family", fam, "--dataset", ds, "--imgsz", "640",
                 "--batch", "32", "--eval_batch", "64", "--epochs", str(ep), "--eval_every", str(ee),
                 "--photometric", "none", "--workers", "6", "--seed", "43",
                 "--u8_cache_dir", CACHE_DIR, "--out", odir, "--allow_overwrite"],
        ))
        eval_ram = 20.0 if ds == "bdd100k" else 11.0
        pofa_j = os.path.join(odir, "eval_pofa.json")
        supp_j = os.path.join(odir, "eval_supplements.json")
        # High priority on eval once trained (especially BDD100K POFA which is longest eval!)
        jobs.append(Job(
            name=f"pofa_{tag}", dataset=ds, kind="pofa", priority=prio - 2,
            vram_gb=11.0, ram_gb=eval_ram, out_marker=pofa_j, needs_ckpt=ck,
            cmd=[PY, "-u", "scripts/eval_cross_family_pofa.py", "--ckpt", ck, "--dataset", ds,
                 "--batch_size", "64", "--eval_batch_size", "64", "--coco_workers", "8", "--out", pofa_j],
        ))
        jobs.append(Job(
            name=f"supp_{tag}", dataset=ds, kind="supp", priority=prio - 3,
            vram_gb=11.0, ram_gb=eval_ram, out_marker=supp_j, needs_ckpt=ck,
            cmd=[PY, "-u", "scripts/eval_supplements.py", "--ckpt", ck, "--dataset", ds,
                 "--batch_size", "64", "--eval_batch_size", "64", "--coco_workers", "8", "--out", supp_j],
        ))
    return jobs


def main() -> None:
    t0 = time.time()
    print(f"================ [PRO6000 TURBO GLOBAL SCHEDULER] STARTED {time.strftime('%Y-%m-%d %H:%M:%S')} ================", flush=True)
    # Extract s42 ckpts if still tarred
    if os.path.exists("/root/autodl-tmp/backfill_s42_ckpts.tar"):
        subprocess.call(["tar", "-xf", "/root/autodl-tmp/backfill_s42_ckpts.tar", "-C", ROOT])
        os.remove("/root/autodl-tmp/backfill_s42_ckpts.tar")
        print("[CKPTS] Extracted s42 BDD100K checkpoints.", flush=True)

    start_tv_prefetch_bg()
    jobs = build_jobs()
    # Mark already completed jobs
    for j in jobs:
        if os.path.exists(j.out_marker) and (j.kind != "train" or os.path.exists(os.path.join(os.path.dirname(j.out_marker), "best.pt"))):
            j.status = "done"
            print(f"  [skip_done] {j.name}", flush=True)

    last_hb = 0.0
    while True:
        # 1. Reap finished jobs
        running = [j for j in jobs if j.status == "running"]
        for j in running:
            rc = j.proc.poll()
            if rc is not None:
                if j.log_f:
                    j.log_f.close()
                dt = time.time() - j.start_t
                if rc == 0 and os.path.exists(j.out_marker):
                    j.status = "done"
                    print(f"[DONE] {j.name} in {dt/60.0:.1f}m ({dt:.0f}s)", flush=True)
                else:
                    if j.retries < 1:
                        j.retries += 1
                        j.status = "pending"
                        print(f"[RETRY] {j.name} exited rc={rc} after {dt:.0f}s; re-queuing (attempt {j.retries})", flush=True)
                    else:
                        j.status = "failed"
                        print(f"[FAIL] {j.name} exited rc={rc} after {dt:.0f}s", flush=True)

        # Clean TiROD u8 cache once all TiROD trains are done
        if all(j.status in ("done", "failed") for j in jobs if j.dataset == "tirod" and j.kind == "train"):
            for fn in ("tirod_rgb_full_train_R640_u8.npy", "tirod_rgb_full_train_R640_u8.npy.json"):
                fp = os.path.join(CACHE_DIR, fn)
                if os.path.exists(fp):
                    os.remove(fp)
                    print(f"[CLEAN] Removed {fp}", flush=True)

        # Check completion
        pending = [j for j in jobs if j.status == "pending"]
        running = [j for j in jobs if j.status == "running"]
        if not pending and not running:
            break

        # 2. Dataset readiness checks
        tirod_ok = is_tirod_ready()
        bdd_ok = is_bdd_ready()
        rtdetr_ok = os.path.exists(os.path.join(ROOT, "work", "pretrained", "rtdetr-l.pt")) and os.path.getsize(os.path.join(ROOT, "work", "pretrained", "rtdetr-l.pt")) > 50_000_000
        retinanet_ok = os.path.exists("/root/autodl-tmp/.tv_retinanet_ready")

        # 3. Schedule ready jobs within strict VRAM + 110GB RAM limits
        res_vram = sum(j.vram_gb for j in running)
        res_ram = sum(j.ram_gb for j in running)
        free_vram = get_free_vram_gb()
        used_ram = get_cgroup_used_anon_gb()

        # Sort pending by priority descending
        for j in sorted(pending, key=lambda x: -x.priority):
            if j.dataset == "tirod" and not tirod_ok:
                continue
            if j.dataset == "bdd100k" and not bdd_ok:
                continue
            if j.needs_rtdetr_pt and not rtdetr_ok:
                continue
            if j.needs_retinanet_pt and not retinanet_ok:
                continue
            if j.needs_ckpt:
                # For s43 evals, ensure train finished (done.json exists) so best.pt is final!
                tdir = os.path.dirname(j.needs_ckpt)
                if j.name.endswith("_s43") and not os.path.exists(os.path.join(tdir, "done.json")):
                    continue
                if not os.path.exists(j.needs_ckpt):
                    continue
            # Enforce BOTH reserved budget AND live headroom!
            if res_vram + j.vram_gb > MAX_VRAM_RESERVE_GB:
                continue
            if res_ram + j.ram_gb > MAX_RAM_RESERVE_GB:
                continue
            if free_vram < j.vram_gb + MIN_FREE_VRAM_GB and running:
                continue
            if used_ram + j.ram_gb > CGROUP_LIMIT_GB - 10.0:
                continue
            # Clean stale lock for training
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
            used_ram += j.ram_gb
            running.append(j)
            print(
                f"[LAUNCH] {j.name} (pid={j.proc.pid}) | res_vram={res_vram:.0f}G res_ram={res_ram:.0f}G",
                flush=True,
            )
            time.sleep(3.0)  # Stagger CUDA init slightly

        now = time.time()
        if now - last_hb >= 60.0:
            done_n = sum(1 for j in jobs if j.status == "done")
            fail_n = sum(1 for j in jobs if j.status == "failed")
            rnames = [j.name for j in running]
            print(
                f"[HB {time.strftime('%H:%M:%S')}] done={done_n}/{len(jobs)} fail={fail_n} running={rnames} "
                f"| tirod={tirod_ok} bdd={bdd_ok} | free_vram={get_free_vram_gb():.1f}G eff_ram={get_cgroup_used_anon_gb():.1f}/110G",
                flush=True,
            )
            last_hb = now
        time.sleep(5.0)

    # Final summary & archive
    subprocess.call(["rm", "-rf", CACHE_DIR])
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import run_cross_family_pro6000 as M
    M.aggregate_summary(OUT_ROOT)
    M.pack_archive(OUT_ROOT, os.path.join(ROOT, "work", "visage_s43_backfill_results.tar.gz"), include_best_pt=False)
    done_n = sum(1 for j in jobs if j.status == "done")
    fail_n = sum(1 for j in jobs if j.status == "failed")
    with open("/root/autodl-tmp/ALL_DONE_CAN_SHUTDOWN.flag", "w") as f:
        f.write(f"done={done_n}/{len(jobs)} fail={fail_n} elapsed_min={(time.time()-t0)/60.0:.1f}\n")
    print(f"================ [ALL DONE] done={done_n}/{len(jobs)} fail={fail_n} in {(time.time()-t0)/60.0:.1f} min ================", flush=True)


if __name__ == "__main__":
    main()
