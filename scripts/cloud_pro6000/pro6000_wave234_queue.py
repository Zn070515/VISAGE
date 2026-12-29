#!/usr/bin/env python
"""Overnight Wave 2 + Wave 3 + Wave 4 expansion queue for PRO 6000 (97.9 GB VRAM, 110 GB cgroup RAM).

Starts immediately in the background to pre-cache FCOS & ConvNeXt-Tiny torchvision weights, then waits
cleanly for Wave 1 (`pro6000_turbo_scheduler.py`) to finish before launching without ANY race condition:

  Wave 2 (Priority 70-79): FCOS (`fcos_r50`) 3-seed completion (`s43`, `s44`) on TiROD + BDD100K
                           (train + POFA + Supplements -> ALL 5 BN families 100% 3-seed x 3 benchmarks!)
  Wave 3 (Priority 60-69): Photometric-Augmentation (`+bright`) 3-seed completion (`s43`, `s44`) on BDD100K
                           for BOTH CNN (`Faster R-CNN+bright`) and Transformer (`RT-DETR-L+bright`)
                           (train + POFA + Supplements -> 3-seed statistical proof!)
  Wave 4 (Priority 50-59): Pure LayerNorm 0-BN Architectural Boundary Control (`ConvNeXt-Tiny`) 3-seed
                           completion (`s43`, `s44`) on TiROD + BDD100K (train + eval_bnfree_control)

Strictly obeys 97.9 GB VRAM (reserve <= 82 GB) and 110.0 GB container RAM (reserve <= 86 GB) live guards.
Packs incremental results tarball after every milestone and writes `/root/autodl-tmp/OVERNIGHT_ALL_DONE.flag`.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass

ROOT = "/root/autodl-tmp/VISAGE"
OUT_ROOT = os.path.join(ROOT, "runs", "cross_family_pro6000")
BNFREE_ROOT = os.path.join(OUT_ROOT, "bnfree_convnext")
LOG_DIR = os.path.join(OUT_ROOT, "logs")
CACHE_DIR = "/root/autodl-tmp/cache_u8"
PY = "/root/miniconda3/bin/python"

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(BNFREE_ROOT, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

ENV = os.environ.copy()
ENV["PYTHONPATH"] = os.path.join(ROOT, "src")
ENV["OMP_NUM_THREADS"] = "1"
ENV["MKL_NUM_THREADS"] = "1"
ENV["OPENBLAS_NUM_THREADS"] = "1"
ENV["PYTHONIOENCODING"] = "utf-8"
ENV["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

MAX_VRAM_RESERVE_GB = 82.0
MAX_RAM_RESERVE_GB = 86.0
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
    try:
        cur = int(open("/sys/fs/cgroup/memory.current").read().strip())
        file_cache = 0
        if os.path.exists("/sys/fs/cgroup/memory.stat"):
            for line in open("/sys/fs/cgroup/memory.stat"):
                parts = line.split()
                if len(parts) == 2 and parts[0] in ("inactive_file", "active_file"):
                    file_cache += int(parts[1])
        eff = max(cur - int(0.7 * file_cache), 0)
        return eff / (1024 ** 3)
    except Exception:
        return 0.0


def prefetch_wave234_weights() -> None:
    if os.path.exists("/root/autodl-tmp/.wave234_weights_ready"):
        return
    print("[PREFETCH] Caching FCOS-R50-FPN & ConvNeXt-Tiny pretrained weights while Wave 1 runs...", flush=True)
    code = (
        "import torchvision.models as m, torchvision.models.detection as d; "
        "from torchvision.models.detection.fcos import FCOS_ResNet50_FPN_Weights; "
        "d.fcos_resnet50_fpn(weights=FCOS_ResNet50_FPN_Weights.DEFAULT); "
        "m.convnext_tiny(weights=m.ConvNeXt_Tiny_Weights.DEFAULT); "
        "print('WAVE234 PREFETCH OK', flush=True)"
    )
    rc = subprocess.call([PY, "-u", "-c", code], cwd=ROOT, env=ENV)
    if rc == 0:
        open("/root/autodl-tmp/.wave234_weights_ready", "w").close()


def wait_for_wave1_complete() -> None:
    print(f"[WAIT] Waiting for Wave 1 (pro6000_turbo_scheduler.py) to finish cleanly...", flush=True)
    while True:
        rc = subprocess.call(["pgrep", "-f", "[p]ro6000_turbo_scheduler.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if rc != 0:
            break
        time.sleep(15.0)
    if os.path.exists("/root/autodl-tmp/ALL_DONE_CAN_SHUTDOWN.flag"):
        os.remove("/root/autodl-tmp/ALL_DONE_CAN_SHUTDOWN.flag")
    print(f"[HANDOFF] Wave 1 complete! Starting Wave 2+3+4 at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


@dataclass
class Job:
    name: str
    wave: int
    dataset: str
    kind: str             # "train", "pofa", "supp", "bnfree_eval"
    priority: int
    vram_gb: float
    ram_gb: float
    out_marker: str
    cmd: list[str]
    needs_done: str | None = None
    needs_ckpt: str | None = None
    status: str = "pending"
    proc: subprocess.Popen | None = None
    log_f: object = None
    start_t: float = 0.0
    retries: int = 0


def build_jobs() -> list[Job]:
    jobs: list[Job] = []

    # --- WAVE 2: FCOS 3-seed completion (s43, s44 on TiROD + BDD100K) ---
    wave2_specs = [
        ("fcos_bdd100k_s43", "fcos_r50", "bdd100k", 43,  9, 3, "none", 19.0, 12.0, 79),
        ("fcos_bdd100k_s44", "fcos_r50", "bdd100k", 44,  9, 3, "none", 19.0, 12.0, 78),
        ("fcos_tirod_s43",   "fcos_r50", "tirod",   43, 15, 5, "none", 19.0,  9.0, 77),
        ("fcos_tirod_s44",   "fcos_r50", "tirod",   44, 15, 5, "none", 19.0,  9.0, 76),
    ]
    # --- WAVE 3: Photometric-Aug (+bright) 3-seed completion (s43, s44 on BDD100K for FasterRCNN + RT-DETR) ---
    wave3_specs = [
        ("fasterrcnn_bdd100k_bright_s43", "fasterrcnn_r50_v2", "bdd100k", 43,  9, 3, "brightness", 21.0, 13.0, 69),
        ("fasterrcnn_bdd100k_bright_s44", "fasterrcnn_r50_v2", "bdd100k", 44,  9, 3, "brightness", 21.0, 13.0, 68),
        ("rtdetr_bdd100k_bright_s43",     "rtdetr_l",          "bdd100k", 43, 12, 4, "brightness", 24.0, 13.0, 67),
        ("rtdetr_bdd100k_bright_s44",     "rtdetr_l",          "bdd100k", 44, 12, 4, "brightness", 24.0, 13.0, 66),
    ]
    for wave_id, spec_list in [(2, wave2_specs), (3, wave3_specs)]:
        for tag, fam, ds, seed, ep, ee, photo, tvram, tram, prio in spec_list:
            odir = os.path.join(OUT_ROOT, tag)
            ck = os.path.join(odir, "best.pt")
            done_j = os.path.join(odir, "done.json")
            tcmd = [
                PY, "-u", "scripts/train_cross_family.py",
                "--family", fam, "--dataset", ds, "--imgsz", "640",
                "--batch", "32", "--eval_batch", "64", "--epochs", str(ep), "--eval_every", str(ee),
                "--photometric", photo, "--workers", "6", "--seed", str(seed),
                "--out", odir, "--allow_overwrite",
            ]
            if photo == "none":
                tcmd += ["--u8_cache_dir", CACHE_DIR]
            jobs.append(Job(
                name=f"train_{tag}", wave=wave_id, dataset=ds, kind="train", priority=prio,
                vram_gb=tvram, ram_gb=tram, out_marker=done_j, cmd=tcmd,
            ))
            eval_ram = 20.0 if ds == "bdd100k" else 11.0
            pofa_j = os.path.join(odir, "eval_pofa.json")
            supp_j = os.path.join(odir, "eval_supplements.json")
            jobs.append(Job(
                name=f"pofa_{tag}", wave=wave_id, dataset=ds, kind="pofa", priority=prio - 1,
                vram_gb=11.0, ram_gb=eval_ram, out_marker=pofa_j, needs_done=done_j, needs_ckpt=ck,
                cmd=[PY, "-u", "scripts/eval_cross_family_pofa.py", "--ckpt", ck, "--dataset", ds,
                     "--batch_size", "64", "--eval_batch_size", "64", "--coco_workers", "8", "--out", pofa_j],
            ))
            jobs.append(Job(
                name=f"supp_{tag}", wave=wave_id, dataset=ds, kind="supp", priority=prio - 2,
                vram_gb=11.0, ram_gb=eval_ram, out_marker=supp_j, needs_done=done_j, needs_ckpt=ck,
                cmd=[PY, "-u", "scripts/eval_supplements.py", "--ckpt", ck, "--dataset", ds,
                     "--batch_size", "64", "--eval_batch_size", "64", "--coco_workers", "8", "--out", supp_j],
            ))

    # --- WAVE 4: Pure LayerNorm 0-BN Control (ConvNeXt-Tiny) 3-seed completion (s43, s44 on TiROD + BDD100K) ---
    wave4_specs = [
        ("convnext_bdd100k_s43", "bdd100k", 43,  9, 3, 23.0, 12.0, 59),
        ("convnext_bdd100k_s44", "bdd100k", 44,  9, 3, 23.0, 12.0, 58),
        ("convnext_tirod_s43",   "tirod",   43, 15, 5, 23.0,  9.0, 57),
        ("convnext_tirod_s44",   "tirod",   44, 15, 5, 23.0,  9.0, 56),
    ]
    for tag, ds, seed, ep, ee, tvram, tram, prio in wave4_specs:
        odir = os.path.join(BNFREE_ROOT, tag)
        ck = os.path.join(odir, "best.pt")
        done_j = os.path.join(odir, "done.json")
        eval_j = os.path.join(BNFREE_ROOT, f"eval_{tag}.json")
        jobs.append(Job(
            name=f"train_{tag}", wave=4, dataset=ds, kind="train", priority=prio,
            vram_gb=tvram, ram_gb=tram, out_marker=done_j,
            cmd=[PY, "-u", "scripts/train_cross_family.py",
                 "--family", "fasterrcnn_convnext_t", "--dataset", ds, "--imgsz", "640",
                 "--batch", "32", "--eval_batch", "64", "--epochs", str(ep), "--eval_every", str(ee),
                 "--photometric", "none", "--workers", "6", "--seed", str(seed),
                 "--u8_cache_dir", CACHE_DIR, "--out", odir, "--allow_overwrite"],
        ))
        jobs.append(Job(
            name=f"eval_{tag}", wave=4, dataset=ds, kind="bnfree_eval", priority=prio - 1,
            vram_gb=10.0, ram_gb=(18.0 if ds == "bdd100k" else 10.0),
            out_marker=eval_j, needs_done=done_j, needs_ckpt=ck,
            cmd=[PY, "-u", "scripts/eval_bnfree_control.py", "--ckpt", ck, "--dataset", ds,
                 "--eval_batch_size", "64", "--coco_workers", "8", "--out", eval_j],
        ))
    return jobs


def pack_snapshot(label: str) -> None:
    try:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import run_cross_family_pro6000 as M
        M.aggregate_summary(OUT_ROOT)
        M.pack_archive(OUT_ROOT, os.path.join(ROOT, "work", f"visage_overnight_{label}.tar.gz"), include_best_pt=False)
    except Exception as e:
        print(f"[WARN] pack_snapshot({label}) failed: {e}", flush=True)


def main() -> None:
    print(f"================ [WAVE 2+3+4 OVERNIGHT QUEUE] REGISTERED {time.strftime('%Y-%m-%d %H:%M:%S')} ================", flush=True)
    prefetch_wave234_weights()
    wait_for_wave1_complete()

    t0 = time.time()
    jobs = build_jobs()
    for j in jobs:
        if os.path.exists(j.out_marker) and (j.kind != "train" or os.path.exists(os.path.join(os.path.dirname(j.out_marker), "best.pt"))):
            j.status = "done"
            print(f"  [skip_done] {j.name}", flush=True)

    packed_waves: set[int] = set()
    last_hb = 0.0
    while True:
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
                        print(f"[RETRY] {j.name} rc={rc} after {dt:.0f}s (attempt {j.retries})", flush=True)
                    else:
                        j.status = "failed"
                        print(f"[FAIL] {j.name} rc={rc} after {dt:.0f}s", flush=True)

        # Pack incremental snapshot whenever a full wave finishes
        for w in (2, 3, 4):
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
        used_ram = get_cgroup_used_anon_gb()

        for j in sorted(pending, key=lambda x: -x.priority):
            if j.needs_done and not os.path.exists(j.needs_done):
                continue
            if j.needs_ckpt and not os.path.exists(j.needs_ckpt):
                continue
            if res_vram + j.vram_gb > MAX_VRAM_RESERVE_GB:
                continue
            if res_ram + j.ram_gb > MAX_RAM_RESERVE_GB:
                continue
            if free_vram < j.vram_gb + MIN_FREE_VRAM_GB and running:
                continue
            if used_ram + j.ram_gb > CGROUP_LIMIT_GB - 10.0:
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
            used_ram += j.ram_gb
            running.append(j)
            print(f"[LAUNCH W{j.wave}] {j.name} (pid={j.proc.pid}) | res_vram={res_vram:.0f}G res_ram={res_ram:.0f}G", flush=True)
            time.sleep(3.0)

        now = time.time()
        if now - last_hb >= 120.0:
            done_n = sum(1 for j in jobs if j.status == "done")
            fail_n = sum(1 for j in jobs if j.status == "failed")
            print(
                f"[HB-W234 {time.strftime('%H:%M:%S')}] done={done_n}/{len(jobs)} fail={fail_n} "
                f"running={[j.name for j in running]} | free_vram={get_free_vram_gb():.1f}G eff_ram={get_cgroup_used_anon_gb():.1f}/110G",
                flush=True,
            )
            last_hb = now
        time.sleep(5.0)

    subprocess.call(["rm", "-rf", CACHE_DIR])
    pack_snapshot("full_results")
    done_n = sum(1 for j in jobs if j.status == "done")
    fail_n = sum(1 for j in jobs if j.status == "failed")
    with open("/root/autodl-tmp/OVERNIGHT_ALL_DONE.flag", "w") as f:
        f.write(f"done={done_n}/{len(jobs)} fail={fail_n} elapsed_min={(time.time()-t0)/60.0:.1f}\n")
    print(f"================ [OVERNIGHT WAVE 2+3+4 ALL DONE] done={done_n}/{len(jobs)} fail={fail_n} in {(time.time()-t0)/60.0:.1f} min ================", flush=True)


if __name__ == "__main__":
    main()
