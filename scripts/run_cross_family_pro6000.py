# -*- coding: utf-8 -*-
"""Master Cross-Family Orchestrator for NVIDIA RTX PRO 6000 (96 GB VRAM) / AutoDL Server.

Saturates 96 GB Blackwell GPU across 5 new detector architectures + existing YOLO11n supplements:
  1. `fasterrcnn_r50_v2` : 2-stage RPN + RoIAlign CNN (ResNet50-FPN-v2, 43.7M, trainable BN)
  2. `rtdetr_l`          : Hybrid CNN-Transformer DETR (HGNetV2 BN + Transformer LN, 33.0M, NMS-free)
  3. `retinanet_r50_v2`  : 1-stage anchor-based Focal-Loss CNN (ResNet50-FPN-v2, 38.2M, trainable BN)
  4. `fcos_r50`          : 1-stage anchor-free ResNet50-FPN CNN (32.3M, trainable BN)
  5. `yolo11m`           : Within-family scale control (20.1M, ~8x YOLO11n)

Full 3-benchmark symmetry (`antmoving` R=320, `tirod` R=640, `bdd100k` R=640) + optional BDD100K
training brightness-augmentation interaction check (`--include_bdd_bright`) + ALL reviewer supplements
(TP/FP decomposition, 100% label-free B_unlab & N_ref ablation, Tent-N64, SAR-N64, MixNorm-AllBN-0.25,
AdaBN-AllBN, Mid/Late BN depth ablation, and heuristic Drift/Conf gates).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SHORT_FAM = {
    "fasterrcnn_r50_v2": "fasterrcnn",
    "rtdetr_l": "rtdetr",
    "retinanet_r50_v2": "retinanet",
    "fcos_r50": "fcos",
    "yolo11m": "yolo11m",
    "yolo11n": "yolo11n",
}

DEFAULT_TRAIN_CFG: dict[tuple[str, str], dict[str, Any]] = {
    # Optimized converged epochs + 96GB PRO 6000 batch sizes (eval_batch=64 on R=640, 128 on R=320)
    ("fasterrcnn_r50_v2", "antmoving"): {"imgsz": 320, "batch": 64, "eval_batch": 128, "epochs": 10, "eval_every": 5},
    ("rtdetr_l",          "antmoving"): {"imgsz": 320, "batch": 64, "eval_batch": 128, "epochs": 12, "eval_every": 4},
    ("retinanet_r50_v2",  "antmoving"): {"imgsz": 320, "batch": 64, "eval_batch": 128, "epochs": 10, "eval_every": 5},
    ("fcos_r50",          "antmoving"): {"imgsz": 320, "batch": 64, "eval_batch": 128, "epochs": 10, "eval_every": 5},
    ("yolo11m",           "antmoving"): {"imgsz": 320, "batch": 64, "eval_batch": 128, "epochs": 15, "eval_every": 5},
    # TiROD R=640 (2,070 train imgs)
    ("fasterrcnn_r50_v2", "tirod"):     {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 15, "eval_every": 5},
    ("rtdetr_l",          "tirod"):     {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 18, "eval_every": 6},
    ("retinanet_r50_v2",  "tirod"):     {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 15, "eval_every": 5},
    ("fcos_r50",          "tirod"):     {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 15, "eval_every": 5},
    ("yolo11m",           "tirod"):     {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 18, "eval_every": 6},
    # BDD100K R=640 (10,003 train imgs = 313 steps/ep -> 9 ep = 2,817 steps, 12 ep = 3,756 steps)
    ("fasterrcnn_r50_v2", "bdd100k"):   {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 9,  "eval_every": 3},
    ("rtdetr_l",          "bdd100k"):   {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 12, "eval_every": 4},
    ("retinanet_r50_v2",  "bdd100k"):   {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 9,  "eval_every": 3},
    ("fcos_r50",          "bdd100k"):   {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 9,  "eval_every": 3},
    ("yolo11m",           "bdd100k"):   {"imgsz": 640, "batch": 32, "eval_batch": 64, "epochs": 15, "eval_every": 5},
}

YOLO11N_REF_CKPTS: dict[str, dict[int, str]] = {
    "antmoving": {
        42: "runs/p2_pretrained/rgb_full_s42/best.pt",
        43: "runs/p2_pretrained/rgb_full_s43/best.pt",
        44: "runs/p2_pretrained/rgb_full_s44/best.pt",
    },
    "tirod": {
        42: "runs/p2_tirod_sanity_v3/pre640_ep20/best.pt",
        43: "runs/p2_tirod_sanity_v3/pre640_ep20_s43/best.pt",
        44: "runs/p2_tirod_sanity_v3/pre640_ep20_s44/best.pt",
    },
    "bdd100k": {
        42: "runs/p2_bdd100k_r640/pre640_none_s42/best.pt",
        43: "runs/p2_bdd100k_r640/pre640_none_s43/best.pt",
        44: "runs/p2_bdd100k_r640/pre640_none_s44/best.pt",
    },
}


def _prefetch_pretrained(families: list[str]) -> None:
    os.makedirs(os.path.join(ROOT, "work", "pretrained"), exist_ok=True)
    for fname, url in [
        ("rtdetr-l.pt", "https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-l.pt"),
        ("yolo11m.pt", "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m.pt"),
    ]:
        need = (fname == "rtdetr-l.pt" and "rtdetr_l" in families) or (fname == "yolo11m.pt" and "yolo11m" in families)
        if not need:
            continue
        dst = os.path.join(ROOT, "work", "pretrained", fname)
        if not os.path.exists(dst):
            print(f"[prefetch] Downloading {url} -> {dst}", flush=True)
            urllib.request.urlretrieve(url, dst)
        print(f"[prefetch] {fname} ready ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)

    import torchvision.models.detection as det
    if "fasterrcnn_r50_v2" in families:
        from torchvision.models.detection.faster_rcnn import FasterRCNN_ResNet50_FPN_V2_Weights
        print("[prefetch] Caching FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT...", flush=True)
        _ = det.fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    if "retinanet_r50_v2" in families:
        from torchvision.models.detection.retinanet import RetinaNet_ResNet50_FPN_V2_Weights
        print("[prefetch] Caching RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT...", flush=True)
        _ = det.retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT)
    if "fcos_r50" in families:
        from torchvision.models.detection.fcos import FCOS_ResNet50_FPN_Weights
        print("[prefetch] Caching FCOS_ResNet50_FPN_Weights.DEFAULT...", flush=True)
        _ = det.fcos_resnet50_fpn(weights=FCOS_ResNet50_FPN_Weights.DEFAULT)
    print("[prefetch] All requested pretrained weights ready.", flush=True)


def _clean_stale_lock(run_dir: str) -> None:
    lp = os.path.join(run_dir, ".run.lock")
    if not os.path.exists(lp):
        return
    try:
        pid = int(open(lp, encoding="utf-8").read().strip())
        os.kill(pid, 0)
    except Exception:
        try:
            os.remove(lp)
        except OSError:
            pass


def _make_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    return env


def _run_subprocess(cmd: list[str], log_path: str, tag: str) -> dict[str, Any]:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {tag} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        lf.write("CMD: " + " ".join(cmd) + "\n")
        lf.flush()
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_make_env())
    wall = round(time.time() - t0, 1)
    status = "ok" if rc == 0 else f"failed(rc={rc})"
    print(f"  [{status}] {tag} ({wall}s) -> {log_path}", flush=True)
    return {"tag": tag, "rc": rc, "status": status, "wall_s": wall, "log": log_path}


def _train_one(job: dict[str, Any], workers: int, u8_cache_dir: str | None = None) -> dict[str, Any]:
    out_dir = job["out_dir"]
    best_pt = os.path.join(out_dir, "best.pt")
    done_js = os.path.join(out_dir, "done.json")
    last_pt = os.path.join(out_dir, "last.pt")
    if os.path.exists(best_pt) and (os.path.exists(done_js) or os.path.exists(last_pt)):
        print(f"  [skip_done] train {job['tag']}", flush=True)
        return {"tag": job["tag"], "rc": 0, "status": "skipped_done", "wall_s": 0.0}
    _clean_stale_lock(out_dir)
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "train_cross_family.py"),
        "--family", job["family"],
        "--dataset", job["dataset"],
        "--imgsz", str(job["imgsz"]),
        "--batch", str(job["batch"]),
        "--eval_batch", str(job["eval_batch"]),
        "--epochs", str(job["epochs"]),
        "--eval_every", str(job["eval_every"]),
        "--photometric", job.get("photometric", "none"),
        "--workers", str(workers),
        "--seed", str(job["seed"]),
        "--out", out_dir,
        "--allow_overwrite",
    ]
    if u8_cache_dir:
        cmd += ["--u8_cache_dir", u8_cache_dir]
    log_path = os.path.join(os.path.dirname(out_dir), "logs", f"train_{job['tag']}.log")
    return _run_subprocess(cmd, log_path, f"train_{job['tag']}")


def _eval_one(job: dict[str, Any], coco_workers: int, run_pofa: bool, run_supp: bool) -> dict[str, Any]:
    out_dir = job["out_dir"]
    ckpt = job["ckpt_path"]
    if not os.path.exists(ckpt):
        return {"tag": job["tag"], "rc": 1, "status": "missing_ckpt", "wall_s": 0.0}
    os.makedirs(out_dir, exist_ok=True)
    # Use full configured eval_bs (e.g. 64 on PRO 6000 96GB; only cap on <=24GB GPUs)
    try:
        import torch
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 24.0
    except Exception:
        vram_gb = 24.0
    cap_bs = 64 if vram_gb >= 48.0 else 32
    eval_bs = min(job["eval_bs"], cap_bs) if job["dataset"] in ("bdd100k", "tirod") else job["eval_bs"]
    stat_bs = min(eval_bs, 64 if vram_gb >= 48.0 else 32)
    recs = []
    if run_pofa:
        pofa_json = os.path.join(out_dir, "eval_pofa.json")
        if os.path.exists(pofa_json):
            print(f"  [skip_done] pofa {job['tag']}", flush=True)
        else:
            cmd = [
                sys.executable, os.path.join(ROOT, "scripts", "eval_cross_family_pofa.py"),
                "--ckpt", ckpt,
                "--dataset", job["dataset"],
                "--batch_size", str(stat_bs),
                "--eval_batch_size", str(eval_bs),
                "--coco_workers", str(coco_workers),
                "--out", pofa_json,
            ]
            log_p = os.path.join(os.path.dirname(out_dir), "logs", f"pofa_{job['tag']}.log")
            recs.append(_run_subprocess(cmd, log_p, f"pofa_{job['tag']}"))
    if run_supp:
        supp_json = os.path.join(out_dir, "eval_supplements.json")
        if os.path.exists(supp_json):
            print(f"  [skip_done] supp {job['tag']}", flush=True)
        else:
            cmd = [
                sys.executable, os.path.join(ROOT, "scripts", "eval_supplements.py"),
                "--ckpt", ckpt,
                "--dataset", job["dataset"],
                "--batch_size", str(stat_bs),
                "--eval_batch_size", str(eval_bs),
                "--coco_workers", str(coco_workers),
                "--out", supp_json,
            ]
            log_s = os.path.join(os.path.dirname(out_dir), "logs", f"supp_{job['tag']}.log")
            recs.append(_run_subprocess(cmd, log_s, f"supp_{job['tag']}"))
    rc = max([r["rc"] for r in recs], default=0)
    return {"tag": job["tag"], "rc": rc, "status": "ok" if rc == 0 else "failed", "steps": recs}


def aggregate_summary(out_root: str) -> dict[str, Any]:
    """Aggregate all completed `eval_pofa.json` and `eval_supplements.json` into a clean summary."""
    pofa_files = []
    supp_files = []
    for dp, _, fns in os.walk(out_root):
        if "eval_pofa.json" in fns:
            pofa_files.append(os.path.join(dp, "eval_pofa.json"))
        if "eval_supplements.json" in fns:
            supp_files.append(os.path.join(dp, "eval_supplements.json"))

    def _group_key(d: dict[str, Any], fp: str) -> str:
        run_tag = os.path.basename(os.path.dirname(fp))
        fam = d["family"]
        ds = d["dataset"]
        imgsz = d.get("imgsz", "?")
        aug = "+bright" if "_bright_" in run_tag else ""
        return f"{fam}{aug} / {ds} / R{imgsz}"

    by_group: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    geom_rows = []
    for fp in sorted(pofa_files):
        d = json.load(open(fp, encoding="utf-8"))
        fam = d["family"]
        ds = d["dataset"]
        imgsz = d.get("imgsz", "?")
        g = d["geometry"]
        geom_rows.append({
            "family": fam, "dataset": ds, "imgsz": imgsz, "ckpt": os.path.basename(os.path.dirname(fp)),
            "cond_A5": g["cond_A5"], "cond_A3": g["cond_A3"],
            "theta_min_5ax": g["theta_min_5ax_deg"], "theta_min_3ax": g["theta_min_3ax_deg"],
        })
        gk = _group_key(d, fp)
        for tname, tr in d["targets"].items():
            by_group[gk].append({"dataset": ds, "target": tname, "ckpt": os.path.basename(os.path.dirname(fp)), **tr})

    def _agg_policy(rows: list[dict], getter) -> dict[str, Any]:
        vals = [getter(r) for r in rows]
        dt = [v[0] for v in vals]
        ds = [v[1] for v in vals]
        wc = [v[2] for v in vals]
        neg = sum(1 for x in dt if x < 0.0)
        viol = sum(1 for s, w in zip(ds, wc) if s < -1.5 or w < -1.5)
        return {
            "n": len(rows),
            "d_tgt": round(float(np.mean(dt)), 3),
            "d_src": round(float(np.mean(ds)), 3),
            "wc": round(float(np.mean(wc)), 3),
            "neg": int(neg),
            "viol": int(viol),
        }

    family_tables: dict[str, Any] = {}
    for grp, rows in sorted(by_group.items()):
        family_tables[grp] = {
            "n_evals": len(rows),
            "pofa_v1": _agg_policy(rows, lambda r: (r["policies"]["pofa_v1"]["d_tgt_pp"], r["policies"]["pofa_v1"]["d_src_pp"], r["policies"]["pofa_v1"]["worst_cls_delta_pp"])),
            "phys_gate_025": _agg_policy(rows, lambda r: (r["policies"]["phys_gate_025"]["d_tgt_pp"], r["policies"]["phys_gate_025"]["d_src_pp"], r["policies"]["phys_gate_025"]["worst_cls_delta_pp"])),
            "phys_gate_050": _agg_policy(rows, lambda r: (r["policies"]["phys_gate_050"]["d_tgt_pp"], r["policies"]["phys_gate_050"]["d_src_pp"], r["policies"]["phys_gate_050"]["worst_cls_delta_pp"])),
            "out_only": _agg_policy(rows, lambda r: (r["policies"]["out_only_uncond"]["d_tgt_pp"], r["policies"]["out_only_uncond"]["d_src_pp"], r["policies"]["out_only_uncond"]["worst_cls_delta_pp"])),
            "n64_a025": _agg_policy(rows, lambda r: (r["n64_evals"]["m1_m2_interp_a025"]["d_tgt_pp"], r["n64_evals"]["m1_m2_interp_a025"]["d_src_pp"], r["n64_evals"]["m1_m2_interp_a025"]["worst_cls_delta_pp"])),
            "n64_std_bn": _agg_policy(rows, lambda r: (r["n64_evals"]["m1_m2_std_bn"]["d_tgt_pp"], r["n64_evals"]["m1_m2_std_bn"]["d_src_pp"], r["n64_evals"]["m1_m2_std_bn"]["worst_cls_delta_pp"])),
            "dua_n64": _agg_policy(rows, lambda r: (r["dua_n64"]["d_tgt_pp"], r["dua_n64"]["d_src_pp"], r["dua_n64"]["worst_cls_delta_pp"])),
            "safe_oracle": _agg_policy(rows, lambda r: (r["safe_oracle"]["oracle_d_tgt_pp"], r["safe_oracle"]["oracle_d_src_pp"], 0.0)),
            "oracle_outcomes": dict(collections.Counter(r["safe_oracle"]["pofa_outcome"] for r in rows)),
        }

    supp_by_grp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for fp in sorted(supp_files):
        d = json.load(open(fp, encoding="utf-8"))
        gk = _group_key(d, fp)
        for tname, tr in d["targets"].items():
            supp_by_grp[gk].append(tr)
    extra_tables = {}
    for grp, rows in sorted(supp_by_grp.items()):
        tb = {
            "tent_n64": _agg_policy(rows, lambda r: (r["grad_tta"]["tent_n64"]["d_tgt_pp"], r["grad_tta"]["tent_n64"]["d_src_pp"], r["grad_tta"]["tent_n64"]["worst_cls_delta_pp"])),
            "sar_n64": _agg_policy(rows, lambda r: (r["grad_tta"]["sar_n64"]["d_tgt_pp"], r["grad_tta"]["sar_n64"]["d_src_pp"], r["grad_tta"]["sar_n64"]["worst_cls_delta_pp"])),
        }
        if all("depth_and_mixnorm" in r and "mixnorm_allbn_a025" in r["depth_and_mixnorm"] for r in rows):
            for dk in ("mixnorm_allbn_a025", "adabn_allbn_a100", "mid2_bn_a025", "late2_bn_a025"):
                tb[dk] = _agg_policy(rows, lambda r, k=dk: (r["depth_and_mixnorm"][k]["d_tgt_pp"], r["depth_and_mixnorm"][k]["d_src_pp"], r["depth_and_mixnorm"][k]["worst_cls_delta_pp"]))
        extra_tables[grp] = tb

    summary = {
        "n_pofa_files": len(pofa_files),
        "n_supp_files": len(supp_files),
        "safety_violation_rule": "d_src_pp < -1.5 or worst_cls_delta_pp < -1.5",
        "geometry_rows": geom_rows,
        "family_policy_summary": family_tables,
        "extra_baselines_summary": extra_tables,
    }
    json_path = os.path.join(out_root, "cross_family_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = ["# Cross-Family VISAGE Summary\n", "## 1. Fisher-Rao Geometry\n",
             "| Family | Dataset | Res | Run | cond(A5) | cond(A3) | theta_min(A5,B) | theta_min(A3,B) |",
             "|---|---|---:|---|---:|---:|---:|---:|"]
    for g in geom_rows:
        lines.append(f"| {g['family']} | {g['dataset']} | {g['imgsz']} | {g['ckpt']} | {g['cond_A5']:.2f} | {g['cond_A3']:.2f} | {g['theta_min_5ax']}° | {g['theta_min_3ax']}° |")

    lines.append("\n## 2. Zero-Retuning Policy & External TTA Comparison\n")
    lines.append("> Safety violation (`Viol`): `d_src < -1.5 pp` or `wc < -1.5 pp`. Grouped strictly by `(family[+bright], dataset, resolution)`.\n")
    lines.append("| Group (Family / Dataset / Res) | Policy | N | d_tgt (pp) | d_src (pp) | wc (pp) | Neg | Viol |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    all_grps = sorted(set(family_tables) | set(extra_tables))
    for grp in all_grps:
        if grp in family_tables:
            tbl = family_tables[grp]
            for pol in ("pofa_v1", "phys_gate_025", "phys_gate_050", "out_only", "n64_a025", "n64_std_bn", "dua_n64", "safe_oracle"):
                m = tbl[pol]
                lines.append(f"| {grp} | {pol} | {m['n']} | {m['d_tgt']:+.3f} | {m['d_src']:+.3f} | {m['wc']:+.3f} | {m['neg']}/{m['n']} | {m['viol']} |")
        if grp in extra_tables:
            for pol, m in extra_tables[grp].items():
                lines.append(f"| {grp} | {pol} | {m['n']} | {m['d_tgt']:+.3f} | {m['d_src']:+.3f} | {m['wc']:+.3f} | {m['neg']}/{m['n']} | {m['viol']} |")

    md_path = os.path.join(out_root, "cross_family_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[SUMMARY] Wrote {json_path} and {md_path}", flush=True)
    return summary


def pack_archive(out_root: str, out_tar: str, include_best_pt: bool = False) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_tar)), exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for dp, _, fns in os.walk(out_root):
            for fn in fns:
                if fn == "last.pt":
                    continue
                if fn == "best.pt" and not include_best_pt:
                    continue
                fp = os.path.join(dp, fn)
                tf.add(fp, arcname=os.path.relpath(fp, out_root))
    print(f"[ARCHIVE] Created {out_tar} ({os.path.getsize(out_tar)/1e6:.1f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="fasterrcnn_r50_v2,rtdetr_l,retinanet_r50_v2,fcos_r50,yolo11m")
    ap.add_argument("--datasets", default="bdd100k,tirod,antmoving")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--include_bdd_bright", action="store_true",
                    help="Also train photometric=brightness controls on BDD100K for fasterrcnn_r50_v2 and rtdetr_l")
    ap.add_argument("--out_root", default=os.path.join(ROOT, "runs", "cross_family_pro6000"))
    ap.add_argument("--max_parallel", type=int, default=3)
    ap.add_argument("--eval_parallel", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--coco_workers", type=int, default=12)
    ap.add_argument("--u8_cache_dir", default="/root/autodl-tmp/cache_u8",
                    help="Shared uint8 memmap cache dir for bit-identical zero-decode training")
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--skip_pofa", action="store_true")
    ap.add_argument("--skip_supplements", action="store_true")
    ap.add_argument("--also_eval_yolo_supplements", action="store_true")
    ap.add_argument("--archive_out", default=None)
    ap.add_argument("--archive_include_ckpts", action="store_true")
    args = ap.parse_args()

    families = [x.strip() for x in args.families.split(",") if x.strip()]
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    os.makedirs(args.out_root, exist_ok=True)

    t0 = time.time()
    print(
        f"================ PRO 6000 CROSS-FAMILY MASTER SUITE ================\n"
        f"  families={families} | datasets={datasets} | seeds={seeds}\n"
        f"  out_root={args.out_root} | max_parallel={args.max_parallel} | eval_parallel={args.eval_parallel}",
        flush=True,
    )

    if not args.skip_train:
        _prefetch_pretrained(families)

    jobs = []
    for ds in datasets:
        for fam in families:
            cfg = DEFAULT_TRAIN_CFG[(fam, ds)]
            sf = SHORT_FAM[fam]
            for s in seeds:
                tag = f"{sf}_{ds}_s{s}"
                out_dir = os.path.join(args.out_root, tag)
                jobs.append({
                    "tag": tag, "family": fam, "dataset": ds, "seed": s,
                    "photometric": "none", "out_dir": out_dir,
                    "ckpt_path": os.path.join(out_dir, "best.pt"),
                    "eval_bs": cfg["eval_batch"], **cfg,
                })
            if args.include_bdd_bright and ds == "bdd100k" and fam in ("fasterrcnn_r50_v2", "rtdetr_l"):
                for s in seeds:
                    tag = f"{sf}_{ds}_bright_s{s}"
                    out_dir = os.path.join(args.out_root, tag)
                    jobs.append({
                        "tag": tag, "family": fam, "dataset": ds, "seed": s,
                        "photometric": "brightness", "out_dir": out_dir,
                        "ckpt_path": os.path.join(out_dir, "best.pt"),
                        "eval_bs": cfg["eval_batch"], **cfg,
                    })

    if (not args.skip_train) and ((not args.skip_pofa) or (not args.skip_supplements)) and (not args.also_eval_yolo_supplements):
        # Pipelined per-model execution: as soon as a model finishes training, it immediately proceeds
        # to POFA + Supplements in the same worker slot (eliminates Stage-1/Stage-2 idle barrier while
        # strictly capping active GPU processes at max_parallel to prevent VRAM OOM).
        print(
            f"\n--- PIPELINED TRAIN -> EVAL ({len(jobs)} models, max_parallel={args.max_parallel}, "
            f"u8_cache={args.u8_cache_dir}) ---",
            flush=True,
        )

        def _train_then_eval(j: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
            tr = _train_one(j, args.workers, args.u8_cache_dir)
            if tr["rc"] != 0:
                return tr, None
            ev = _eval_one(
                j, args.coco_workers,
                run_pofa=(not args.skip_pofa),
                run_supp=(not args.skip_supplements),
            )
            return tr, ev

        with ThreadPoolExecutor(max_workers=max(1, args.max_parallel)) as ex:
            futs = [ex.submit(_train_then_eval, j) for j in jobs]
            pair_res = [f.result() for f in as_completed(futs)]
        failed_t = [tr for tr, _ in pair_res if tr["rc"] != 0]
        failed_e = [ev for _, ev in pair_res if ev is not None and ev["rc"] != 0]
        if failed_t:
            print(f"[WARN] {len(failed_t)} training jobs failed: {failed_t}", flush=True)
        if failed_e:
            print(f"[WARN] {len(failed_e)} eval jobs failed: {failed_e}", flush=True)
    else:
        if not args.skip_train:
            print(f"\n--- STAGE 1: TRAINING ({len(jobs)} jobs, max_parallel={args.max_parallel}, u8_cache={args.u8_cache_dir}) ---", flush=True)
            with ThreadPoolExecutor(max_workers=max(1, args.max_parallel)) as ex:
                futs = [ex.submit(_train_one, j, args.workers, args.u8_cache_dir) for j in jobs]
                train_res = [f.result() for f in as_completed(futs)]
            failed = [r for r in train_res if r["rc"] != 0]
            if failed:
                print(f"[WARN] {len(failed)} training jobs failed: {failed}", flush=True)

        eval_jobs = list(jobs)
        if args.also_eval_yolo_supplements:
            for ds in datasets:
                for s in seeds:
                    rel_ck = YOLO11N_REF_CKPTS.get(ds, {}).get(s)
                    if rel_ck:
                        ck_abs = os.path.join(ROOT, rel_ck)
                        if os.path.exists(ck_abs):
                            eval_jobs.append({
                                "tag": f"yolo11n_{ds}_s{s}", "family": "yolo11n", "dataset": ds, "seed": s,
                                "out_dir": os.path.join(args.out_root, f"yolo11n_{ds}_s{s}"),
                                "ckpt_path": ck_abs, "eval_bs": 64, "only_supp": True,
                            })

        if (not args.skip_pofa) or (not args.skip_supplements):
            print(f"\n--- STAGE 2: EVALUATION ({len(eval_jobs)} models, eval_parallel={args.eval_parallel}) ---", flush=True)
            with ThreadPoolExecutor(max_workers=max(1, args.eval_parallel)) as ex:
                futs = [
                    ex.submit(
                        _eval_one, j, args.coco_workers,
                        run_pofa=(not args.skip_pofa) and (not j.get("only_supp", False)),
                        run_supp=(not args.skip_supplements),
                    )
                    for j in eval_jobs
                ]
                eval_res = [f.result() for f in as_completed(futs)]
            failed_e = [r for r in eval_res if r["rc"] != 0]
            if failed_e:
                print(f"[WARN] {len(failed_e)} eval jobs failed: {failed_e}", flush=True)

    aggregate_summary(args.out_root)
    if args.archive_out:
        pack_archive(args.out_root, args.archive_out, include_best_pt=args.archive_include_ckpts)
    print(f"\n================ ALL DONE in {(time.time() - t0)/60.0:.1f} min ================", flush=True)


if __name__ == "__main__":
    main()
