#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the full Stage-1 IROR Oracle Ceiling & Falsification Suite across AntMoving, TiROD, and BDD100K.

Memory/VRAM safe: runs checkpoints strictly one at a time, skips already-completed JSONs, and
auto-generates a consolidated Go/No-Go Markdown table summarizing complementarity, WBF vs
Equal-Pass Input TTA, non-cheating AP50:95 oracles, and rescued-cluster trajectory AUROC.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def _default_jobs(out_root: str) -> list[dict]:
    jobs = [
        # 1. AntMoving (4 diagnostic operating points)
        {
            "tag": "yolo11n_antmoving_r160_s42",
            "dataset": "antmoving",
            "targets": "venue_exploratory",
            "ckpt": os.path.join(ROOT, "runs", "p2_pretrained", "rgb_full_s42", "best.pt"),
            "bs": 32, "ebs": 64,
        },
        {
            "tag": "yolo11m_antmoving_s44_local",
            "dataset": "antmoving",
            "targets": "venue_exploratory",
            "ckpt": os.path.join(ROOT, "runs", "cross_family_local4090", "yolo11m_antmoving_s44", "best.pt"),
            "bs": 24, "ebs": 48,
        },
        # 2. TiROD (public real-world low-light + negative-transfer benchmark: 4 key regimes)
        {
            "tag": "yolo11n_tirod_s42",
            "dataset": "tirod",
            "targets": "venue_low,Low_Rain,venue_high,Low_Fog",
            "ckpt": os.path.join(ROOT, "runs", "p2_tirod_sanity_v3", "pre640_ep20", "best.pt"),
            "bs": 16, "ebs": 32,
        },
        # 3. BDD100K (public real-world night + night_rainy + synth dark controls: 4 key regimes)
        {
            "tag": "yolo11n_bdd100k_s42",
            "dataset": "bdd100k",
            "targets": "venue_night,night_rainy,id_test_synth_dark_055,synth_dark035_warm",
            "ckpt": os.path.join(ROOT, "runs", "p2_bdd100k_r640", "pre640_none_s42", "best.pt"),
            "bs": 16, "ebs": 32,
        },
    ]
    # Optionally include PRO 6000 cross-family checkpoints if present locally/cloud
    for tag, ds, tgts, rel in [
        ("yolo11m_antmoving_s42", "antmoving", "venue_exploratory", "runs/cross_family_pro6000/yolo11m_antmoving_s42/best.pt"),
        ("yolo11n_antmoving_r320_s42", "antmoving", "venue_exploratory", "runs/cross_family_pro6000/yolo11n_antmoving_r320_s42/best.pt"),
        ("rtdetr_bdd100k_s42", "bdd100k", "venue_night,id_test_synth_dark_055", "runs/cross_family_pro6000/rtdetr_bdd100k_s42/best.pt"),
        ("fasterrcnn_bdd100k_s42", "bdd100k", "venue_night,id_test_synth_dark_055", "runs/cross_family_pro6000/fasterrcnn_bdd100k_s42/best.pt"),
        ("yolo11m_bdd100k_s42", "bdd100k", "venue_night,id_test_synth_dark_055", "runs/cross_family_pro6000/yolo11m_bdd100k_s42/best.pt"),
    ]:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            jobs.append({"tag": tag, "dataset": ds, "targets": tgts, "ckpt": p, "bs": 16, "ebs": 32})
    for j in jobs:
        j["out"] = os.path.join(out_root, f"{j['tag']}.json")
    return jobs


def summarize_suite(out_root: str, md_out: str) -> None:
    files = sorted(f for f in os.listdir(out_root) if f.endswith(".json"))
    lines = [
        "# Stage-1 IROR Oracle Ceiling & Falsification Report\n",
        f"> Generated: `{time.strftime('%Y-%m-%d %H:%M:%S')}` | Strict disjoint N=64 calibration vs test eval | Non-cheating oracles (all FPs retained).\n",
        "## 1. AP50:95 Ceilings vs. Single-State, Equal-Pass Input TTA, and Multi-State WBF\n",
        "| Run | Regime | Keep | Best-1 | TTA6-WBF | MS6-WBF | MS9-WBF | PhysInv | Orac-Rescore | Orac-TTA6 | Orac-MS9-WBF | Orac-MS9-Best | Δ(MS6-Best1) | Δ(MS6-TTA6) | Δ(Orac-MS9) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    comp_lines = [
        "\n## 2. Recall@0.25 Complementarity & Newly-Rescued Cluster Trajectory Separability (Image-Grouped 5-Fold CV)\n",
        "| Run | Regime | R_keep | R_Best1 | R_TTA6 | R_All9 | Int-Only (not TTA6) | Rescued N (TP/FP) | CV-AUC `s_max` | CV-AUC `s_mean` | **CV-AUC Full Traj** | ΔAUC |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for fn in files:
        d = json.load(open(os.path.join(out_root, fn), encoding="utf-8"))
        tag = fn[:-5]
        for tn, tv in d["targets"].items():
            sm = tv["summary"]
            pinv = tv["state_aps"]["phys_inv"]["AP50_95"]
            lines.append(
                f"| `{tag}` | `{tn}` | {sm['keep_ap']:.2f} | {sm['best_single_ap']:.2f} ({sm['best_single_state']}) | "
                f"{sm['input_tta6_wbf_ap']:.2f} | {sm['multistate6_wbf_ap']:.2f} | {sm['multistate9_wbf_ap']:.2f} | {pinv:.2f} | "
                f"{sm['oracle_rescore_keep_ap']:.2f} | {sm['oracle_tta6_wbf_rank_ap']:.2f} | {sm['oracle_ms9_wbf_rank_ap']:.2f} | "
                f"{sm['oracle_ms9_bestbox_rank_ap']:.2f} | {sm['gap_ms6_wbf_vs_best_single_pp']:+.2f} | "
                f"{sm['gap_ms6_wbf_vs_tta6_wbf_pp']:+.2f} | {sm['gap_orac9_wbf_vs_ms9_wbf_pp']:+.2f} |"
            )
            c25 = tv["complementarity"]["conf_0.250"]
            tr = tv["trajectory_separability"].get("rescued_clusters_s0lt25_smaxge25", {})
            a_max = (tr.get("cv_smax_only") or {}).get("cv_auroc")
            a_wbf = (tr.get("cv_wbf_smean_only") or {}).get("cv_auroc")
            a_full = (tr.get("cv_full_trajectory") or {}).get("cv_auroc")
            d_auc = f"{(a_full - a_max):+.4f}" if (a_full is not None and a_max is not None) else "n/a"
            comp_lines.append(
                f"| `{tag}` | `{tn}` | {c25['R_keep_pct']:.1f}% | {c25['R_best_single_pct']:.1f}% | "
                f"{c25['R_union_tta6_pct']:.1f}% | {c25['R_union_all9_pct']:.1f}% | "
                f"+{c25['internal_only_not_in_tta6_pct']:.1f}% ({c25['internal_only_not_in_tta6_cnt']}) | "
                f"{tr.get('n',0)} ({tr.get('n_tp',0)}/{tr.get('n_fp',0)}) | "
                f"{a_max if a_max is not None else 'n/a'} | {a_wbf if a_wbf is not None else 'n/a'} | "
                f"**{a_full if a_full is not None else 'n/a'}** | {d_auc} |"
            )
    os.makedirs(os.path.dirname(os.path.abspath(md_out)), exist_ok=True)
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines + comp_lines) + "\n")
    print(f"[REPORT] Wrote {md_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=os.path.join(ROOT, "runs", "iror_stage1_oracle"))
    ap.add_argument("--md_out", default=os.path.join(ROOT, "reports", "iror_stage1", "IROR_STAGE1_ORACLE_REPORT.md"))
    ap.add_argument("--coco_workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out_root, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    for j in _default_jobs(args.out_root):
        if not os.path.exists(j["ckpt"]):
            print(f"[MISS] {j['tag']}: {j['ckpt']}", flush=True)
            continue
        if os.path.exists(j["out"]):
            print(f"[SKIP] {j['tag']} (already exists)", flush=True)
            continue
        cmd = [
            PY, os.path.join(ROOT, "scripts", "eval_iror_oracle.py"),
            "--ckpt", j["ckpt"], "--dataset", j["dataset"],
            "--targets", j["targets"], "--batch_size", str(j["bs"]),
            "--eval_batch_size", str(j["ebs"]), "--coco_workers", str(args.coco_workers),
            "--out", j["out"],
        ]
        print(f"[RUN] {j['tag']} ({j['dataset']}: {j['targets']})", flush=True)
        rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        if rc != 0:
            print(f"[WARN] {j['tag']} failed with rc={rc}", flush=True)

    summarize_suite(args.out_root, args.md_out)


if __name__ == "__main__":
    main()
