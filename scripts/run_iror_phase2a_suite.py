#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run Phase 2A Blind Source-Only IROR Scorer + 3-Way Physical Input Inversion Suite.

Sequential, resumable, memory/VRAM safe (<5 GB RAM, <5 GiB VRAM). Auto-generates
`reports/iror_phase2a/IROR_PHASE2A_REPORT.md` comparing REAL COCO AP50:95 across:
  - Keep, Best-1
  - 3-Way Physical Input Controls (img_mean_luma_comp vs classic_rgb_wb vs phys_inv_net_u3)
  - Equal-Budget 6-Pass Input TTA (TTA6-WBF & TTA6-Scored)
  - Equal-Budget 6-Pass IROR (MS6-WBF, IROR-MS6-Scored, IROR-MS6-Blend, IROR-MS6-GeoBox)
  - GT-Assisted Oracle Reference (Oracle-MS6-WBF)
  on BOTH clean `source_id_test` and ALL target regimes across AntMoving, TiROD, and BDD100K.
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


def _jobs(out_root: str) -> list[dict]:
    specs = [
        # 1. AntMoving R=160 (3 seeds!) + YOLO11m s44
        ("yolo11n_antmoving_r160_s42", "antmoving", "venue_exploratory", r"runs\p2_pretrained\rgb_full_s42\best.pt", 32, 64),
        ("yolo11n_antmoving_r160_s43", "antmoving", "venue_exploratory", r"runs\p2_pretrained\rgb_full_s43\best.pt", 32, 64),
        ("yolo11n_antmoving_r160_s44", "antmoving", "venue_exploratory", r"runs\p2_pretrained\rgb_full_s44\best.pt", 32, 64),
        ("yolo11m_antmoving_s44_local", "antmoving", "venue_exploratory", r"runs\cross_family_local4090\yolo11m_antmoving_s44\best.pt", 24, 48),
        # 2. TiROD R=640 (3 seeds! public real-world benchmark)
        ("yolo11n_tirod_s42", "tirod", "venue_low,Low_Rain,venue_high,Low_Fog", r"runs\p2_tirod_sanity_v3\pre640_ep20\best.pt", 16, 32),
        ("yolo11n_tirod_s43", "tirod", "venue_low,Low_Rain,venue_high,Low_Fog", r"runs\p2_tirod_sanity_v3\pre640_ep20_s43\best.pt", 16, 32),
        ("yolo11n_tirod_s44", "tirod", "venue_low,Low_Rain,venue_high,Low_Fog", r"runs\p2_tirod_sanity_v3\pre640_ep20_s44\best.pt", 16, 32),
        # 3. BDD100K R=640 (s42, public real-world driving benchmark)
        ("yolo11n_bdd100k_s42", "bdd100k", "venue_night,night_rainy,id_test_synth_dark_055,synth_dark035_warm", r"runs\p2_bdd100k_r640\pre640_none_s42\best.pt", 16, 32),
    ]
    out = []
    for tag, ds, tgts, rel, bs, ebs in specs:
        out.append({
            "tag": tag, "dataset": ds, "targets": tgts,
            "ckpt": os.path.join(ROOT, rel), "bs": bs, "ebs": ebs,
            "out": os.path.join(out_root, f"{tag}.json"),
        })
    return out


def summarize_phase2a(out_root: str, md_out: str) -> None:
    files = sorted(f for f in os.listdir(out_root) if f.endswith(".json"))
    lines = [
        "# Phase 2A: Blind Source-Only IROR Scorer & Physical Input Inversion Hard Controls\n",
        f"> Generated: `{time.strftime('%Y-%m-%d %H:%M:%S')}` | ZERO target labels used | Strict equal-budget 6-pass comparison (`TTA6` vs `MS6`) | REAL `pycocotools` COCO `AP50:95`.\n",
        "## 1. Equal-Budget 6-Pass Real COCO AP50:95 Comparison (Blind Zero-Target-Label Deployment)\n",
        "| Run | Regime | Keep | Best-1 | TTA6-WBF | TTA6-Scor | MS6-WBF | **IROR-Scor** | **IROR-Blend** | **IROR-GeoBox** | Orac-MS6 | Δ(IROR-Keep) | Δ(IROR-MS6WBF) | Δ(IROR-TTA6Scor) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    phys_lines = [
        "\n## 2. Three-Way Physical Input Inversion Hard Controls (1 Forward Pass, Zero Model Weight/BN Change)\n",
        "| Run | Regime | Keep | `img_mean_luma` (pixel) | `classic_rgb_wb` (pixel) | **`phys_inv_net_u3` (BN-inferred)** | Δ(NetU3 - Keep) | Δ(NetU3 - Luma) | Δ(NetU3 - RGBWB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fn in files:
        d = json.load(open(os.path.join(out_root, fn), encoding="utf-8"))
        tag = fn[:-5]
        for rname, rv in d["regimes"].items():
            a = rv["aps"]
            keep = a["keep"]["AP50_95"]
            b1 = rv["best_single_ap"]
            b1n = rv["best_single_state"]
            tw = a["tta6_wbf"]["AP50_95"]
            ts = a["tta6_scored"]["AP50_95"]
            mw = a["ms6_wbf"]["AP50_95"]
            ir_s = a["iror_ms6_scored"]["AP50_95"]
            ir_b = a["iror_ms6_blend"]["AP50_95"]
            ir_g = a["iror_ms6_geobox"]["AP50_95"]
            orc = a["oracle_ms6_wbf_rank"]["AP50_95"]
            best_ir = max(ir_s, ir_b, ir_g)
            lines.append(
                f"| `{tag}` | `{rname}` | {keep:.2f} | {b1:.2f} ({b1n}) | {tw:.2f} | {ts:.2f} | {mw:.2f} | "
                f"**{ir_s:.2f}** | **{ir_b:.2f}** | **{ir_g:.2f}** | {orc:.2f} | "
                f"{ir_b - keep:+.2f} | {ir_b - mw:+.2f} | {ir_b - ts:+.2f} |"
            )
            lu = a["img_mean_luma_comp"]["AP50_95"]
            wb = a["classic_rgb_wb"]["AP50_95"]
            nu = a["phys_inv_net_u3"]["AP50_95"]
            phys_lines.append(
                f"| `{tag}` | `{rname}` | {keep:.2f} | {lu:.2f} | {wb:.2f} | **{nu:.2f}** | "
                f"{nu - keep:+.2f} | {nu - lu:+.2f} | {nu - wb:+.2f} |"
            )
    os.makedirs(os.path.dirname(os.path.abspath(md_out)), exist_ok=True)
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines + phys_lines) + "\n")
    print(f"[REPORT] Wrote {md_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=os.path.join(ROOT, "runs", "iror_phase2a"))
    ap.add_argument("--md_out", default=os.path.join(ROOT, "reports", "iror_phase2a", "IROR_PHASE2A_REPORT.md"))
    ap.add_argument("--coco_workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out_root, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    for j in _jobs(args.out_root):
        if not os.path.exists(j["ckpt"]):
            print(f"[MISS] {j['tag']}: {j['ckpt']}", flush=True)
            continue
        if os.path.exists(j["out"]):
            print(f"[SKIP] {j['tag']} (exists)", flush=True)
            continue
        cmd = [
            PY, os.path.join(ROOT, "scripts", "eval_iror_phase2a.py"),
            "--ckpt", j["ckpt"], "--dataset", j["dataset"],
            "--targets", j["targets"], "--batch_size", str(j["bs"]),
            "--eval_batch_size", str(j["ebs"]), "--coco_workers", str(args.coco_workers),
            "--out", j["out"],
        ]
        print(f"[RUN P2A] {j['tag']} ({j['dataset']}: {j['targets']})", flush=True)
        rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        if rc != 0:
            print(f"[WARN] {j['tag']} failed rc={rc}", flush=True)
        else:
            summarize_phase2a(args.out_root, args.md_out)

    summarize_phase2a(args.out_root, args.md_out)


if __name__ == "__main__":
    main()
