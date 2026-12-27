#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run & Summarize Head-to-Head 1-Pass SPAN + C-TTA Suite Across AntMoving, TiROD, and BDD100K.

Resumable, sequential, strict P0 fixed-state source evaluation (ZERO source recalibration, ZERO target labels,
ZERO source labels). Auto-updates `reports/span_ctta/SPAN_CTTA_REPORT.md` after every completed run.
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

METHODS_ORDER = [
    ("bn_a025", "POFA-a025"),
    ("dua_n64", "DUA-N64"),
    ("tent_n64", "Tent-N64"),
    ("span_local", "SPAN-Loc"),
    ("span_calib", "SPAN-Cal"),
    ("span_calib_a075", "SPAN-Cal75"),
    ("span_hybrid", "SPAN-Hyb"),
    ("ctta_keep_init", "CTTA-Keep"),
    ("ctta_a025_init", "CTTA-a025"),
    ("ctta_plus_span", "CTTA+SPAN"),
]


def _jobs(out_root: str) -> list[dict]:
    specs = [
        # 1. AntMoving R=160 (3 seeds + YOLO11m s44)
        ("yolo11n_antmoving_r160_s42", "antmoving", "venue_exploratory", r"runs\p2_pretrained\rgb_full_s42\best.pt", 32, 64),
        ("yolo11n_antmoving_r160_s43", "antmoving", "venue_exploratory", r"runs\p2_pretrained\rgb_full_s43\best.pt", 32, 64),
        ("yolo11n_antmoving_r160_s44", "antmoving", "venue_exploratory", r"runs\p2_pretrained\rgb_full_s44\best.pt", 32, 64),
        ("yolo11m_antmoving_s44_local", "antmoving", "venue_exploratory", r"runs\cross_family_local4090\yolo11m_antmoving_s44\best.pt", 24, 48),
        # 2. TiROD R=640 (3 seeds, real public benchmark: Low, Low_Rain, High, Low_Fog)
        ("yolo11n_tirod_s42", "tirod", "venue_low,Low_Rain,venue_high,Low_Fog", r"runs\p2_tirod_sanity_v3\pre640_ep20\best.pt", 16, 32),
        ("yolo11n_tirod_s43", "tirod", "venue_low,Low_Rain,venue_high,Low_Fog", r"runs\p2_tirod_sanity_v3\pre640_ep20_s43\best.pt", 16, 32),
        ("yolo11n_tirod_s44", "tirod", "venue_low,Low_Rain,venue_high,Low_Fog", r"runs\p2_tirod_sanity_v3\pre640_ep20_s44\best.pt", 16, 32),
        # 3. BDD100K R=640 (3 seeds, real public driving benchmark: Night headlights+shadows, Night Rainy, Synth Dark)
        ("yolo11n_bdd100k_s42", "bdd100k", "venue_night,night_rainy,id_test_synth_dark_055,synth_dark035_warm", r"runs\p2_bdd100k_r640\pre640_none_s42\best.pt", 16, 32),
        ("yolo11n_bdd100k_s43", "bdd100k", "venue_night,night_rainy,id_test_synth_dark_055,synth_dark035_warm", r"runs\p2_bdd100k_r640\pre640_none_s43\best.pt", 16, 32),
        ("yolo11n_bdd100k_s44", "bdd100k", "venue_night,night_rainy,id_test_synth_dark_055,synth_dark035_warm", r"runs\p2_bdd100k_r640\pre640_none_s44\best.pt", 16, 32),
    ]
    out = []
    for tag, ds, tgts, rel, bs, ebs in specs:
        out.append({
            "tag": tag, "dataset": ds, "targets": tgts,
            "ckpt": os.path.join(ROOT, rel), "bs": bs, "ebs": ebs,
            "out": os.path.join(out_root, f"{tag}.json"),
        })
    return out


def summarize_span_ctta(out_root: str, md_out: str) -> None:
    files = sorted(f for f in os.listdir(out_root) if f.endswith(".json"))
    lines = [
        "# Single-Pass (1.0x Inference) Next-Gen Paradigms: SPAN & C-TTA Head-to-Head Report\n",
        f"> Generated: `{time.strftime('%Y-%m-%d %H:%M:%S')}` | Strict P0 Protocol: every adapted model frozen on target N=64 (or 0-shot `SPAN-Loc`) and evaluated UNMODIFIED on BOTH Target & Clean Source `id_test` | ZERO target labels, ZERO source labels | Safety violation: `d_src < -1.5 pp` or `wc < -1.5 pp`.\n",
        "## 1. Per-Regime Target ΔAP / Fixed-State Source ΔAP (`pp`, 1.0x Single Forward Pass)\n",
        "| Run | Target | Keep (T/S) | POFA-a025 | DUA-N64 | Tent-N64 | **SPAN-Loc** | **SPAN-Cal** | **SPAN-Cal75** | **CTTA-Keep** | **CTTA-a025** | **CTTA+SPAN** |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    agg: dict[str, list[tuple[float, float, float]]] = {k: [] for k, _ in METHODS_ORDER}
    agg_ds: dict[str, dict[str, list[tuple[float, float, float]]]] = {}
    alpha_lines = [
        "\n## 2. SPAN Spatial Gate Selectivity (`alpha_tgt_mean` vs `alpha_src_mean`)\n",
        "| Run | Target | Source Luma Dead-Zone | `SPAN-Cal` α(Tgt) | `SPAN-Cal` α(Src) | `SPAN-Cal75` α(Tgt) | `SPAN-Cal75` α(Src) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]

    for fn in files:
        d = json.load(open(os.path.join(out_root, fn), encoding="utf-8"))
        tag = fn[:-5]
        ds = d["dataset"]
        agg_ds.setdefault(ds, {k: [] for k, _ in METHODS_ORDER})
        sp = d.get("span_profile_summary", {})
        dz_str = f"[{sp.get('luma_q_low', 0):.3f}, {sp.get('luma_q_high', 0):.3f}]"
        for tname, tv in d["targets"].items():
            ms = tv["methods"]
            def _fmt(k: str) -> str:
                if k not in ms:
                    return "-"
                m = ms[k]
                viol = "!" if (m["d_src_pp"] < -1.5 or m["wc_pp"] < -1.5) else ""
                return f"{m['d_tgt_pp']:+.2f}/{m['d_src_pp']:+.2f}{viol}"

            lines.append(
                f"| `{tag}` | `{tname}` | {tv['tgt_keep_ap']:.2f}/{tv['src_keep_ap']:.2f} | "
                f"{_fmt('bn_a025')} | {_fmt('dua_n64')} | {_fmt('tent_n64')} | "
                f"{_fmt('span_local')} | {_fmt('span_calib')} | {_fmt('span_calib_a075')} | "
                f"{_fmt('ctta_keep_init')} | {_fmt('ctta_a025_init')} | {_fmt('ctta_plus_span')} |"
            )
            for k, _ in METHODS_ORDER:
                if k in ms:
                    tup = (float(ms[k]["d_tgt_pp"]), float(ms[k]["d_src_pp"]), float(ms[k]["wc_pp"]))
                    agg[k].append(tup)
                    agg_ds[ds][k].append(tup)

            sa = tv.get("ctta_meta", {}).get("span_alpha_diag", {})
            if "span_calib" in sa and "span_calib_a075" in sa:
                alpha_lines.append(
                    f"| `{tag}` | `{tname}` | `{dz_str}` | "
                    f"{sa['span_calib']['alpha_tgt_mean']:.4f} | {sa['span_calib']['alpha_src_mean']:.4f} | "
                    f"{sa['span_calib_a075']['alpha_tgt_mean']:.4f} | {sa['span_calib_a075']['alpha_src_mean']:.4f} |"
                )

    lines.append("\n## 3. Aggregate Summary Across Completed Regimes (Strict P0 Fixed-State Source Retention)\n")
    lines.append("| Scope | Method | N | Mean ΔTgt (pp) | Mean ΔSrc (pp) | Worst ΔSrc (pp) | Worst-Class Min (pp) | Neg Regimes | Safety Violations (`<-1.5`) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")

    def _emit_agg(scope: str, bucket: dict[str, list[tuple[float, float, float]]]) -> None:
        for k, lbl in METHODS_ORDER:
            vals = bucket.get(k, [])
            if not vals:
                continue
            dt = [v[0] for v in vals]
            ds_v = [v[1] for v in vals]
            wc = [v[2] for v in vals]
            neg = sum(1 for x in dt if x < -0.05)
            viol = sum(1 for (_, s, w) in vals if (s < -1.5 or w < -1.5))
            lines.append(
                f"| `{scope}` | **{lbl}** | {len(vals)} | {sum(dt)/len(vals):+.2f} | "
                f"{sum(ds_v)/len(vals):+.2f} | {min(ds_v):+.2f} | {min(wc):+.2f} | {neg}/{len(vals)} | {viol}/{len(vals)} |"
            )

    _emit_agg("ALL", agg)
    for ds_k, bkt in sorted(agg_ds.items()):
        _emit_agg(ds_k, bkt)

    lines.extend(alpha_lines)
    os.makedirs(os.path.dirname(os.path.abspath(md_out)), exist_ok=True)
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[REPORT] Updated {md_out} ({len(files)} runs)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=os.path.join(ROOT, "runs", "span_ctta"))
    ap.add_argument("--md_out", default=os.path.join(ROOT, "reports", "span_ctta", "SPAN_CTTA_REPORT.md"))
    ap.add_argument("--coco_workers", type=int, default=2)
    ap.add_argument("--datasets", default=None, help="Optional comma-separated dataset filter (e.g. antmoving,tirod)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    ds_filt = set(x.strip() for x in args.datasets.split(",") if x.strip()) if args.datasets else None

    for job in _jobs(args.out_root):
        if ds_filt is not None and job["dataset"] not in ds_filt:
            continue
        if not os.path.exists(job["ckpt"]):
            print(f"[SKIP MISSING CKPT] {job['tag']}: {job['ckpt']}", flush=True)
            continue
        if os.path.exists(job["out"]) and not args.force:
            print(f"[SKIP DONE] {job['tag']}", flush=True)
            summarize_span_ctta(args.out_root, args.md_out)
            continue

        cw = 2 if job["dataset"] == "bdd100k" else args.coco_workers
        cmd = [
            PY, "-u", os.path.join(ROOT, "scripts", "eval_span_ctta.py"),
            "--ckpt", job["ckpt"],
            "--dataset", job["dataset"],
            "--targets", job["targets"],
            "--batch_size", str(job["bs"]),
            "--eval_batch_size", str(job["ebs"]),
            "--coco_workers", str(cw),
            "--out", job["out"],
        ]
        print(f"\n[RUN SPAN+CTTA] {job['tag']} ({job['dataset']}: {job['targets']})", flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        if rc != 0:
            print(f"[FAIL rc={rc}] {job['tag']}", flush=True)
            continue
        summarize_span_ctta(args.out_root, args.md_out)


if __name__ == "__main__":
    main()
