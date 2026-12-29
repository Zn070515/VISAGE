#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""VISAGE v3 · E1: Interventional Detection Tomography & Active OED Runner.

Generates compact, reusable tensor research assets + runs H1 (Identifiability AUROC)
and H2 (D-Optimal Experimental Design) across 36 parameterized interventions spanning
6 orthogonal physical/internal axes, plus FPN effective-rank spectra & ROI features.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "manuscript", "scripts"))

from visage import data as D
from visage import external as X
from visage.cross_family import load_trained_cross_family
from visage.v3_tomography import (
    apply_image_intervention_tensor,
    apply_internal_bn_intervention,
    build_36_interventions,
    build_unified_trajectories_and_diagnostics,
    extract_fpn_spectra_and_roi_feats,
    run_intervention_inference,
)
from train_pilot import ground_truth_for
import bn_recalibration as BN
from bdd100k_eval_suite import CachedTensorViewDataset
import prbn_gate0 as P
import exp5_blind_validation as E5
import eval_cross_family_pofa as ECF


def resolve_v3_domains(
    dataset_name: str,
    R: int,
    cond: str,
    n_calib: int,
    protocol_seed: int = 20261218,
    domains_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Exact zero-leakage calibration/eval split loader shared across VISAGE v3 E1/E2/E3."""
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    suite = ECF.DATASET_SUITES[dataset_name]

    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_ref_split"]),
        key=lambda r: r["image_id"],
    )
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(192, max(96, len(all_src_ref) - 64))
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])

    src_eval_rows = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_eval_split"]),
        key=lambda r: r["image_id"],
    )

    targets: list[dict[str, Any]] = []
    for tspec in suite["target_specs"]:
        tname = tspec["name"]
        if (tspec.get("synthetic_scale") is not None) or (tspec.get("stress_mode") is not None):
            continue
        if domains_filter is not None and tname not in set(domains_filter):
            continue
        cfilt = tspec.get("col_filter")
        if tspec.get("calib_split") is not None:
            cal_all = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["calib_split"], cfilt)
            cal_pool = P._sample_deterministic(cal_all, min(max(256, n_calib), len(cal_all)), protocol_seed)
            tgt_rows = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
        else:
            full_t = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
            cal_pool, tgt_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=protocol_seed, calib_frac=0.5)
            cal_pool = P._sample_deterministic(cal_pool, min(max(256, n_calib), len(cal_pool)), protocol_seed)
            tgt_rows = sorted(tgt_rows, key=lambda r: r["image_id"])
        cal_pool = sorted(cal_pool, key=lambda r: r["image_id"])
        idx_sel = sorted(
            np.random.default_rng(protocol_seed + 13).choice(
                len(cal_pool), size=min(n_calib, len(cal_pool)), replace=False
            ).tolist()
        )
        cal_rows = [cal_pool[int(i)] for i in idx_sel]
        targets.append({"name": tname, "cal_rows": cal_rows, "eval_rows": tgt_rows})

    return {
        "ds_cfg": ds_cfg,
        "classes": classes,
        "ds_root": ds_root,
        "ann_loader": ann_loader,
        "suite": suite,
        "src_ref_rows": src_ref_rows,
        "src_eval_rows": src_eval_rows,
        "targets": targets,
    }


def _gts_by_row_idx(
    rows: list[dict[str, Any]],
    cond: str,
    ds_root: str,
    R: int,
    classes: list[str],
    ann_loader: Any,
) -> list[list[tuple[int, list[float]]]]:
    c2i = {c: i for i, c in enumerate(classes)}
    _imgs, gts = ground_truth_for(rows, cond, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    by_id: dict[str, list[tuple[int, list[float]]]] = {}
    for g in gts:
        by_id.setdefault(g["image_id"], []).append((c2i[g["class_name"]], g["bbox_xyxy"]))
    return [by_id.get(r["image_id"], []) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", choices=["bdd100k", "tirod", "antmoving"], required=True)
    ap.add_argument("--n_calib", type=int, default=64)
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--top_k", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--protocol_seed", type=int, default=20261218)
    ap.add_argument("--save_tensors", action="store_true", default=True)
    ap.add_argument("--no_save_tensors", action="store_false", dest="save_tensors")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_cfg = X.resolve_dataset(args.dataset, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)

    model, meta = load_trained_cross_family(args.ckpt, device=device, classes_hint=classes)
    model.eval()
    family = str(meta["family"])
    R = int(meta["imgsz"])
    cond = meta["args"].get("condition", "rgb_full")

    dom_filter = args.domains
    if dom_filter is None and args.dataset == "tirod":
        dom_filter = ["venue_high", "venue_low", "High_Fog", "Low_Rain"]

    bundle = resolve_v3_domains(
        args.dataset, R, cond, args.n_calib, protocol_seed=args.protocol_seed, domains_filter=dom_filter
    )
    ds_root = bundle["ds_root"]
    ann_loader = bundle["ann_loader"]
    specs = build_36_interventions()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.out))[0]
    tensor_dir = os.path.join(out_dir, f"{tag}_tensors")
    if args.save_tensors:
        os.makedirs(tensor_dir, exist_ok=True)

    # Probe source FPN effective rank reference
    src_sub = bundle["src_ref_rows"][:min(32, args.n_calib)]
    ds_src = CachedTensorViewDataset(src_sub, ds_root, cond, R, brightness_scale=1.0, workers=8)
    x_src = ds_src.arr.to(torch.float32) / 255.0
    del ds_src
    src_fpn = extract_fpn_spectra_and_roi_feats(
        model, family, x_src, R=R, roi_boxes_per_img=None, device=device, batch_size=min(8, args.batch_size),
    )
    del x_src
    gc.collect()

    print(
        f"[E1] {tag} | family={family} R={R} nc={nc} | "
        f"domains={[t['name'] for t in bundle['targets']]} | src_erank={src_fpn['fpn_erank_by_scale']}",
        flush=True,
    )

    dom_results: dict[str, Any] = {}
    for tsp in bundle["targets"]:
        d_t0 = time.time()
        dname = tsp["name"]
        cal_rows = tsp["cal_rows"]
        ds_cal = CachedTensorViewDataset(cal_rows, ds_root, cond, R, brightness_scale=1.0, workers=8)
        x_base = ds_cal.arr.to(torch.float32) / 255.0
        del ds_cal

        gts_idx = _gts_by_row_idx(cal_rows, cond, ds_root, R, classes, ann_loader)

        post_by_spec: dict[str, list[np.ndarray]] = {}
        prenms_by_spec: dict[str, list[dict[str, np.ndarray]]] = {}
        per_spec_counts: dict[str, float] = {}

        for sp in specs:
            pn_list, post_list = run_intervention_inference(
                model, family, nc, R, x_base, cal_rows, ds_root, cond, sp, device,
                top_k=args.top_k, conf_min=0.015, batch_size=args.batch_size,
            )
            prenms_by_spec[sp.name] = pn_list
            post_by_spec[sp.name] = post_list
            per_spec_counts[sp.name] = round(float(np.mean([a.shape[0] for a in post_list])), 2)

        tomo = build_unified_trajectories_and_diagnostics(
            specs=specs,
            post_by_spec=post_by_spec,
            prenms_by_spec=prenms_by_spec,
            gts_by_img_idx=gts_idx,
            nc=nc,
            R_base=R,
        )

        tgt_fpn = extract_fpn_spectra_and_roi_feats(
            model, family, x_base, R=R,
            roi_boxes_per_img=tomo["tensors"]["boxes"],
            device=device, batch_size=min(8, args.batch_size),
        )

        erank_interventions = {}
        for probe_name in ("gamma_060", "hp_g09", "mixnorm_a025"):
            sp = next(s for s in specs if s.name == probe_name)
            xm = apply_image_intervention_tensor(x_base[:min(32, x_base.shape[0])], sp)
            with apply_internal_bn_intervention(model, sp, xm, device, batch_size=min(8, args.batch_size)):
                ef = extract_fpn_spectra_and_roi_feats(
                    model, family, xm, R=R, roi_boxes_per_img=None, device=device, batch_size=min(8, args.batch_size),
                )
            erank_interventions[probe_name] = ef["fpn_erank_by_scale"]

        sz_mb = 0.0
        if args.save_tensors:
            tensor_path = os.path.join(tensor_dir, f"{dname}_tomo.pt")
            payload = {
                "meta": {"family": family, "dataset": args.dataset, "domain": dname, "R": R, "nc": nc, "classes": classes},
                "image_ids": [r["image_id"] for r in cal_rows],
                "spec_names": tomo["tensors"]["spec_names"],
                "u_mat": tomo["tensors"]["u_mat"],
                "boxes": tomo["tensors"]["boxes"],
                "score_traj": tomo["tensors"]["score_traj"],
                "cls_traj": tomo["tensors"]["cls_traj"],
                "iou_traj": tomo["tensors"]["iou_traj"],
                "jac": tomo["tensors"]["jac"],
                "curv": tomo["tensors"]["curv"],
                "features": tomo["tensors"]["features"],
                "roi_feats_orig_fp16": tgt_fpn["roi_feats"],
                "gt_tags": tomo["tensors"]["gt_tags"],
                "gt_iou": tomo["tensors"]["gt_iou"],
            }
            torch.save(payload, tensor_path)
            sz_mb = os.path.getsize(tensor_path) / (1024.0 ** 2)

        h1 = tomo["h1_identifiability"]
        h2 = tomo["h2_oed"]
        dom_results[dname] = {
            "n_images": len(cal_rows),
            "elapsed_sec": round(time.time() - d_t0, 1),
            "tensor_file_mb": round(sz_mb, 2),
            "fpn_erank_target_orig": tgt_fpn["fpn_erank_by_scale"],
            "fpn_erank_interventions": erank_interventions,
            "fpn_energy_target_orig": tgt_fpn["fpn_energy_by_scale"],
            "per_spec_mean_dets": per_spec_counts,
            "h1_identifiability": h1,
            "h2_oed": h2,
        }

        f_au = h1["fn_recov_vs_induced_fp_auroc"]
        k6 = h2.get("budgets", {}).get("K=6", {})
        print(
            f"  [E1 {dname}] {time.time()-d_t0:.1f}s | {sz_mb:.1f}MB | "
            f"Recall: orig={h1['gt_coverage']['orig_recall_pct']}% -> ora36={h1['gt_coverage']['oracle36_recall_pct']}% | "
            f"FN-vs-FP AUROC: orig={f_au.get('orig_conf')} wbf={f_au.get('wbf_mean')} idsi={f_au.get('idsi_traj_unsup')} | "
            f"OED(K=6): {k6.get('oed_fn_recovery_pct')}% vs rand {k6.get('rand_fn_recovery_pct')}%",
            flush=True,
        )

        del x_base, post_by_spec, prenms_by_spec, tomo, tgt_fpn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "mode": "visage_v3_e1_tomography",
        "ckpt": args.ckpt,
        "dataset": args.dataset,
        "family": family,
        "imgsz": R,
        "nc": nc,
        "n_calib": args.n_calib,
        "n_interventions": len(specs),
        "elapsed_sec": round(time.time() - t0, 1),
        "fpn_erank_source_ref": src_fpn["fpn_erank_by_scale"],
        "domains": dom_results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[E1 DONE] saved {args.out} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
