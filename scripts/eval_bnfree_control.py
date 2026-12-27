# -*- coding: utf-8 -*-
"""Zero-BN / Pure-LayerNorm Architectural Boundary Control Evaluator (`fasterrcnn_convnext_t`).

Evaluates a BN-free ConvNeXt-Tiny-FPN Faster R-CNN (0 BatchNorm2d, 22 LayerNorm) across the exact
same VISAGE source and target domain-shift regimes, logging:
  - Source and target COCO AP50:95 (primary_ap & per-class)
  - Exact raw head probe (raw_cov, score_med, joint_cov)
  - Exact image-level TP/FP/FN decomposition (conf >= 0.05 and >= 0.25)

Demonstrates that removing BatchNorm in favor of LayerNorm does NOT eliminate illumination/weather
domain-shift degradation while removing the ability to perform gradient-free BN adaptation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from visage import data as D
from visage import external as X
from visage import sampling as S
from visage.cross_family import (
    evaluate_raw_head_probe,
    load_trained_cross_family,
    predict_dets_compact_adapter,
)
from train_pilot import ground_truth_for
import bn_recalibration as BN
from bdd100k_eval_suite import CachedTensorViewDataset, ScaledContentViewDataset
import prbn_gate0 as P
import exp5_blind_validation as E5
import eval_cross_family_pofa as ECF
import eval_supplements as ES


def run_bnfree_eval(ckpt_path: str, dataset_name: str, eval_batch_size: int = 32,
                    coco_workers: int = 8, protocol_seed: int = 20261218) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]

    model, meta = load_trained_cross_family(ckpt_path, device, classes_hint=classes)
    family = meta["family"]
    R = int(meta["imgsz"])
    condition = meta["args"].get("condition", "rgb_full")

    suite = ECF.DATASET_SUITES[dataset_name]
    source_eval_split = suite["source_eval_split"]
    target_specs = suite["target_specs"]

    src_eval_rows = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
        key=lambda r: r["image_id"],
    )
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}

    def _cbox():
        W0, H0 = int(float(src_eval_rows[0]["width"])), int(float(src_eval_rows[0]["height"]))
        g0 = S.letterbox_geometry(W0, H0, R)
        return (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    prepared = []
    views_meta = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in target_specs:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None:
            sc_val = float(tspec["synthetic_scale"])
            cbox = _cbox()
            tgt_ds = ScaledContentViewDataset(src_eval_ds, sc_val, *cbox)
            tgt_pack = {"loader": DataLoader(tgt_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": tgt_ds}
            vkey, t_id_map = "src", src_id_map
        elif tspec.get("stress_mode") is not None:
            smode = tspec["stress_mode"]
            cbox = _cbox()
            tgt_ds = E5.CompoundStressViewDataset(src_eval_ds, cbox, smode, base_seed=20261299, workers=8)
            tgt_pack = {"loader": DataLoader(tgt_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": tgt_ds}
            vkey, t_id_map = "src", src_id_map
        else:
            cfilt = tspec.get("col_filter")
            if tspec.get("calib_split") is not None:
                tgt_rows = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
            else:
                full_t = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
                _, tgt_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=protocol_seed, calib_frac=0.5)
                tgt_rows = sorted(tgt_rows, key=lambda r: r["image_id"])
            t_imgs, t_gts = ground_truth_for(tgt_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            t_ds = CachedTensorViewDataset(tgt_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_pack = {"loader": DataLoader(t_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                        "imgs": t_imgs, "gts": t_gts, "ds": t_ds}
            vkey = f"tgt_{tname}"
            views_meta[vkey] = (t_imgs, t_gts)
            t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
        prepared.append((tname, tgt_pack, vkey, t_id_map))

    targets_out = {}
    with ProcessPoolExecutor(
        max_workers=max(1, coco_workers),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        dt_src = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_ap = coco_pool.submit(P._eval_compact_worker, ("src", "src", dt_src)).result()
        src_probe = evaluate_raw_head_probe(model, family, src_eval_pack, classes, R, device)
        src_tpfp = ES.evaluate_tp_fp_decomposition(model, family, src_eval_pack, classes, R, device)
        print(f"[BN-FREE {family} on {dataset_name}] source AP={src_ap['primary_ap']:.2f}%", flush=True)

        for tname, tgt_pack, vkey, t_id_map in prepared:
            dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
            _, tgt_ap = coco_pool.submit(P._eval_compact_worker, (tname, vkey, dt_t)).result()
            do_diag = tname in ("venue_exploratory", "venue_high", "venue_low", "venue_night", "id_test_synth_dark_055")
            probe = evaluate_raw_head_probe(model, family, tgt_pack, classes, R, device) if do_diag else None
            tpfp = ES.evaluate_tp_fp_decomposition(model, family, tgt_pack, classes, R, device) if do_diag else None
            drop_pp = round(tgt_ap["primary_ap"] - src_ap["primary_ap"], 4)
            targets_out[tname] = {
                "target": tgt_ap,
                "drop_vs_source_pp": drop_pp,
                "raw_head_probe": probe,
                "tp_fp_decomposition": tpfp,
            }
            print(f"  [{tname:24s}] target AP={tgt_ap['primary_ap']:5.2f}% (vs src {drop_pp:+6.2f} pp)", flush=True)

    return {
        "family": family,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "n_bn2d": sum(1 for _, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)),
        "n_layernorm": sum(1 for _, m in model.named_modules() if isinstance(m, torch.nn.LayerNorm)),
        "source": src_ap,
        "source_raw_probe": src_probe,
        "source_tp_fp": src_tpfp,
        "targets": targets_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=list(ECF.DATASET_SUITES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--coco_workers", type=int, default=8)
    args = ap.parse_args()
    res = run_bnfree_eval(args.ckpt, args.dataset, args.eval_batch_size, args.coco_workers)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[SAVED BN-FREE] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
