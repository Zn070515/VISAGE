#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fair Sequential/Online All-BN AdaBN & MixNorm Control Evaluator (Audit Fix #1).

Directly compares simultaneous frozen-snapshot All-BN replacement against TRUE sequential/online
All-BN propagation (`momentum=None`, `train()` forward propagation so upstream BN updates flow
through to downstream layers) on the exact same N=64 target calibration split.
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "manuscript", "scripts"))

from visage import data as D
from visage import external as X
from visage import sampling as S
from visage.cross_family import load_trained_cross_family, predict_dets_compact_adapter
from train_pilot import ground_truth_for
import bn_recalibration as BN
from bn_safety_observables import exact_stats_multi_layer_single_pass
from bdd100k_eval_suite import CachedTensorViewDataset, ScaledContentViewDataset, apply_content_brightness_scale
import prbn_gate0 as P
import exp4_output_feedback as E4
import exp5_blind_validation as E5
import eval_cross_family_pofa as ECF
import eval_supplements as ES


def run_seq_adabn_control(
    ckpt_path: str,
    dataset_name: str,
    protocol_seed: int = 20261218,
    eval_batch_size: int = 64,
    coco_workers: int = 8,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    t0 = time.time()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    group_map = E4._load_group_map(ds_cfg["split_csv"])

    model, meta = load_trained_cross_family(ckpt_path, device, classes_hint=classes)
    family = meta["family"]
    R = int(meta["imgsz"])
    condition = meta["args"].get("condition", "rgb_full")
    suite = ECF.DATASET_SUITES[dataset_name]

    full_bn_snap = ES._snapshot_bn_full(model)
    all_bn_names = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]

    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_ref_split"]),
        key=lambda r: r["image_id"],
    )
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(192, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])
    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)

    src_eval_rows = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_eval_split"]),
        key=lambda r: r["image_id"],
    )
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}

    W0, H0 = int(float(src_eval_rows[0]["width"])), int(float(src_eval_rows[0]["height"]))
    g0 = S.letterbox_geometry(W0, H0, R)
    cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    prepared = []
    views_meta = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in suite["target_specs"]:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None:
            x_tpool = apply_content_brightness_scale(ds_ho.arr, float(tspec["synthetic_scale"]), cbox)
            tpool_rows, tgt_rows = src_ho_rows, None
            t_imgs, t_gts, vkey, t_id_map = src_eval_imgs, src_eval_gts, "src", src_id_map
        elif tspec.get("stress_mode") is not None:
            x_tpool = E5.apply_compound_stress_u8(ds_ho.arr, cbox, tspec["stress_mode"], base_seed=20261225, workers=8)
            tpool_rows, tgt_rows = src_ho_rows, None
            t_imgs, t_gts, vkey, t_id_map = src_eval_imgs, src_eval_gts, "src", src_id_map
        else:
            cfilt = tspec.get("col_filter")
            if tspec.get("calib_split") is not None:
                cal_all = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["calib_split"], cfilt)
                cal_pool = P._sample_deterministic(cal_all, min(256, len(cal_all)), protocol_seed)
                tgt_rows = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
            else:
                full_t = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
                cal_pool, tgt_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=protocol_seed, calib_frac=0.5)
                cal_pool = P._sample_deterministic(cal_pool, min(256, len(cal_pool)), protocol_seed)
                tgt_rows = sorted(tgt_rows, key=lambda r: r["image_id"])
            ds_cal_tmp = CachedTensorViewDataset(cal_pool, ds_root, condition, R, brightness_scale=1.0, workers=8)
            x_tpool = ds_cal_tmp.arr.to(torch.float32) / 255.0
            del ds_cal_tmp
            tpool_rows = cal_pool
            t_imgs, t_gts = ground_truth_for(tgt_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            vkey = f"tgt_{tname}"
            views_meta[vkey] = (t_imgs, t_gts)
            t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}

        n_pool = x_tpool.shape[0]
        main_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(32, n_pool), replace=False).tolist())
        fb_idx, _, _ = E4.select_disjoint_feedback_indices(tpool_rows, main_idx, group_map, 32, np.random.default_rng(protocol_seed + 713))
        idx_64 = sorted(main_idx + fb_idx)
        x_tcal_64 = x_tpool[idx_64].clone()
        del x_tpool
        prepared.append((tspec, x_tcal_64, tgt_rows, t_imgs, t_gts, vkey, t_id_map))
    del ds_ho
    gc.collect()

    print(f"\n=== SEQ-ADABN CONTROL: {family} on {dataset_name} ({len(all_bn_names)} BNs) ===", flush=True)
    targets_out: dict[str, Any] = {}
    with ProcessPoolExecutor(
        max_workers=min(max(1, coco_workers), 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        ES._restore_bn_full(model, full_bn_snap)
        dt_src_base = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_base_ap = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_src_base)).result()

        for tspec, x_tcal_64, tgt_rows, t_imgs, t_gts, vkey, t_id_map in prepared:
            tname = tspec["name"]
            if tspec.get("synthetic_scale") is not None:
                tgt_ds = ScaledContentViewDataset(src_eval_ds, float(tspec["synthetic_scale"]), *cbox)
            elif tspec.get("stress_mode") is not None:
                tgt_ds = E5.CompoundStressViewDataset(src_eval_ds, cbox, tspec["stress_mode"], base_seed=20261299, workers=8)
            else:
                tgt_ds = CachedTensorViewDataset(tgt_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_pack = {
                "loader": DataLoader(tgt_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": tgt_ds,
            }
            ES._restore_bn_full(model, full_bn_snap)
            dt_tbase = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
            _, tgt_base_ap = coco_pool.submit(P._eval_compact_worker, ("tgt_base", vkey, dt_tbase)).result()
            base_pc = tgt_base_ap["per_class_ap50_95_pct"]

            # Simultaneous frozen-snapshot stats once
            sim_stats = exact_stats_multi_layer_single_pass(model, x_tcal_64, device, all_bn_names, batch_size=32)

            futs = {}
            for mname, mode, alpha in [
                ("sim_mixnorm_a025", "sim", 0.25),
                ("sim_adabn_a100",   "sim", 1.00),
                ("seq_mixnorm_a025", "seq", 0.25),
                ("seq_adabn_a100",   "seq", 1.00),
            ]:
                ES._restore_bn_full(model, full_bn_snap)
                if mode == "sim":
                    ES.adapt_bn_subset_alpha(model, all_bn_names, x_tcal_64, alpha=alpha, device=device, precomputed_stats=sim_stats)
                else:
                    ES.adapt_bn_sequential_online(model, full_bn_snap, x_tcal_64, alpha=alpha, device=device, batch_size=16)
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                ES._restore_bn_full(model, full_bn_snap)
                futs[mname] = (
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_s", "src", dt_s)),
                )

            rec = {"target_base_ap": tgt_base_ap["primary_ap"], "source_base_ap": src_base_ap["primary_ap"], "methods": {}}
            parts = []
            for mname, (ft, fs) in futs.items():
                _, mt = ft.result()
                _, ms = fs.result()
                dt_pp = round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4)
                ds_pp = round(ms["primary_ap"] - src_base_ap["primary_ap"], 4)
                wc_pp = E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name)
                rec["methods"][mname] = {"d_tgt_pp": dt_pp, "d_src_pp": ds_pp, "worst_cls_delta_pp": wc_pp, "target": mt, "source": ms}
                parts.append(f"{mname}={dt_pp:+5.2f}/{ds_pp:+5.2f}")
            targets_out[tname] = rec
            print(f"  [{tname:24s}] base={tgt_base_ap['primary_ap']:5.2f}% | " + " | ".join(parts), flush=True)
            del tgt_pack, tgt_ds
            gc.collect()

    return {
        "family": family, "dataset": dataset_name, "ckpt_path": ckpt_path,
        "imgsz": R, "n_bn2d": len(all_bn_names), "elapsed_sec": round(time.time() - t0, 1),
        "targets": targets_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=list(ECF.DATASET_SUITES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--coco_workers", type=int, default=8)
    args = ap.parse_args()
    res = run_seq_adabn_control(args.ckpt, args.dataset, eval_batch_size=args.eval_batch_size, coco_workers=args.coco_workers)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, args.out)
    print(f"[SAVED SEQ-ADABN] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
