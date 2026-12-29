#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P0 Audit Verification Suite (ChatGPT.md Sections 5.4, 7.1, 7.2, 7.4, 7.5, 9).

Runs TWO fast, decisive P0 falsification experiments before scaling VISAGE v2.6:
  1. `--mode resolution` (Sec 7.1):
     - Hooks the actual first backbone Conv2d across all 5 detector families and logs the EXACT
       (H, W) tensor entering the backbone for 640 / 800 / 960 / 1280 under:
         (a) original fixed TorchVision transform (`min_size=640, max_size=640`), vs
         (b) `dynamic_tv_scale` override.
     - Quantifies BDD100K real-domain AP50:95 + Small-object Recall across 6 scale modes:
         `base_640`, `interp_960_fixed_tv`, `interp_960_dynamic_tv`,
         `native_960_dynamic_tv`, `native_1280_dynamic_tv`, `tile_2x2_native_640`.
  2. `--mode step_control` (Sec 5.4, 7.2, 7.4, 7.5):
     - Fair equal-optimization-step control comparing:
         `lora_r4_4ep`, `lora_r4_9ep` (EXACT same total epochs as 2-round Progressive!),
         `prog2r_no_budget_4+5ep`, `prog2r_strict_budget_4+5ep` (true pre-epoch parameter +
         optimizer state snapshot, multi-step LR-halve retry rollback, 0 post-rollback violations!),
         and `isolated_sf_no_anchor` (ZERO source images passed anywhere in adapt function!).
     - Logs complete 6-stage wall-clock timing breakdown (`tent_gen_s`, `teacher_infer_s`,
       `fusion_s`, `r1_adapt_s`, `r2_adapt_s`, `budget_check_s`, `total_calib_s`, `deploy=1.0x`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from visage.cross_family import (
    batch_to_frcnn_inputs,
    infer_dets_list_adapter,
    load_trained_cross_family,
    predict_dets_compact_adapter,
)
from visage.v26_primitives import (
    dynamic_tv_scale,
    infer_native_multiscale,
    infer_native_tile_2x2,
    probe_backbone_input_shape,
)
from train_pilot import ground_truth_for
import bn_recalibration as BN
from bdd100k_eval_suite import CachedTensorViewDataset
import prbn_gate0 as P
import exp4_output_feedback as E4
import exp5_blind_validation as E5
import eval_cross_family_pofa as ECF
import eval_supplements as ES
import eval_span_ctta as SC
import eval_ctta_v2_ablation as C2
import eval_visage_v2_breakthrough as V2
import diag_teacher_pool_oracle as DIAG
import eval_visage_v25_decorr_lora as V25


def _eval_dts_ap_and_small_rec(
    dts: dict[int, np.ndarray],
    imgs: list[dict],
    gts: list[dict],
    classes: list[str],
    gt_by_i: dict[int, np.ndarray],
    R: int,
    dataset_name: str = "bdd100k",
) -> dict[str, Any]:
    dt_arr = DIAG._dts_dict_to_compact_arr(dts)
    P._init_coco_worker({"v": (imgs, gts)}, classes, dataset_name)
    _, res = P._eval_compact_worker(("diag", "v", dt_arr))
    # Small-object recall (area < 32^2 in R=640)
    n_sm = n_sm_hit = 0
    for iid, g_arr in gt_by_i.items():
        if g_arr.shape[0] == 0:
            continue
        areas = (g_arr[:, 2] - g_arr[:, 0]) * (g_arr[:, 3] - g_arr[:, 1])
        sm = g_arr[areas < 1024.0]
        if sm.shape[0] == 0:
            continue
        n_sm += int(sm.shape[0])
        d_arr = dts.get(iid, np.zeros((0, 6)))
        d_arr = d_arr[d_arr[:, 4] >= 0.15] if d_arr.shape[0] > 0 else d_arr
        if d_arr.shape[0] == 0:
            continue
        for gr in sm:
            sc_d = d_arr[np.rint(d_arr[:, 5]).astype(int) == int(gr[4])]
            if sc_d.shape[0] == 0:
                continue
            xx1 = np.maximum(gr[0], sc_d[:, 0])
            yy1 = np.maximum(gr[1], sc_d[:, 1])
            xx2 = np.minimum(gr[2], sc_d[:, 2])
            yy2 = np.minimum(gr[3], sc_d[:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            ga = (gr[2] - gr[0]) * (gr[3] - gr[1])
            da = np.maximum(0.0, sc_d[:, 2] - sc_d[:, 0]) * np.maximum(0.0, sc_d[:, 3] - sc_d[:, 1])
            if np.max(inter / np.maximum(ga + da - inter, 1e-9)) >= 0.50:
                n_sm_hit += 1
    return {
        "ap50_95": round(float(res["primary_ap"]), 3),
        "ap50": round(float(res["ap50"]), 3),
        "n_small_gt": n_sm,
        "recall_small_pct": round(100.0 * n_sm_hit / max(n_sm, 1), 2),
    }


def _load_real_target_rows(ds_cfg: dict[str, Any], tspec: dict[str, Any], n_max: int, seed: int) -> list[dict]:
    cfilt = tspec.get("col_filter")
    rows = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
    rows = sorted(rows, key=lambda r: r["image_id"])
    return P._sample_deterministic(rows, min(n_max, len(rows)), seed)


def run_resolution_audit(
    ckpts: list[str],
    dataset_name: str = "bdd100k",
    n_eval_imgs: int = 256,
    protocol_seed: int = 20261218,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    suite = ECF.DATASET_SUITES[dataset_name]

    out: dict[str, Any] = {"mode": "resolution_audit", "dataset": dataset_name, "n_eval_imgs": n_eval_imgs, "checkpoints": {}}

    for ck in ckpts:
        tag = os.path.basename(os.path.dirname(ck))
        model, meta = load_trained_cross_family(ck, device=device, classes_hint=classes)
        family = meta["family"]
        R = int(meta["imgsz"])
        cond = meta["args"].get("condition", "rgb_full")
        print(f"\n=== [P0-1 RES AUDIT] {tag} ({family}, R={R}) ===", flush=True)

        # 1) Hook-based backbone input resolution audit across 640 / 800 / 960 / 1280
        probes = []
        for r_test in (R, 800, 960, 1280):
            x_dum = torch.zeros((1, 3, r_test, r_test), dtype=torch.float32)
            probes.append(probe_backbone_input_shape(model, family, nc, x_dum, device, use_dynamic_scale=False))
            probes.append(probe_backbone_input_shape(model, family, nc, x_dum, device, use_dynamic_scale=True))
        for p in probes:
            if p["input_hw"][0] in (R, 960):
                print(
                    f"  probe in={p['input_hw']} dyn={str(p['dynamic_scale']):<5} -> "
                    f"backbone({p['hook_layer']})={p['backbone_input_hw']} preserved={p['true_scale_preserved']}",
                    flush=True,
                )

        # 2) Quantitative BDD100K real-domain comparison: 640 vs interp_960(fixed/dyn) vs native_960 vs native_1280 vs tile_2x2
        tgt_out: dict[str, Any] = {}
        is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
        ms_bs = 8 if is_yolo else 4
        for tspec in suite["target_specs"]:
            tname = tspec["name"]
            if (tspec.get("synthetic_scale") is not None) or (tspec.get("stress_mode") is not None):
                continue
            t_rows = sorted(_load_real_target_rows(ds_cfg, tspec, n_eval_imgs, protocol_seed), key=lambda r: r["image_id"])
            ds_t = CachedTensorViewDataset(t_rows, ds_root, cond, R, brightness_scale=1.0, workers=8)
            x_640 = ds_t.arr.to(torch.float32) / 255.0
            imgs, gts = ground_truth_for(t_rows, cond, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            gt_by_i = DIAG._build_gt_by_img(imgs, gts, classes)

            dts_640 = V2._infer_all(model, family, nc, R, x_640, device, batch_size=16 if is_yolo else 8)
            dts_i960_fix = {}
            sx = 960.0 / float(R)
            for s in range(0, len(t_rows), ms_bs):
                xb_hi = F.interpolate(x_640[s:s + ms_bs], size=(960, 960), mode="bilinear", align_corners=False)
                dl = infer_dets_list_adapter(model, family, xb_hi, R=960, nc=nc, device=device, conf=0.05, iou=0.7, max_det=150, batch_size=ms_bs)
                for bi, arr in enumerate(dl):
                    a = arr.astype(np.float64).copy()
                    if a.shape[0] > 0:
                        a[:, :4] /= sx
                    dts_i960_fix[s + bi + 1] = a
            dts_i960_dyn = {}
            with dynamic_tv_scale(model, family, 960):
                for s in range(0, len(t_rows), ms_bs):
                    xb_hi = F.interpolate(x_640[s:s + ms_bs], size=(960, 960), mode="bilinear", align_corners=False)
                    dl = infer_dets_list_adapter(model, family, xb_hi, R=960, nc=nc, device=device, conf=0.05, iou=0.7, max_det=150, batch_size=ms_bs)
                    for bi, arr in enumerate(dl):
                        a = arr.astype(np.float64).copy()
                        if a.shape[0] > 0:
                            a[:, :4] /= sx
                        dts_i960_dyn[s + bi + 1] = a
            dts_n960 = infer_native_multiscale(model, family, nc, R, t_rows, ds_root, cond, 960, device, use_dynamic_scale=True, eval_bs=ms_bs)
            dts_n1280 = infer_native_multiscale(model, family, nc, R, t_rows, ds_root, cond, 1280, device, use_dynamic_scale=True, eval_bs=max(2, ms_bs // 2))
            dts_tile = infer_native_tile_2x2(model, family, nc, R, t_rows, ds_root, cond, device, eval_bs=16 if is_yolo else 8)

            modes = {
                "base_640": _eval_dts_ap_and_small_rec(dts_640, imgs, gts, classes, gt_by_i, R, dataset_name),
                "interp_960_fixed_tv": _eval_dts_ap_and_small_rec(dts_i960_fix, imgs, gts, classes, gt_by_i, R, dataset_name),
                "interp_960_dynamic_tv": _eval_dts_ap_and_small_rec(dts_i960_dyn, imgs, gts, classes, gt_by_i, R, dataset_name),
                "native_960_dynamic_tv": _eval_dts_ap_and_small_rec(dts_n960, imgs, gts, classes, gt_by_i, R, dataset_name),
                "native_1280_dynamic_tv": _eval_dts_ap_and_small_rec(dts_n1280, imgs, gts, classes, gt_by_i, R, dataset_name),
                "tile_2x2_native_640": _eval_dts_ap_and_small_rec(dts_tile, imgs, gts, classes, gt_by_i, R, dataset_name),
            }
            tgt_out[tname] = modes
            print(
                f"  [{tname:<12}] base={modes['base_640']['ap50_95']:5.2f} | "
                f"i960_fix={modes['interp_960_fixed_tv']['ap50_95']:5.2f} "
                f"i960_dyn={modes['interp_960_dynamic_tv']['ap50_95']:5.2f} | "
                f"nat960={modes['native_960_dynamic_tv']['ap50_95']:5.2f} "
                f"nat1280={modes['native_1280_dynamic_tv']['ap50_95']:5.2f} "
                f"tile2x2={modes['tile_2x2_native_640']['ap50_95']:5.2f} | "
                f"smRec: {modes['base_640']['recall_small_pct']:.1f}%->{modes['native_960_dynamic_tv']['recall_small_pct']:.1f}%/{modes['tile_2x2_native_640']['recall_small_pct']:.1f}%",
                flush=True,
            )
            del ds_t, x_640
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out["checkpoints"][tag] = {"family": family, "imgsz": R, "probes": probes, "targets": tgt_out}
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# =============================================================================
# P0-2: Equal-Step Progressive Control + Strict Rollback + Isolated SF + Full Timing
# =============================================================================

def adapt_strict_budget_lora(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    x_tcal: torch.Tensor,
    pseudo_per_img: list[np.ndarray],
    x_src_anchor: torch.Tensor | None,
    x_src_val: torch.Tensor | None,
    device: torch.device,
    lora_rank: int = 4,
    lr_bn: float = 1e-3,
    lr_body: float = 2.5e-4,
    epochs: int = 4,
    batch_size: int = 4,
    lambda_anchor: float = 3.0,
    budget_eps: float | None = None,
    cached_src_ref_batches: list[list[torch.Tensor]] | None = None,
    cached_src_val_refs: list[list[torch.Tensor]] | None = None,
    max_retries_per_epoch: int = 2,
) -> dict[str, Any]:
    """Audit-hardened LoRA adapter implementing ChatGPT.md Sec 7.2 STRICT budget rollback:
      - Snapshots BOTH trainable parameters AND full AdamW optimizer state BEFORE every epoch.
      - If post-epoch disjoint `x_src_val` drift > eps, RESTORES exact pre-epoch params + optimizer
        state, halves LR, boosts anchor lambda, and RE-RUNS the epoch (eliminating bilinear BA
        interpolation error and stale Adam moments!).
      - If still over budget after `max_retries_per_epoch`, strictly REVERTS to pre-epoch state
        so post-rollback budget violations == 0 mathematically.
    """
    n_boxes = sum(int(a.shape[0]) for a in pseudo_per_img)
    if n_boxes < 4:
        return {"adapted": False, "student_adapt_s": 0.0, "budget_check_s": 0.0, "post_rollback_violations": 0}

    t0 = time.perf_counter()
    budget_check_s = 0.0
    is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
    is_tv = family in ("fasterrcnn_r50_v2", "retinanet_r50_v2", "fcos_r50")
    if is_yolo:
        SC._ensure_yolo_loss_args(model)

    eff_lr_bn = lr_bn if is_yolo else min(lr_bn, 8e-4)
    eff_lr_body = lr_body if is_yolo else min(lr_body, 2.5e-4)
    eff_lam = (lambda_anchor * 0.12) if is_tv else lambda_anchor
    eff_eps = None
    if budget_eps is not None:
        eff_eps = float(budget_eps) * (1.0 if is_yolo else (3.0 if is_tv else 6.0))
    use_bf16 = (not is_yolo) and (device.type == "cuda")

    src_ref_batches = cached_src_ref_batches or []
    src_val_refs = cached_src_val_refs or []

    param_groups, patched_lora = V2._select_param_groups(model, family, "lora_merged", eff_lr_bn, eff_lr_body, lora_rank=lora_rank)
    all_p = [p for g in param_groups for p in g["params"]]
    opt = torch.optim.AdamW(param_groups)
    active_imgs = [i for i, arr in enumerate(pseudo_per_img) if arr.shape[0] > 0]
    Rf = float(R)
    rng = np.random.default_rng(20261229)

    n_steps = n_retries = n_reverts = n_post_viol = 0
    cur_lam = float(eff_lam)
    cur_lr_scale = 1.0
    final_drift = 0.0

    def _run_one_epoch(perm: np.ndarray, step_offset: int) -> int:
        steps_ep = 0
        for s in range(0, len(perm), batch_size):
            b_ids = perm[s:s + batch_size]
            if len(b_ids) == 0:
                continue
            xb = x_tcal[b_ids].to(device, non_blocking=True)
            b_idx_l, cls_l, box_l = [], [], []
            for bi, idx in enumerate(b_ids):
                arr = pseudo_per_img[int(idx)]
                if arr.shape[0] == 0:
                    continue
                x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
                cx = np.clip(0.5 * (x1 + x2) / Rf, 0.0, 1.0)
                cy = np.clip(0.5 * (y1 + y2) / Rf, 0.0, 1.0)
                bw = np.clip((x2 - x1) / Rf, 1e-3, 1.0)
                bh = np.clip((y2 - y1) / Rf, 1e-3, 1.0)
                b_idx_l.append(np.full((arr.shape[0],), float(bi), dtype=np.float32))
                cls_l.append(arr[:, 5:6].astype(np.float32))
                box_l.append(np.stack([cx, cy, bw, bh], axis=1).astype(np.float32))
            if not b_idx_l:
                continue
            b_in = {
                "img": xb,
                "batch_idx": torch.from_numpy(np.concatenate(b_idx_l, axis=0)).to(device),
                "cls": torch.from_numpy(np.concatenate(cls_l, axis=0)).to(device),
                "bboxes": torch.from_numpy(np.concatenate(box_l, axis=0)).to(device),
            }
            opt.zero_grad(set_to_none=True)
            model.train()
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if is_yolo:
                    l_det = V25._yolo_decoupled_clsloc_loss(
                        model, xb, b_in, [np.ones((1,), dtype=np.float32)] * len(b_ids),
                        [np.ones((1,), dtype=np.float32)] * len(b_ids), decoupled=False,
                    )
                elif family == "rtdetr_l":
                    loss_vec, _ = model(b_in)
                    l_det = loss_vec.sum() / max(xb.shape[0], 1)
                else:
                    imgs_l, targets_l = batch_to_frcnn_inputs(
                        {"img": xb.cpu(), "batch_idx": b_in["batch_idx"].cpu(), "cls": b_in["cls"].cpu(), "bboxes": b_in["bboxes"].cpu()},
                        R, device,
                    )
                    l_det = sum(model(imgs_l, targets_l).values())
            if not bool(torch.isfinite(l_det).item()):
                continue
            l_det.backward()
            del l_det

            anc_ok = True
            if cur_lam > 0.0 and src_ref_batches and x_src_anchor is not None:
                sb_idx = (step_offset + steps_ep) % len(src_ref_batches)
                xb_s = x_src_anchor[sb_idx * batch_size:(sb_idx + 1) * batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    cur_s = C2._extract_source_anchor_tensor(model, family, xb_s, nc)
                    ref_s = [t.to(device, non_blocking=True) for t in src_ref_batches[sb_idx]]
                    l_anc = C2._source_anchor_loss(cur_s, ref_s, family, nc, R)
                anc_ok = bool(torch.isfinite(l_anc).item())
                if anc_ok:
                    (cur_lam * l_anc).backward()
                del l_anc, cur_s, ref_s

            if anc_ok:
                torch.nn.utils.clip_grad_norm_(all_p, 3.0)
                opt.step()
                steps_ep += 1
            else:
                opt.zero_grad(set_to_none=True)
        return steps_ep

    try:
        base_lrs = [g["lr"] for g in opt.param_groups]
        for ep in range(epochs):
            # Cosine decay multiplier
            cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * cos_mult * cur_lr_scale

            perm = rng.permutation(active_imgs)
            if eff_eps is None or not src_val_refs or x_src_val is None:
                n_steps += _run_one_epoch(perm, n_steps)
                continue

            # Snapshot BOTH parameters AND optimizer state on CPU before epoch!
            p_snap = [p.detach().cpu().clone() for p in all_p]
            opt_snap = copy.deepcopy(opt.state_dict())

            accepted = False
            for attempt in range(max_retries_per_epoch + 1):
                steps_try = _run_one_epoch(perm, n_steps)
                tb = time.perf_counter()
                drift = V25._measure_source_func_drift(model, family, nc, R, x_src_val, src_val_refs, device, batch_size=8)
                budget_check_s += time.perf_counter() - tb
                if drift <= eff_eps:
                    final_drift = drift
                    n_steps += steps_try
                    accepted = True
                    break
                # Strict restore of BOTH weights AND optimizer moments!
                with torch.no_grad():
                    for p, ps in zip(all_p, p_snap):
                        p.data.copy_(ps.to(device))
                opt.load_state_dict(opt_snap)
                cur_lr_scale *= 0.5
                cur_lam *= 1.5
                for g, blr in zip(opt.param_groups, base_lrs):
                    g["lr"] = blr * cos_mult * cur_lr_scale
                if attempt < max_retries_per_epoch:
                    n_retries += 1
                else:
                    n_reverts += 1
                    tb = time.perf_counter()
                    final_drift = V25._measure_source_func_drift(model, family, nc, R, x_src_val, src_val_refs, device, batch_size=8)
                    budget_check_s += time.perf_counter() - tb
                    if final_drift > eff_eps + 1e-4:
                        n_post_viol += 1
            if not accepted:
                # Already cleanly reverted to pre-epoch state; stop remaining epochs if LR exhausted
                if cur_lr_scale < 0.125:
                    break
    finally:
        if patched_lora:
            V2.merge_and_detach_conv_lora(patched_lora)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    return {
        "adapted": n_steps > 0,
        "epochs": epochs,
        "n_steps": n_steps,
        "n_budget_retries": n_retries,
        "n_budget_reverts": n_reverts,
        "post_rollback_violations": n_post_viol,
        "final_src_val_drift": round(final_drift, 4),
        "student_adapt_s": round(time.perf_counter() - t0 - budget_check_s, 2),
        "budget_check_s": round(budget_check_s, 2),
        "online_src_anchor_imgs": int(x_src_anchor.shape[0]) if (lambda_anchor > 0 and x_src_anchor is not None) else 0,
        "deploy_passes": 1.0,
    }


def run_step_control_audit(
    ckpt_path: str,
    dataset_name: str,
    n_calib: int = 128,
    real_only: bool = True,
    protocol_seed: int = 20261218,
    coco_workers: int = 4,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    """P0-2: Fair Equal-Step Control (`lora_r4_4ep` vs `lora_r4_9ep` vs `prog2r_no_budg` vs `prog2r_strict_budg` vs `isolated_sf`)."""
    t0 = time.time()
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    group_map = E4._load_group_map(ds_cfg["split_csv"])
    suite = ECF.DATASET_SUITES[dataset_name]

    model, meta = load_trained_cross_family(ckpt_path, device=device, classes_hint=classes)
    family = meta["family"]
    R = int(meta["imgsz"])
    cond = meta["args"].get("condition", "rgb_full")
    is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
    use_bf16 = (not is_yolo) and (device.type == "cuda")

    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_ref_split"]),
        key=lambda r: r["image_id"],
    )
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(192, max(96, len(all_src_ref) - 64))
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    W0, H0 = int(float(src_ref_rows[0]["width"])), int(float(src_ref_rows[0]["height"]))
    g0 = S.letterbox_geometry(W0, H0, R)
    cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, cond, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    x_src_anchor = x_ref[:64].clone()
    x_src_val = x_ref[64:min(96, x_ref.shape[0])].clone()
    del ds_ref, x_ref

    src_ref_batches, src_val_refs = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, x_src_anchor.shape[0], 4):
            xb_s = x_src_anchor[i:i + 4].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                src_ref_batches.append([t.detach().float().cpu() for t in C2._extract_source_anchor_tensor(model, family, xb_s, nc)])
        for i in range(0, x_src_val.shape[0], 8):
            xb_v = x_src_val[i:i + 8].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                src_val_refs.append([t.detach().float().cpu() for t in C2._extract_source_anchor_tensor(model, family, xb_v, nc)])

    src_eval_rows = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_eval_split"]),
        key=lambda r: r["image_id"],
    )
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, cond, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, cond, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}
    full_w_snap = V2._snapshot_full_weights(model)

    prepared = []
    views_meta: dict[str, tuple[list[dict], list[dict]]] = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in suite["target_specs"]:
        tname = tspec["name"]
        if (tspec.get("synthetic_scale") is not None) or (tspec.get("stress_mode") is not None):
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
        ds_cal = CachedTensorViewDataset(cal_pool, ds_root, cond, R, brightness_scale=1.0, workers=8)
        idx_sel = sorted(np.random.default_rng(protocol_seed + 13).choice(len(cal_pool), size=min(n_calib, len(cal_pool)), replace=False).tolist())
        x_tcal_u8 = ds_cal.arr[idx_sel].clone()
        del ds_cal
        t_imgs, t_gts = ground_truth_for(tgt_rows, cond, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
        vkey = f"tgt_{tname}"
        views_meta[vkey] = (t_imgs, t_gts)
        t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
        prepared.append((tname, x_tcal_u8, tgt_rows, t_imgs, t_gts, vkey, t_id_map))

    results_t: dict[str, Any] = {}
    print(f"\n=== [P0-2 STEP CONTROL] {os.path.basename(os.path.dirname(ckpt_path))} ({family} on {dataset_name}, N={n_calib}) ===", flush=True)
    with ProcessPoolExecutor(
        max_workers=min(max(1, coco_workers), 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        V2._restore_full_weights(model, full_w_snap)
        dt_sb = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_base = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_sb)).result()

        for tname, x_tcal_u8, tgt_rows, t_imgs, t_gts, vkey, t_id_map in prepared:
            x_tcal = x_tcal_u8.to(torch.float32) / 255.0
            t_eval_ds = CachedTensorViewDataset(tgt_rows, ds_root, cond, R, brightness_scale=1.0, workers=8)
            tgt_pack = {
                "loader": DataLoader(t_eval_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": t_eval_ds,
            }

            def _eval_pair(tag_m: str) -> dict[str, Any]:
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                f_t = coco_pool.submit(P._eval_compact_worker, (f"{tag_m}_t", vkey, dt_t))
                f_s = coco_pool.submit(P._eval_compact_worker, (f"{tag_m}_s", "src", dt_s))
                _, tm = f_t.result()
                _, sm = f_s.result()
                wc = min(sm["per_class_ap"][c] - src_base["per_class_ap"][c] for c in classes if c in sm["per_class_ap"] and c in src_base["per_class_ap"])
                return {
                    "d_tgt_pp": round(tm["primary_ap"] - tgt_base["primary_ap"], 3),
                    "d_src_pp": round(sm["primary_ap"] - src_base["primary_ap"], 3),
                    "worst_cls_delta_pp": round(float(wc), 3),
                }

            V2._restore_full_weights(model, full_w_snap)
            dt_tb = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
            _, tgt_base = coco_pool.submit(P._eval_compact_worker, ("tgt_base", vkey, dt_tb)).result()

            t_tent0 = time.perf_counter()
            ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal, device, method="tent", batch_size=4)
            tent_dts = V2._infer_all(model, family, nc, R, x_tcal, device, batch_size=32 if is_yolo else 16)
            tent_gen_s = round(time.perf_counter() - t_tent0, 2)
            V2._restore_full_weights(model, full_w_snap)

            t_cons0 = time.perf_counter()
            cons = V25.build_sf_decorrelated_consensus(
                model, family, nc, R, cbox, full_w_snap, x_tcal, device,
                eval_bs=32, precomputed_tent_dts=tent_dts,
            )
            teacher_and_fuse_s = round(time.perf_counter() - t_cons0, 2)
            pseudo_sf = cons["pseudo_per_img"]

            methods: dict[str, Any] = {}

            V2._restore_full_weights(model, full_w_snap)
            st1 = adapt_strict_budget_lora(
                model, family, nc, R, x_tcal, pseudo_sf, x_src_anchor, None, device,
                lora_rank=4, epochs=4, lambda_anchor=3.0, budget_eps=None, cached_src_ref_batches=src_ref_batches,
            )
            methods["lora_r4_4ep"] = {**_eval_pair("r4_4"), **st1, "tent_gen_s": tent_gen_s, "teacher_fuse_s": teacher_and_fuse_s}

            V2._restore_full_weights(model, full_w_snap)
            st2 = adapt_strict_budget_lora(
                model, family, nc, R, x_tcal, pseudo_sf, x_src_anchor, None, device,
                lora_rank=4, epochs=9, lambda_anchor=3.0, budget_eps=None, cached_src_ref_batches=src_ref_batches,
            )
            methods["lora_r4_9ep"] = {**_eval_pair("r4_9"), **st2, "tent_gen_s": tent_gen_s, "teacher_fuse_s": teacher_and_fuse_s}

            V2._restore_full_weights(model, full_w_snap)
            st3_r1 = adapt_strict_budget_lora(
                model, family, nc, R, x_tcal, pseudo_sf, x_src_anchor, None, device,
                lora_rank=4, epochs=4, lambda_anchor=3.0, budget_eps=None, cached_src_ref_batches=src_ref_batches,
            )
            t_r2f0 = time.perf_counter()
            r1_dts = V2._infer_all(model, family, nc, R, x_tcal, device, batch_size=32 if is_yolo else 16)
            r1_hf = V2._unflip_dets_dict(V2._infer_all(model, family, nc, R, V2._hflip_content_tensor(x_tcal, cbox), device, batch_size=32 if is_yolo else 16), cbox)
            cons_r2 = V25.build_sf_decorrelated_consensus(
                model, family, nc, R, cbox, full_w_snap, x_tcal, device, eval_bs=32,
                extra_states={"r1_student": r1_dts, "r1_hflip": r1_hf}, cached_base_dts=cons["s_dts"],
            )
            r2_fuse_s = round(time.perf_counter() - t_r2f0, 2)
            V2._restore_full_weights(model, full_w_snap)
            st3_r2 = adapt_strict_budget_lora(
                model, family, nc, R, x_tcal, cons_r2["pseudo_per_img"], x_src_anchor, None, device,
                lora_rank=4, epochs=5, lambda_anchor=3.0, budget_eps=None, cached_src_ref_batches=src_ref_batches,
            )
            methods["prog2r_no_budget_4p5"] = {
                **_eval_pair("p2_nb"), **st3_r2,
                "tent_gen_s": tent_gen_s, "r1_adapt_s": st3_r1["student_adapt_s"], "r2_fuse_s": r2_fuse_s,
                "total_calib_s": round(tent_gen_s + teacher_and_fuse_s + st3_r1["student_adapt_s"] + r2_fuse_s + st3_r2["student_adapt_s"], 2),
            }

            V2._restore_full_weights(model, full_w_snap)
            st4_r2 = adapt_strict_budget_lora(
                model, family, nc, R, x_tcal, cons_r2["pseudo_per_img"], x_src_anchor, x_src_val, device,
                lora_rank=4, epochs=5, lambda_anchor=3.0, budget_eps=0.18,
                cached_src_ref_batches=src_ref_batches, cached_src_val_refs=src_val_refs,
            )
            methods["prog2r_strict_budget_4p5"] = {
                **_eval_pair("p2_sb"), **st4_r2,
                "tent_gen_s": tent_gen_s, "r1_adapt_s": st3_r1["student_adapt_s"], "r2_fuse_s": r2_fuse_s,
                "total_calib_s": round(tent_gen_s + teacher_and_fuse_s + st3_r1["student_adapt_s"] + r2_fuse_s + st4_r2["student_adapt_s"] + st4_r2["budget_check_s"], 2),
            }

            V2._restore_full_weights(model, full_w_snap)
            st5 = adapt_strict_budget_lora(
                model, family, nc, R, x_tcal, pseudo_sf, None, None, device,
                lora_rank=4, epochs=4, lambda_anchor=0.0, budget_eps=None,
                cached_src_ref_batches=None, cached_src_val_refs=None,
            )
            methods["isolated_sf_lora_r4"] = {
                **_eval_pair("iso_sf"), **st5,
                "strictly_source_free": True, "tent_gen_s": tent_gen_s, "teacher_fuse_s": teacher_and_fuse_s,
            }

            print(
                f"  [{tname:<14}] base={tgt_base['primary_ap']:5.2f}% | "
                f"r4_4ep={methods['lora_r4_4ep']['d_tgt_pp']:+5.2f}/{methods['lora_r4_4ep']['d_src_pp']:+5.2f} | "
                f"r4_9ep={methods['lora_r4_9ep']['d_tgt_pp']:+5.2f}/{methods['lora_r4_9ep']['d_src_pp']:+5.2f} | "
                f"p2_nobudg={methods['prog2r_no_budget_4p5']['d_tgt_pp']:+5.2f}/{methods['prog2r_no_budget_4p5']['d_src_pp']:+5.2f} | "
                f"p2_strict={methods['prog2r_strict_budget_4p5']['d_tgt_pp']:+5.2f}/{methods['prog2r_strict_budget_4p5']['d_src_pp']:+5.2f} "
                f"(ret={st4_r2['n_budget_retries']},rev={st4_r2['n_budget_reverts']},viol={st4_r2['post_rollback_violations']}) | "
                f"isoSF={methods['isolated_sf_lora_r4']['d_tgt_pp']:+5.2f}/{methods['isolated_sf_lora_r4']['d_src_pp']:+5.2f}",
                flush=True,
            )
            results_t[tname] = {"base_ap": round(tgt_base["primary_ap"], 3), "methods": methods}
            del t_eval_ds, x_tcal
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "mode": "step_control", "dataset": dataset_name, "family": family, "imgsz": R,
        "ckpt": ckpt_path, "n_calib": n_calib, "elapsed_sec": round(time.time() - t0, 1),
        "targets": results_t,
    }


def main() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["resolution", "step_control"], required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--dataset", default="bdd100k")
    ap.add_argument("--n_calib", type=int, default=128)
    ap.add_argument("--n_eval_imgs", type=int, default=256)
    ap.add_argument("--real_only", action="store_true")
    ap.add_argument("--coco_workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "resolution":
        res = run_resolution_audit(args.ckpts, dataset_name=args.dataset, n_eval_imgs=args.n_eval_imgs, device=dev)
    else:
        res = run_step_control_audit(
            args.ckpts[0], dataset_name=args.dataset, n_calib=args.n_calib,
            real_only=args.real_only, coco_workers=args.coco_workers, device=dev,
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[SAVED P0 AUDIT] {args.out}", flush=True)


if __name__ == "__main__":
    main()
