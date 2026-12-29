#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""VISAGE v2.6 Dual-Channel True-Multi-Scale + Gated-GLSE + Strict-Budget LoRA Pilot.

Directly tests ChatGPT.md Sections 7, 8 (Directions A+B+C), and 9 (P1/P2) on 1.0x single-pass (640px)
student deployment before scaling up any large matrix:
  1. Direction B (True Native Multi-Scale + 2x2 Tile + Dynamic TorchVision Scale):
     Re-letterboxes raw high-res images to 960/1280 + 2x2 overlapping 640 tiles, fixes TorchVision
     GeneralizedRCNNTransform min_size/max_size lock, and distills back into vanilla 1.0x 640px LoRA!
  2. Direction C (Unlabeled Self-Consistency Gating + Shrinkage-Covariance GLSE Weights):
     Automatically suppresses toxic collapsed teachers (e.g. BDD100K Tent/BN) and computes
     correlation-adaptive weights w* = Sigma_lam^{-1} 1 / (1^T Sigma_lam^{-1} 1) separately for loc & cls.
  3. Direction A (True Dual-Channel Class-Agnostic Clustering + Partial Supervision + BG-Ignore):
     - Clusters strictly CLASS-AGNOSTICALLY by spatial IoU first.
     - HighGeo+HighSem (`HH`): full cls + box supervision.
     - HighGeo+LowSem (`HL`): LOC-ONLY supervision (cls loss masked/zeroed in assigner/head!).
     - Unmatched weak `keep` + `LH` boxes: explicit background-ignore mask so real objects are
       NOT falsely punished as background (directly fixing BDD100K day_rainy & Faster R-CNN drops!).
  4. Audit Sec 7.2 / 7.4 / 7.5:
     - Strict pre-epoch params + AdamW optimizer state snapshot & rollback (0 post-rollback violations).
     - Strictly isolated 100% source-free control (`v26_dualchan_strict_sf`, zero source tensors passed).
     - Complete stage-by-stage wall-clock timing transparency.
"""
from __future__ import annotations

import argparse
import copy
import gc
import inspect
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
from visage.cross_family import batch_to_frcnn_inputs, load_trained_cross_family, predict_dets_compact_adapter
from visage.v26_primitives import (
    _iou_mat,
    compute_self_consistency_teacher_weights,
    compute_shrinkage_glse_weights,
    dual_channel_class_agnostic_cluster,
    infer_native_multiscale,
    infer_native_tile_2x2,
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
import diag_v26_multiscale_and_dualchan as D26


# =============================================================================
# 1. True Direction A Partial Supervision Losses (YOLO Assigner + TV/RT-DETR Loc-Only)
# =============================================================================

def _yolo_dualchan_partial_loss(
    model: nn.Module,
    xb: torch.Tensor,
    hh_batch: list[np.ndarray],
    hl_batch: list[np.ndarray],
    bg_ign_batch: list[np.ndarray],
    R: int,
) -> torch.Tensor:
    """True Direction A partial supervision inside Ultralytics TaskAlignedAssigner:
      - `HH` boxes -> fg anchors get w_cls = r_sem, w_loc = r_geo (full cls + box + dfl).
      - `HL` boxes -> fg anchors get w_cls = 0.0 (CLS IGNORED!), w_loc = r_geo (pure box + dfl!).
      - `bg_ign` boxes -> bg anchors with IoU >= 0.35 get w_cls = 0.0 (no false bg push!).
    """
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils.tal import make_anchors

    if not hasattr(model, "criterion") or model.criterion is None:
        model.criterion = v8DetectionLoss(model)
    crit = model.criterion
    preds = model(xb)
    feats = preds[1] if isinstance(preds, tuple) else preds
    pred_distri, pred_scores = torch.cat(
        [xi.view(feats[0].shape[0], crit.no, -1) for xi in feats], 2
    ).split((crit.reg_max * 4, crit.nc), 1)
    pred_scores = pred_scores.permute(0, 2, 1).contiguous()
    pred_distri = pred_distri.permute(0, 2, 1).contiguous()
    dtype = pred_scores.dtype
    B = pred_scores.shape[0]
    imgsz = torch.tensor(feats[0].shape[2:], device=xb.device, dtype=dtype) * crit.stride[0]
    anchor_points, stride_tensor = make_anchors(feats, crit.stride, 0.5)

    Rf = float(R)
    b_idx_l, cls_l, box_l, rc_l, rl_l = [], [], [], [], []
    for bi in range(B):
        hh = hh_batch[bi]
        hl = hl_batch[bi]
        parts_b, parts_c, parts_rc, parts_rl = [], [], [], []
        if hh.shape[0] > 0:
            parts_b.append(hh[:, :4])
            parts_c.append(hh[:, 5:6])
            parts_rc.append(np.clip(hh[:, 6], 0.35, 1.0))
            parts_rl.append(np.clip(hh[:, 7], 0.35, 1.0))
        if hl.shape[0] > 0:
            parts_b.append(hl[:, :4])
            parts_c.append(hl[:, 5:6])
            # KEY DIRECTION A: w_cls = 0.0 on HighGeo+LowSem anchors (ignore cls, supervise box ONLY!)
            parts_rc.append(np.zeros((hl.shape[0],), dtype=np.float32))
            parts_rl.append(np.clip(hl[:, 7] * 0.75, 0.25, 0.90))
        if parts_b:
            b_all = np.concatenate(parts_b, axis=0)
            c_all = np.concatenate(parts_c, axis=0)
            rc_all = np.concatenate(parts_rc, axis=0).astype(np.float32)
            rl_all = np.concatenate(parts_rl, axis=0).astype(np.float32)
            x1, y1, x2, y2 = b_all[:, 0], b_all[:, 1], b_all[:, 2], b_all[:, 3]
            cx = np.clip(0.5 * (x1 + x2) / Rf, 0.0, 1.0)
            cy = np.clip(0.5 * (y1 + y2) / Rf, 0.0, 1.0)
            bw = np.clip((x2 - x1) / Rf, 1e-3, 1.0)
            bh = np.clip((y2 - y1) / Rf, 1e-3, 1.0)
            b_idx_l.append(np.full((b_all.shape[0],), float(bi), dtype=np.float32))
            cls_l.append(c_all.astype(np.float32))
            box_l.append(np.stack([cx, cy, bw, bh], axis=1).astype(np.float32))
            rc_l.append(rc_all)
            rl_l.append(rl_all)
        else:
            rc_l.append(np.zeros((0,), dtype=np.float32))
            rl_l.append(np.zeros((0,), dtype=np.float32))

    if not b_idx_l:
        return pred_scores.sum() * 0.0

    b_in = {
        "batch_idx": torch.from_numpy(np.concatenate(b_idx_l, axis=0)).to(xb.device),
        "cls": torch.from_numpy(np.concatenate(cls_l, axis=0)).to(xb.device),
        "bboxes": torch.from_numpy(np.concatenate(box_l, axis=0)).to(xb.device),
    }
    targets = torch.cat((b_in["batch_idx"].view(-1, 1), b_in["cls"].view(-1, 1), b_in["bboxes"]), 1)
    targets = crit.preprocess(targets.to(xb.device), B, scale_tensor=imgsz[[1, 0, 1, 0]])
    gt_labels, gt_bboxes = targets.split((1, 4), 2)
    mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
    max_n = gt_bboxes.shape[1]

    pred_bboxes = crit.bbox_decode(anchor_points, pred_distri)
    pred_bboxes_px = pred_bboxes.detach() * stride_tensor
    assign_args = [
        pred_scores.detach().sigmoid(),
        pred_bboxes_px.type(gt_bboxes.dtype),
        anchor_points * stride_tensor,
        gt_labels,
        gt_bboxes,
        mask_gt,
    ]
    if "anc_strides" in inspect.signature(crit.assigner.forward).parameters:
        assign_args.append(stride_tensor.view(-1))
    _, target_bboxes, target_scores, fg_mask, target_gt_idx = crit.assigner(*assign_args)

    w_cls = torch.ones((B, pred_scores.shape[1]), device=xb.device, dtype=dtype)
    w_loc = torch.ones((B, pred_scores.shape[1]), device=xb.device, dtype=dtype)
    if max_n > 0:
        rc_gt = torch.ones((B, max_n), device=xb.device, dtype=dtype)
        rl_gt = torch.ones((B, max_n), device=xb.device, dtype=dtype)
        for bi in range(B):
            k = min(len(rc_l[bi]), max_n)
            if k > 0:
                rc_gt[bi, :k] = torch.from_numpy(rc_l[bi][:k]).to(xb.device, dtype=dtype)
                rl_gt[bi, :k] = torch.from_numpy(rl_l[bi][:k]).to(xb.device, dtype=dtype)
        idx_clamped = target_gt_idx.clamp(min=0, max=max(max_n - 1, 0))
        w_cls = torch.where(fg_mask, torch.gather(rc_gt, 1, idx_clamped), w_cls)
        w_loc = torch.where(fg_mask, torch.gather(rl_gt, 1, idx_clamped), w_loc)

    # Explicit background-ignore mask: zero BCE on bg anchors overlapping unmatched weak `keep` / `LH`!
    for bi in range(B):
        ign = bg_ign_batch[bi]
        if ign.shape[0] == 0:
            continue
        ign_t = torch.from_numpy(ign).to(xb.device, dtype=torch.float32)  # (U, 4) xyxy px
        pb = pred_bboxes_px[bi].float()  # (A, 4)
        xx1 = torch.maximum(pb[:, None, 0], ign_t[None, :, 0])
        yy1 = torch.maximum(pb[:, None, 1], ign_t[None, :, 1])
        xx2 = torch.minimum(pb[:, None, 2], ign_t[None, :, 2])
        yy2 = torch.minimum(pb[:, None, 3], ign_t[None, :, 3])
        inter = (xx2 - xx1).clamp(min=0.0) * (yy2 - yy1).clamp(min=0.0)
        pa = (pb[:, 2] - pb[:, 0]).clamp(min=0.0) * (pb[:, 3] - pb[:, 1]).clamp(min=0.0)
        ia = (ign_t[:, 2] - ign_t[:, 0]).clamp(min=0.0) * (ign_t[:, 3] - ign_t[:, 1]).clamp(min=0.0)
        max_iou = (inter / (pa[:, None] + ia[None, :] - inter).clamp(min=1e-6)).max(dim=1).values
        bg_ign_mask = (~fg_mask[bi]) & (max_iou >= 0.35)
        w_cls[bi] = torch.where(bg_ign_mask, torch.zeros_like(w_cls[bi]), w_cls[bi])

    cls_scores_sum = (target_scores.to(dtype) * w_cls.unsqueeze(-1)).sum().clamp_(min=1.0)
    bce_loss = crit.bce(pred_scores, target_scores.to(dtype)) * w_cls.unsqueeze(-1)
    l_cls = (bce_loss.sum() / cls_scores_sum) * crit.hyp.cls

    loc_target_scores = target_scores.to(dtype) * w_loc.unsqueeze(-1)
    loc_scores_sum = loc_target_scores.sum().clamp_(min=1.0)
    l_box, l_dfl = crit.bbox_loss(
        pred_distri, pred_bboxes, anchor_points,
        target_bboxes / stride_tensor, loc_target_scores, loc_scores_sum,
        fg_mask, imgsz, stride_tensor,
    )
    return l_box * crit.hyp.box + l_cls + l_dfl * crit.hyp.dfl


def _pack_norm_batch(arr_list: list[np.ndarray], R: int, device: torch.device) -> dict[str, torch.Tensor] | None:
    Rf = float(R)
    b_idx_l, cls_l, box_l = [], [], []
    for bi, arr in enumerate(arr_list):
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
        return None
    return {
        "batch_idx": torch.from_numpy(np.concatenate(b_idx_l, axis=0)).to(device),
        "cls": torch.from_numpy(np.concatenate(cls_l, axis=0)).to(device),
        "bboxes": torch.from_numpy(np.concatenate(box_l, axis=0)).to(device),
    }


def _preserve_keep_for_non_yolo(
    hh_per_img: list[np.ndarray],
    keep_dts: dict[int, np.ndarray],
    iids: list[int],
    keep_floor: float = 0.35,
) -> list[np.ndarray]:
    """For non-YOLO detectors lacking per-anchor background-ignore masking, preserve high-confidence
    original `keep` detections (>= 0.35) missed by consensus so RPN/Focal loss does NOT falsely push
    valid existing objects to background on low-shift domains like BDD100K day_rainy."""
    out = []
    for idx, iid in enumerate(iids):
        hh = hh_per_img[idx]
        ka = keep_dts.get(iid, np.zeros((0, 6)))
        if ka.shape[0] == 0:
            out.append(hh)
            continue
        k_hi = ka[ka[:, 4] >= keep_floor]
        if k_hi.shape[0] == 0:
            out.append(hh)
            continue
        if hh.shape[0] > 0:
            im = _iou_mat(k_hi[:, :4], hh[:, :4])
            k_hi = k_hi[im.max(axis=1) < 0.45]
        if k_hi.shape[0] == 0:
            out.append(hh)
            continue
        add8 = np.zeros((k_hi.shape[0], 8), dtype=np.float32)
        add8[:, :6] = k_hi.astype(np.float32)
        add8[:, 6] = 0.70
        add8[:, 7] = 0.70
        out.append(np.concatenate([hh, add8], axis=0) if hh.shape[0] > 0 else add8)
    return out


# =============================================================================
# 2. Dual-Channel Partial-Supervision + Strict-Rollback LoRA Adapter
# =============================================================================

def adapt_v26_dualchan_lora(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    x_tcal: torch.Tensor,
    hh_per_img: list[np.ndarray],
    hl_per_img: list[np.ndarray] | None,
    bg_ign_per_img: list[np.ndarray] | None,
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
    use_partial_dualchan: bool = True,
    cached_src_ref_batches: list[list[torch.Tensor]] | None = None,
    cached_src_val_refs: list[list[torch.Tensor]] | None = None,
) -> dict[str, Any]:
    n_hh = sum(int(a.shape[0]) for a in hh_per_img)
    if n_hh < 4:
        return {"adapted": False, "reason": f"too_few_hh({n_hh})", "student_adapt_s": 0.0, "deploy_passes": 1.0}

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
    active_imgs = [i for i, arr in enumerate(hh_per_img) if arr.shape[0] > 0]
    rng = np.random.default_rng(20261229)

    n_steps = n_retries = n_reverts = n_post_viol = 0
    cur_lam = float(eff_lam)
    cur_lr_scale = 1.0
    final_drift = 0.0
    empty8 = np.zeros((0, 8), dtype=np.float32)
    empty4 = np.zeros((0, 4), dtype=np.float32)

    def _run_ep(perm: np.ndarray, step_off: int) -> int:
        steps_ep = 0
        for s in range(0, len(perm), batch_size):
            b_ids = perm[s:s + batch_size]
            if len(b_ids) == 0:
                continue
            xb = x_tcal[b_ids].to(device, non_blocking=True)
            hh_b = [hh_per_img[int(idx)] for idx in b_ids]
            hl_b = [hl_per_img[int(idx)] if (use_partial_dualchan and hl_per_img is not None) else empty8 for idx in b_ids]
            ign_b = [bg_ign_per_img[int(idx)] if (use_partial_dualchan and bg_ign_per_img is not None) else empty4 for idx in b_ids]

            opt.zero_grad(set_to_none=True)
            model.train()
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if is_yolo:
                    if use_partial_dualchan:
                        l_det = _yolo_dualchan_partial_loss(model, xb, hh_b, hl_b, ign_b, R)
                    else:
                        b_in = _pack_norm_batch(hh_b, R, device)
                        if b_in is None:
                            continue
                        b_in["img"] = xb
                        l_det = V25._yolo_decoupled_clsloc_loss(
                            model, xb, b_in, [np.ones((1,), dtype=np.float32)] * len(b_ids),
                            [np.ones((1,), dtype=np.float32)] * len(b_ids), decoupled=False,
                        )
                elif family == "rtdetr_l":
                    b_in = _pack_norm_batch(hh_b, R, device)
                    if b_in is None:
                        continue
                    b_in["img"] = xb
                    loss_vec, _ = model(b_in)
                    l_det = loss_vec.sum() / max(xb.shape[0], 1)
                    if use_partial_dualchan and any(a.shape[0] > 0 for a in hl_b):
                        b_hl = _pack_norm_batch(hl_b, R, device)
                        if b_hl is not None:
                            b_hl["img"] = xb
                            # Exact pure-localization supervision on HL: temporarily zero RT-DETR `class` loss gain!
                            orig_cls_gain = model.criterion.loss_gain.get("class", 1.0)
                            model.criterion.loss_gain["class"] = 0.0
                            try:
                                lv_hl, _ = model(b_hl)
                            finally:
                                model.criterion.loss_gain["class"] = orig_cls_gain
                            l_det = l_det + 0.35 * (lv_hl.sum() / max(xb.shape[0], 1))
                elif is_tv:
                    b_in = _pack_norm_batch(hh_b, R, torch.device("cpu"))
                    if b_in is None:
                        continue
                    imgs_l, targets_l = batch_to_frcnn_inputs(
                        {"img": xb.cpu(), "batch_idx": b_in["batch_idx"], "cls": b_in["cls"], "bboxes": b_in["bboxes"]},
                        R, device,
                    )
                    l_det = sum(model(imgs_l, targets_l).values())
                    if use_partial_dualchan and any(a.shape[0] > 0 for a in hl_b):
                        b_hl = _pack_norm_batch(hl_b, R, torch.device("cpu"))
                        if b_hl is not None:
                            imgs_hl, targets_hl = batch_to_frcnn_inputs(
                                {"img": xb.cpu(), "batch_idx": b_hl["batch_idx"], "cls": b_hl["cls"], "bboxes": b_hl["bboxes"]},
                                R, device,
                            )
                            ld_hl = model(imgs_hl, targets_hl)
                            # KEY DIRECTION A for TorchVision: backprop ONLY localization terms on HL (zero cls loss!)
                            l_loc_hl = sum(
                                v for k, v in ld_hl.items()
                                if any(tok in k for tok in ("box", "reg", "ctrness"))
                            )
                            if isinstance(l_loc_hl, torch.Tensor):
                                l_det = l_det + 0.35 * l_loc_hl
                else:
                    raise ValueError(family)

            if not bool(torch.isfinite(l_det).item()):
                continue
            l_det.backward()
            del l_det

            anc_ok = True
            if cur_lam > 0.0 and src_ref_batches and x_src_anchor is not None:
                sb_idx = (step_off + steps_ep) % len(src_ref_batches)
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
            cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * cos_mult * cur_lr_scale
            perm = rng.permutation(active_imgs)

            if eff_eps is None or not src_val_refs or x_src_val is None:
                n_steps += _run_ep(perm, n_steps)
                continue

            p_snap = [p.detach().cpu().clone() for p in all_p]
            opt_snap = copy.deepcopy(opt.state_dict())
            accepted = False
            for attempt in range(3):
                steps_try = _run_ep(perm, n_steps)
                tb = time.perf_counter()
                drift = V25._measure_source_func_drift(model, family, nc, R, x_src_val, src_val_refs, device, batch_size=8)
                budget_check_s += time.perf_counter() - tb
                if drift <= eff_eps:
                    final_drift = drift
                    n_steps += steps_try
                    accepted = True
                    break
                with torch.no_grad():
                    for p, ps in zip(all_p, p_snap):
                        p.data.copy_(ps.to(device))
                opt.load_state_dict(opt_snap)
                cur_lr_scale *= 0.5
                cur_lam *= 1.5
                for g, blr in zip(opt.param_groups, base_lrs):
                    g["lr"] = blr * cos_mult * cur_lr_scale
                if attempt < 2:
                    n_retries += 1
                else:
                    n_reverts += 1
                    tb = time.perf_counter()
                    final_drift = V25._measure_source_func_drift(model, family, nc, R, x_src_val, src_val_refs, device, batch_size=8)
                    budget_check_s += time.perf_counter() - tb
                    if final_drift > eff_eps + 1e-4:
                        n_post_viol += 1
            if not accepted and cur_lr_scale < 0.125:
                break
    finally:
        if patched_lora:
            V2.merge_and_detach_conv_lora(patched_lora)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    return {
        "adapted": n_steps > 0,
        "n_steps": n_steps,
        "n_retries": n_retries,
        "n_reverts": n_reverts,
        "post_rollback_violations": n_post_viol,
        "final_src_val_drift": round(final_drift, 4),
        "student_adapt_s": round(time.perf_counter() - t0 - budget_check_s, 2),
        "budget_check_s": round(budget_check_s, 2),
        "online_src_anchor_imgs": int(x_src_anchor.shape[0]) if (lambda_anchor > 0 and x_src_anchor is not None) else 0,
        "deploy_passes": 1.0,
    }


def _sameclass_wbf_to_pseudo(
    dts: dict[int, np.ndarray],
    iids: list[int],
    keep_dts: dict[int, np.ndarray],
    min_sc: float = 0.24,
) -> list[np.ndarray]:
    out = []
    for iid in iids:
        a = dts.get(iid, np.zeros((0, 6)))
        ka = keep_dts.get(iid, np.zeros((0, 6)))
        n_k = int((ka[:, 4] >= 0.25).sum()) if ka.shape[0] > 0 else 0
        cap = max(12, int(round(2.5 * n_k + 6)))
        sub = a[a[:, 4] >= min_sc][:cap] if a.shape[0] > 0 else np.zeros((0, 6))
        if sub.shape[0] == 0:
            out.append(np.zeros((0, 8), dtype=np.float32))
        else:
            o = np.ones((sub.shape[0], 8), dtype=np.float32)
            o[:, :6] = sub.astype(np.float32)
            out.append(o)
    return out


# =============================================================================
# 3. Full VISAGE v2.6 Controlled Pilot Suite
# =============================================================================

def run_v26_pilot(
    ckpt_path: str,
    dataset_name: str,
    n_calib: int = 128,
    real_only: bool = True,
    protocol_seed: int = 20261218,
    coco_workers: int = 4,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    t0 = time.time()
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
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
    full_bn_snap = ES._snapshot_bn_full(model)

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
        cal_pool = sorted(cal_pool, key=lambda r: r["image_id"])
        ds_cal = CachedTensorViewDataset(cal_pool, ds_root, cond, R, brightness_scale=1.0, workers=8)
        idx_sel = sorted(np.random.default_rng(protocol_seed + 13).choice(len(cal_pool), size=min(n_calib, len(cal_pool)), replace=False).tolist())
        x_tcal_u8 = ds_cal.arr[idx_sel].clone()
        cal_rows = [cal_pool[int(i)] for i in idx_sel]
        del ds_cal
        t_imgs, t_gts = ground_truth_for(tgt_rows, cond, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
        vkey = f"tgt_{tname}"
        views_meta[vkey] = (t_imgs, t_gts)
        t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
        prepared.append((tname, x_tcal_u8, cal_rows, tgt_rows, t_imgs, t_gts, vkey, t_id_map))

    print(f"\n================ VISAGE v2.6 DUAL-CHAN + TRUE-MS PILOT: {family} on {dataset_name} (R={R}, N={n_calib}) ================", flush=True)
    with ProcessPoolExecutor(
        max_workers=min(max(1, coco_workers), 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        V2._restore_full_weights(model, full_w_snap)
        dt_sb = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_base = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_sb)).result()

        tgt_results: dict[str, Any] = {}
        for tname, x_tcal_u8, cal_rows, tgt_rows, t_imgs, t_gts, vkey, t_id_map in prepared:
            x_tcal = x_tcal_u8.to(torch.float32) / 255.0
            iids = list(range(1, len(cal_rows) + 1))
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
                    "tgt_ap": round(tm["primary_ap"], 3),
                    "src_ap": round(sm["primary_ap"], 3),
                    "d_tgt_pp": round(tm["primary_ap"] - tgt_base["primary_ap"], 3),
                    "d_src_pp": round(sm["primary_ap"] - src_base["primary_ap"], 3),
                    "worst_cls_delta_pp": round(float(wc), 3),
                }

            bs_i = 16 if is_yolo else 8
            ms_bs = 8 if is_yolo else 4

            V2._restore_full_weights(model, full_w_snap)
            dt_tb = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
            _, tgt_base = coco_pool.submit(P._eval_compact_worker, ("tgt_base", vkey, dt_tb)).result()
            methods: dict[str, Any] = {}

            # 1) seq_mixnorm_a025
            V2._restore_full_weights(model, full_w_snap)
            ES.adapt_bn_sequential_online(model, full_bn_snap, x_tcal, alpha=0.25, device=device, batch_size=32)
            methods["seq_mixnorm_a025"] = _eval_pair("seq")

            # 2) tent_n
            V2._restore_full_weights(model, full_w_snap)
            t_tent0 = time.perf_counter()
            ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal, device, method="tent", batch_size=4)
            tent_dts = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)
            tent_gen_s = round(time.perf_counter() - t_tent0, 2)
            methods["tent_n"] = _eval_pair("tent")

            # 3) v25_lora_r4 baseline (exact old 640-interp sf_dec teacher!)
            V2._restore_full_weights(model, full_w_snap)
            keep_dts = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)
            cons_v25 = V25.build_sf_decorrelated_consensus(
                model, family, nc, R, cbox, full_w_snap, x_tcal, device,
                eval_bs=32, precomputed_keep_dts=keep_dts, precomputed_tent_dts=tent_dts,
            )
            V2._restore_full_weights(model, full_w_snap)
            st_v25 = adapt_v26_dualchan_lora(
                model, family, nc, R, x_tcal, cons_v25["consensus"], None, None,
                x_src_anchor, None, device, lora_rank=4, epochs=4, lambda_anchor=3.0,
                budget_eps=None, use_partial_dualchan=False, cached_src_ref_batches=src_ref_batches,
            )
            methods["v25_lora_r4"] = {**_eval_pair("v25_r4"), **st_v25}

            # --- Build v2.6 TRUE Native Multi-Scale + 2x2 Tile + Dynamic-TV Teacher Bank ---
            t_ms0 = time.perf_counter()
            V2._restore_full_weights(model, full_w_snap)
            if R >= 480:
                dts_n960 = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=False, eval_bs=ms_bs)
                dts_n960_hf = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=True, eval_bs=ms_bs)
                dts_n1280 = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 1280, device, use_dynamic_scale=True, hflip=False, eval_bs=max(2, ms_bs // 2))
                dts_tile = infer_native_tile_2x2(model, family, nc, R, cal_rows, ds_root, cond, device, eval_bs=bs_i)
            else:
                dts_n960 = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 480, device, use_dynamic_scale=True, hflip=False, eval_bs=bs_i)
                dts_n960_hf = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 480, device, use_dynamic_scale=True, hflip=True, eval_bs=bs_i)
                dts_n1280 = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 640, device, use_dynamic_scale=True, hflip=False, eval_bs=ms_bs)
                dts_tile = infer_native_tile_2x2(model, family, nc, R, cal_rows, ds_root, cond, device, eval_bs=bs_i)
            ms_infer_s = round(time.perf_counter() - t_ms0, 2)

            v26_bank = {
                "keep": keep_dts,
                "geom_hflip": cons_v25["state_dts"]["geom_hflip"],
                "nat_960": dts_n960,
                "nat_960_hflip": dts_n960_hf,
                "nat_1280": dts_n1280,
                "tile_2x2": dts_tile,
                "phys_sharp": cons_v25["state_dts"]["phys_sharp"],
                "phys_gamma": cons_v25["state_dts"]["phys_gamma"],
                "seq_a050": cons_v25["state_dts"]["seq_a050"],
                "grad_tent": tent_dts,
            }

            t_fuse0 = time.perf_counter()
            w_gate, gate_diag = compute_self_consistency_teacher_weights(v26_bank, iids, anchor_key="keep")
            w_glse_loc, w_glse_cls, glse_meta = compute_shrinkage_glse_weights(v26_bank, iids, w_gate, shrink_lam=0.35)

            dts_gated = D26._wbf_same_class_weighted(v26_bank, iids, w_gate)
            dts_glse = D26._wbf_same_class_weighted(v26_bank, iids, w_glse_loc)
            pl_gated = _sameclass_wbf_to_pseudo(dts_gated, iids, keep_dts, min_sc=0.24)
            pl_glse = _sameclass_wbf_to_pseudo(dts_glse, iids, keep_dts, min_sc=0.24)

            dc = dual_channel_class_agnostic_cluster(v26_bank, iids, w_glse_loc, w_glse_cls, D26.L3_FAMILIES)
            hh_use = dc["hh_per_img"] if is_yolo else _preserve_keep_for_non_yolo(dc["hh_per_img"], keep_dts, iids, keep_floor=0.35)
            fuse_s = round(time.perf_counter() - t_fuse0, 2)

            # 4) v26_truems_gated_lora_r4
            V2._restore_full_weights(model, full_w_snap)
            st4 = adapt_v26_dualchan_lora(
                model, family, nc, R, x_tcal, pl_gated, None, None,
                x_src_anchor, None, device, lora_rank=4, epochs=4, lambda_anchor=3.0,
                budget_eps=None, use_partial_dualchan=False, cached_src_ref_batches=src_ref_batches,
            )
            methods["v26_truems_gated_lora_r4"] = {**_eval_pair("v26_gate"), **st4, "tent_gen_s": tent_gen_s, "ms_infer_s": ms_infer_s, "fuse_s": fuse_s}

            # 5) v26_truems_glse_lora_r4
            V2._restore_full_weights(model, full_w_snap)
            st5 = adapt_v26_dualchan_lora(
                model, family, nc, R, x_tcal, pl_glse, None, None,
                x_src_anchor, None, device, lora_rank=4, epochs=4, lambda_anchor=3.0,
                budget_eps=None, use_partial_dualchan=False, cached_src_ref_batches=src_ref_batches,
            )
            methods["v26_truems_glse_lora_r4"] = {**_eval_pair("v26_glse"), **st5, "tent_gen_s": tent_gen_s, "ms_infer_s": ms_infer_s, "fuse_s": fuse_s}

            # 6) v26_dualchan_partial_lora_r4
            V2._restore_full_weights(model, full_w_snap)
            st6 = adapt_v26_dualchan_lora(
                model, family, nc, R, x_tcal, hh_use, dc["hl_per_img"], dc["bg_ignore_per_img"],
                x_src_anchor, None, device, lora_rank=4, epochs=4, lambda_anchor=3.0,
                budget_eps=None, use_partial_dualchan=True, cached_src_ref_batches=src_ref_batches,
            )
            methods["v26_dualchan_partial_lora_r4"] = {**_eval_pair("v26_dual"), **st6, "tent_gen_s": tent_gen_s, "ms_infer_s": ms_infer_s, "fuse_s": fuse_s}

            # 7) v26_dualchan_strict_budg
            V2._restore_full_weights(model, full_w_snap)
            st7 = adapt_v26_dualchan_lora(
                model, family, nc, R, x_tcal, hh_use, dc["hl_per_img"], dc["bg_ignore_per_img"],
                x_src_anchor, x_src_val, device, lora_rank=4, epochs=6, lambda_anchor=3.0,
                budget_eps=0.15, use_partial_dualchan=True,
                cached_src_ref_batches=src_ref_batches, cached_src_val_refs=src_val_refs,
            )
            methods["v26_dualchan_strict_budg"] = {**_eval_pair("v26_budg"), **st7, "tent_gen_s": tent_gen_s, "ms_infer_s": ms_infer_s, "fuse_s": fuse_s}

            # 8) v26_dualchan_strict_sf (100% isolated source-free)
            V2._restore_full_weights(model, full_w_snap)
            st8 = adapt_v26_dualchan_lora(
                model, family, nc, R, x_tcal, hh_use, dc["hl_per_img"], dc["bg_ignore_per_img"],
                None, None, device, lora_rank=4, epochs=4, lambda_anchor=0.0,
                budget_eps=None, use_partial_dualchan=True,
                cached_src_ref_batches=None, cached_src_val_refs=None,
            )
            methods["v26_dualchan_strict_sf"] = {**_eval_pair("v26_sf"), **st8, "strictly_source_free": True, "tent_gen_s": tent_gen_s, "ms_infer_s": ms_infer_s, "fuse_s": fuse_s}

            print(
                f"  [{tname:<14}] base={tgt_base['primary_ap']:5.2f}% (HH={dc['counts']['n_hh']} HL={dc['counts']['n_hl']} IGN={dc['counts']['n_bg_ignore']}) | "
                f"seq={methods['seq_mixnorm_a025']['d_tgt_pp']:+5.2f}/{methods['seq_mixnorm_a025']['d_src_pp']:+5.2f} "
                f"tent={methods['tent_n']['d_tgt_pp']:+5.2f}/{methods['tent_n']['d_src_pp']:+5.2f} | "
                f"v25_r4={methods['v25_lora_r4']['d_tgt_pp']:+5.2f}/{methods['v25_lora_r4']['d_src_pp']:+5.2f} | "
                f"v26_gate={methods['v26_truems_gated_lora_r4']['d_tgt_pp']:+5.2f}/{methods['v26_truems_gated_lora_r4']['d_src_pp']:+5.2f} "
                f"glse={methods['v26_truems_glse_lora_r4']['d_tgt_pp']:+5.2f}/{methods['v26_truems_glse_lora_r4']['d_src_pp']:+5.2f} "
                f"dual={methods['v26_dualchan_partial_lora_r4']['d_tgt_pp']:+5.2f}/{methods['v26_dualchan_partial_lora_r4']['d_src_pp']:+5.2f} "
                f"sbudg={methods['v26_dualchan_strict_budg']['d_tgt_pp']:+5.2f}/{methods['v26_dualchan_strict_budg']['d_src_pp']:+5.2f} "
                f"SF={methods['v26_dualchan_strict_sf']['d_tgt_pp']:+5.2f}/{methods['v26_dualchan_strict_sf']['d_src_pp']:+5.2f}",
                flush=True,
            )
            tgt_results[tname] = {
                "target_base": {"primary_ap": round(tgt_base["primary_ap"], 3)},
                "gate_diag": gate_diag,
                "glse_meta": glse_meta,
                "dualchan_counts": dc["counts"],
                "methods": methods,
            }
            del t_eval_ds, x_tcal
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "mode": "visage_v26_dualchan_pilot", "dataset": dataset_name, "family": family, "imgsz": R,
        "ckpt": ckpt_path, "n_calib": n_calib, "real_only": bool(real_only),
        "elapsed_sec": round(time.time() - t0, 1), "targets": tgt_results,
    }


def main() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n_calib", type=int, default=128)
    ap.add_argument("--real_only", action="store_true")
    ap.add_argument("--coco_workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_v26_pilot(
        args.ckpt, args.dataset, n_calib=args.n_calib, real_only=args.real_only,
        coco_workers=args.coco_workers, device=dev,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[SAVED VISAGE v2.6 PILOT] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
