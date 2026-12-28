#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P0/P1 Vertical Ablation & Trajectory-Aware Cross-Family C-TTA v2 Evaluator.

Directly implements all P0 & P1 experiments from the ChatGPT audit (2026-12-28):
  - P0-1 (`ctta_no_anchor`)      : Remove unlabeled source output anchor (lambda_anchor = 0).
  - P0-2 (`ctta_single_state_pl`): Single-state `keep` self-training pseudo-labels (no consensus).
  - P0-3 (`ctta_v2_traj_w`)      : Trajectory-Aware C-TTA weighting each consensus box by its 4-state
                                   response vector r_i = [s_keep, s_bn050, s_dua, s_phys] (support,
                                   geometric IoU stability, WBF score, minus DUA-only spike penalty).
  - P0-4 (`ctta_v2_traj_ign`)    : Trajectory-Aware weighting + Uncertain-Region negative-supervision
                                   masking (masks background BCE on anchors falling inside uncertain
                                   1-state or low-confidence candidate boxes — targets TiROD High).
  - P1-1 (`ctta_v2_auto_init`)   : Automatic unlabeled `keep` vs `a025` warm-start selector.
  - P1-2 & P1-3                  : Supports ALL 5 BN detector families (YOLO11n/v8n/11m, Faster R-CNN,
                                   RetinaNet, FCOS, RT-DETR-L) with spatially-aligned zero-label
                                   source anchoring and full compute/VRAM/source-access transparency.
"""
from __future__ import annotations

import argparse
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
from train_pilot import ground_truth_for
import bn_recalibration as BN
from bn_safety_observables import exact_stats_multi_layer_single_pass
from bdd100k_eval_suite import (
    CachedTensorViewDataset,
    ScaledContentViewDataset,
    apply_content_brightness_scale,
)
import prbn_gate0 as P
import exp4_output_feedback as E4
import exp5_blind_validation as E5
import exp5_dua_baseline as DUA
import eval_cross_family_pofa as ECF
import eval_supplements as ES
import eval_iror_oracle as IR
import eval_span_ctta as SC

AX3 = P.AX3


# =============================================================================
# 1. Trajectory-Aware Consensus & Uncertain-Region Builder
# =============================================================================

@torch.no_grad()
def build_trajectory_pseudo_targets(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    cbox: tuple[int, int, int, int],
    full_bn_snap: dict,
    ckpt_bn: dict,
    act_layers: list[str],
    d_ckpt: dict[str, np.ndarray],
    inv_gains: tuple[float, float, float],
    x_tcal_64: torch.Tensor,
    device: torch.device,
    min_support: int = 2,
    min_wbf_score: float = 0.25,
    min_geo_iou: float = 0.65,
    eval_bs: int = 32,
) -> dict[str, Any]:
    """Run 4 forward-only states {keep, bn_a050, dua_n64, phys_inv} on x_tcal_64 and extract:
      - `consensus_boxes`: per-img ndarray (K, 7): [x1, y1, x2, y2, wbf_score, cls0, traj_weight]
      - `single_keep_boxes`: per-img ndarray (K, 7): single-state keep >=0.25 (P0-2 ablation)
      - `uncertain_boxes`: per-img ndarray (M, 4): [x1, y1, x2, y2] candidates excluded from consensus
        (support==1 with score>=0.12 OR support>=2 with 0.08<=wbf_score<0.25) for P0-4 negative masking
      - `auto_init_stats`: unlabeled bn_a025 retention & count ratio vs keep for P1-1 auto-init
    """
    t0 = time.perf_counter()
    m1, m2 = act_layers[0], act_layers[1]
    N = int(x_tcal_64.shape[0])
    iids = list(range(1, N + 1))

    def _infer(x_in: torch.Tensor) -> dict[int, np.ndarray]:
        dl = infer_dets_list_adapter(model, family, x_in, R=R, nc=nc, device=device, conf=0.05, iou=0.7, max_det=150, batch_size=eval_bs)
        return {i + 1: arr.astype(np.float64) for i, arr in enumerate(dl)}

    s_dts: dict[str, dict[int, np.ndarray]] = {}
    ES._restore_bn_full(model, full_bn_snap)
    s_dts["keep"] = _infer(x_tcal_64)

    # Also measure lightweight bn_a025 unlabeled consistency for P1-1 auto-init
    P._apply_state_delta(model, ckpt_bn, {m1: 0.25 * d_ckpt[m1], m2: 0.25 * d_ckpt[m2]})
    dts_a025 = _infer(x_tcal_64)

    P._apply_state_delta(model, ckpt_bn, {m1: 0.50 * d_ckpt[m1], m2: 0.50 * d_ckpt[m2]})
    s_dts["bn_a050"] = _infer(x_tcal_64)

    ES._restore_bn_full(model, full_bn_snap)
    DUA.adapt_dua_one_shot(model, x_tcal_64, device, dua_batch_size=4)
    s_dts["dua_n64"] = _infer(x_tcal_64)

    ES._restore_bn_full(model, full_bn_snap)
    y0, y1, x0, x1 = cbox
    x_pinv = IR._make_rgb_gain_transform(inv_gains)(x_tcal_64.clone(), y0, y1, x0, x1)
    s_dts["phys_inv"] = _infer(x_pinv)
    del x_pinv
    ES._restore_bn_full(model, full_bn_snap)

    # Compute unlabeled retention of keep@0.25 under bn_a025
    n_keep_25 = n_ret_25 = n_a025_25 = 0
    keep_sc_sum = a025_sc_sum = 0.0
    for iid in iids:
        k_arr = s_dts["keep"][iid]
        k25 = k_arr[k_arr[:, 4] >= 0.25] if k_arr.shape[0] else k_arr
        a_arr = dts_a025[iid]
        a25 = a_arr[a_arr[:, 4] >= 0.25] if a_arr.shape[0] else a_arr
        n_keep_25 += k25.shape[0]
        n_a025_25 += a25.shape[0]
        keep_sc_sum += float(k25[:, 4].sum()) if k25.shape[0] else 0.0
        a025_sc_sum += float(a25[:, 4].sum()) if a25.shape[0] else 0.0
        if k25.shape[0] and a25.shape[0]:
            pairs, _ = E4.greedy_match_same_class(a25, k25, iou_thr=0.5)
            n_ret_25 += len(pairs)
    a025_ret = n_ret_25 / max(n_keep_25, 1)
    a025_ratio = n_a025_25 / max(n_keep_25, 1)
    a025_mean_delta = (a025_sc_sum / max(n_a025_25, 1)) - (keep_sc_sum / max(n_keep_25, 1))

    states = ["keep", "bn_a050", "dua_n64", "phys_inv"]
    cl_by_img = IR.cluster_multistate_detections(states, s_dts, iids, iou_thr=0.55, min_conf=0.05)

    consensus_per_img: list[np.ndarray] = []
    single_keep_per_img: list[np.ndarray] = []
    uncertain_per_img: list[np.ndarray] = []
    n_cons = n_single = n_unc = n_rescued = 0

    for iid in iids:
        # P0-2 single-state keep pseudo-boxes (conf >= 0.25, uniform weight=1.0)
        ka = s_dts["keep"][iid]
        k25 = ka[ka[:, 4] >= 0.25] if ka.shape[0] else np.zeros((0, 6), dtype=np.float64)
        if k25.shape[0] > 0:
            sk = np.concatenate([k25[:, :6], np.ones((k25.shape[0], 1), dtype=np.float64)], axis=1).astype(np.float32)
            n_single += sk.shape[0]
        else:
            sk = np.zeros((0, 7), dtype=np.float32)
        single_keep_per_img.append(sk)

        kept = []
        unc = []
        for cl in cl_by_img.get(iid, []):
            mem = cl["members"]  # dict[state_idx -> (box, score)]
            supp = len(mem)
            wbf_s = float(cl["wbf_score"])
            x1b, y1b, x2b, y2b = cl["wbf_box"]
            if (x2b - x1b) <= 2.0 or (y2b - y1b) <= 2.0:
                continue
            r_vec = [float(mem[si][1]) if si in mem else 0.0 for si in range(4)]
            s_keep, s_bn, s_dua, s_phys = r_vec
            if supp >= 2:
                boxes_m = np.asarray([b for b, _ in mem.values()], dtype=np.float64)
                iou_m = IR._box_iou_matrix(boxes_m, boxes_m)
                geo = float(np.mean(iou_m[np.triu_indices(boxes_m.shape[0], k=1)]))
            else:
                geo = 0.0

            if supp >= min_support and wbf_s >= min_wbf_score and geo >= min_geo_iou:
                # Trajectory-Aware reliability weight w_i in [0.25, 1.35]
                supp_frac = (supp - 1.0) / 3.0
                dua_only_spike = 0.25 if (s_dua >= 0.25 and max(s_keep, s_bn, s_phys) < 0.12) else 0.0
                w_i = float(np.clip(
                    0.35 + 0.35 * supp_frac + 0.35 * geo + 0.30 * wbf_s - dua_only_spike,
                    0.25, 1.35,
                ))
                kept.append([x1b, y1b, x2b, y2b, wbf_s, float(cl["cls"]), w_i])
                if s_keep < 0.25:
                    n_rescued += 1
            else:
                # Uncertain candidate region -> shield from false background negative supervision
                max_s = max(r_vec)
                if (supp == 1 and max_s >= 0.12) or (supp >= 2 and wbf_s >= 0.08):
                    unc.append([x1b, y1b, x2b, y2b])

        if kept:
            n_cons += len(kept)
            consensus_per_img.append(np.asarray(kept, dtype=np.float32))
        else:
            consensus_per_img.append(np.zeros((0, 7), dtype=np.float32))
        if unc:
            n_unc += len(unc)
            uncertain_per_img.append(np.asarray(unc, dtype=np.float32))
        else:
            uncertain_per_img.append(np.zeros((0, 4), dtype=np.float32))

    return {
        "consensus": consensus_per_img,
        "single_keep": single_keep_per_img,
        "uncertain": uncertain_per_img,
        "meta": {
            "n_calib_imgs": N,
            "n_consensus_boxes": n_cons,
            "n_single_keep_boxes": n_single,
            "n_uncertain_boxes": n_unc,
            "n_rescued_vs_keep": n_rescued,
            "a025_ret_025": round(a025_ret, 4),
            "a025_det_ratio_025": round(a025_ratio, 4),
            "a025_mean_score_delta": round(a025_mean_delta, 4),
            "consensus_wall_s": round(time.perf_counter() - t0, 2),
        },
    }


# =============================================================================
# 2. Spatially-Aligned Zero-Label Source Anchor Extractor (ALL 5 BN Families!)
# =============================================================================

def _extract_source_anchor_tensor(model: nn.Module, family: str, xb: torch.Tensor, nc: int) -> list[torch.Tensor]:
    """Differentiable spatially-aligned source-domain head/FPN outputs for zero-label source anchoring."""
    prev_train = model.training
    model.eval()
    try:
        if family in ("yolo11n", "yolov8n", "yolo11m"):
            out = model(xb)
            pred = out[0] if isinstance(out, (list, tuple)) else out
            return [pred]  # (B, 4+nc, A)
        if family == "rtdetr_l":
            out = model(xb)
            # out[1][0][-1]: (B, 300, 4) norm cxcywh; out[1][1][-1]: (B, 300, nc) logits
            return [out[1][0][-1], torch.sigmoid(out[1][1][-1])]
        if family == "fasterrcnn_r50_v2":
            # Spatially 1-to-1 aligned multi-scale FPN features (immune to dynamic RPN proposal index shifts)
            imgs, _ = model.transform([xb[i] for i in range(xb.shape[0])], None)
            feats = model.backbone(imgs.tensors)
            return [feats[k] for k in sorted(feats.keys())]
        if family in ("retinanet_r50_v2", "fcos_r50"):
            imgs, _ = model.transform([xb[i] for i in range(xb.shape[0])], None)
            feats = model.backbone(imgs.tensors)
            feat_list = list(feats.values())
            head_out = model.head(feat_list)
            return [torch.sigmoid(head_out["cls_logits"]), head_out["bbox_regression"]]
        raise ValueError(family)
    finally:
        if prev_train:
            model.train()


def _source_anchor_loss(
    cur_list: list[torch.Tensor],
    ref_list: list[torch.Tensor],
    family: str,
    nc: int,
    R: int,
) -> torch.Tensor:
    if family in ("yolo11n", "yolov8n", "yolo11m"):
        Rf = float(R)
        cur_s, ref_s = cur_list[0], ref_list[0]
        ref_cls, cur_cls = ref_s[:, 4:4 + nc, :], cur_s[:, 4:4 + nc, :]
        fg_mask = (ref_cls.max(dim=1, keepdim=True).values >= 0.10).float()
        n_fg = fg_mask.sum().clamp(min=1.0)
        l_bg = (cur_cls - ref_cls).pow(2).mean() * 200.0
        l_fg_cls = ((cur_cls - ref_cls).pow(2) * fg_mask).sum() / (n_fg * float(nc)) * 50.0
        l_fg_box = (((cur_s[:, :4, :] - ref_s[:, :4, :]) / Rf).pow(2) * fg_mask).sum() / (n_fg * 4.0) * 500.0
        return l_bg + l_fg_cls + l_fg_box
    if family == "rtdetr_l":
        cur_b, cur_p = cur_list[0], cur_list[1]
        ref_b, ref_p = ref_list[0], ref_list[1]
        fg = (ref_p.max(dim=-1, keepdim=True).values >= 0.10).float()
        n_fg = fg.sum().clamp(min=1.0)
        l_bg = (cur_p - ref_p).pow(2).mean() * 200.0
        l_fg_p = ((cur_p - ref_p).pow(2) * fg).sum() / (n_fg * float(nc)) * 50.0
        l_fg_b = ((cur_b - ref_b).pow(2) * fg).sum() / (n_fg * 4.0) * 100.0
        return l_bg + l_fg_p + l_fg_b
    if family == "fasterrcnn_r50_v2":
        # Normalized multi-scale FPN feature MSE (scale-invariant across pyramid levels)
        losses = []
        for c, r in zip(cur_list, ref_list):
            denom = r.pow(2).mean().clamp(min=1e-4)
            losses.append((c - r).pow(2).mean() / denom)
        return sum(losses) / max(len(losses), 1) * 5.0
    if family in ("retinanet_r50_v2", "fcos_r50"):
        cur_p, cur_b = cur_list[0], cur_list[1]
        ref_p, ref_b = ref_list[0], ref_list[1]
        fg = (ref_p[..., 1:].max(dim=-1, keepdim=True).values >= 0.10).float() if ref_p.shape[-1] == nc + 1 else (ref_p.max(dim=-1, keepdim=True).values >= 0.10).float()
        n_fg = fg.sum().clamp(min=1.0)
        l_bg = (cur_p - ref_p).pow(2).mean() * 200.0
        l_fg_p = ((cur_p - ref_p).pow(2) * fg).sum() / (n_fg * float(ref_p.shape[-1])) * 50.0
        l_fg_b = ((cur_b - ref_b).pow(2) * fg).sum() / (n_fg * 4.0) * 10.0
        return l_bg + l_fg_p + l_fg_b
    raise ValueError(family)


# =============================================================================
# 3. Trajectory-Weighted + Uncertain-Masked YOLO Detection Loss
# =============================================================================

def _yolo_weighted_masked_loss(
    model: nn.Module,
    xb: torch.Tensor,
    b_in: dict[str, torch.Tensor],
    box_weights: list[np.ndarray],
    uncertain_list: list[np.ndarray] | None,
    use_traj_weights: bool,
    use_uncertain_mask: bool,
) -> torch.Tensor:
    """Exact v8DetectionLoss extended with per-box trajectory weights w_i & uncertain-region bg masking."""
    import inspect
    from ultralytics.utils.tal import make_anchors

    if not use_traj_weights and not use_uncertain_mask:
        loss_vec, _ = model(b_in)
        return loss_vec.sum() / max(xb.shape[0], 1)

    if getattr(model, "criterion", None) is None:
        model.criterion = model.init_criterion()
    crit = model.criterion

    raw_preds = model.forward(xb)
    preds = crit.parse_output(raw_preds)
    pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
    pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
    anchor_points, stride_tensor = make_anchors(preds["feats"], crit.stride, 0.5)

    dtype = pred_scores.dtype
    B = pred_scores.shape[0]
    imgsz = torch.tensor(preds["feats"][0].shape[2:], device=xb.device, dtype=dtype) * crit.stride[0]

    targets = torch.cat((b_in["batch_idx"].view(-1, 1), b_in["cls"].view(-1, 1), b_in["bboxes"]), 1)
    targets = crit.preprocess(targets.to(xb.device), B, scale_tensor=imgsz[[1, 0, 1, 0]])
    gt_labels, gt_bboxes = targets.split((1, 4), 2)
    mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
    max_n = gt_bboxes.shape[1]

    pred_bboxes = crit.bbox_decode(anchor_points, pred_distri)
    assign_args = [
        pred_scores.detach().sigmoid(),
        (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
        anchor_points * stride_tensor,
        gt_labels,
        gt_bboxes,
        mask_gt,
    ]
    if "anc_strides" in inspect.signature(crit.assigner.forward).parameters:
        assign_args.append(stride_tensor.view(-1))
    _, target_bboxes, target_scores, fg_mask, target_gt_idx = crit.assigner(*assign_args)

    # Build per-anchor trajectory weights (B, A)
    w_anchor = torch.ones((B, pred_scores.shape[1]), device=xb.device, dtype=dtype)
    if use_traj_weights and max_n > 0:
        w_gt = torch.ones((B, max_n), device=xb.device, dtype=dtype)
        for bi, w_arr in enumerate(box_weights):
            k = min(len(w_arr), max_n)
            if k > 0:
                w_gt[bi, :k] = torch.from_numpy(w_arr[:k]).to(xb.device, dtype=dtype)
        gathered = torch.gather(w_gt, 1, target_gt_idx.clamp(min=0, max=max(max_n - 1, 0)))
        w_anchor = torch.where(fg_mask, gathered, w_anchor)

    # Build uncertain-region background ignore mask (B, A): 0 on bg anchors inside uncertain boxes
    bg_keep = torch.ones((B, pred_scores.shape[1]), device=xb.device, dtype=dtype)
    if use_uncertain_mask and uncertain_list is not None:
        anc_xy = (anchor_points * stride_tensor).detach()  # (A, 2) in pixels [0, R]
        ax, ay = anc_xy[:, 0], anc_xy[:, 1]
        for bi, uboxes in enumerate(uncertain_list):
            if uboxes.shape[0] == 0:
                continue
            ub = torch.from_numpy(uboxes).to(xb.device, dtype=anc_xy.dtype)  # (M, 4)
            inside = (
                (ax[:, None] >= ub[None, :, 0]) & (ax[:, None] <= ub[None, :, 2])
                & (ay[:, None] >= ub[None, :, 1]) & (ay[:, None] <= ub[None, :, 3])
            ).any(dim=1)
            bg_ign = inside & (~fg_mask[bi])
            bg_keep[bi] = torch.where(bg_ign, torch.zeros_like(bg_keep[bi]), bg_keep[bi])

    eff_target_scores = target_scores.to(dtype) * w_anchor.unsqueeze(-1)
    target_scores_sum = eff_target_scores.sum().clamp_(min=1.0)

    bce_loss = crit.bce(pred_scores, target_scores.to(dtype))  # (B, A, nc)
    bce_loss = bce_loss * (w_anchor * bg_keep).unsqueeze(-1)
    l_cls = (bce_loss.sum() / target_scores_sum) * crit.hyp.cls

    l_box, l_dfl = crit.bbox_loss(
        pred_distri, pred_bboxes, anchor_points,
        target_bboxes / stride_tensor, eff_target_scores, target_scores_sum,
        fg_mask, imgsz, stride_tensor,
    )
    l_box = l_box * crit.hyp.box
    l_dfl = l_dfl * crit.hyp.dfl
    return (l_box + l_cls + l_dfl)


# =============================================================================
# 4. Unified Cross-Family C-TTA v1 / v2 Adapter
# =============================================================================

def adapt_ctta_unified(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    x_tcal_64: torch.Tensor,
    pseudo_per_img: list[np.ndarray],      # (K, 7): [x1,y1,x2,y2,score,cls0,weight]
    uncertain_per_img: list[np.ndarray] | None,
    x_src_anchor_64: torch.Tensor,
    device: torch.device,
    lr: float = 1e-3,
    epochs: int = 2,
    batch_size: int = 4,
    lambda_anchor: float = 2.0,
    init_early_bn_delta: dict[str, np.ndarray] | None = None,
    ckpt_bn: dict | None = None,
    use_traj_weights: bool = False,
    use_uncertain_mask: bool = False,
    consensus_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified C-TTA adapter across ALL 5 BN detector families with full compute/VRAM logging."""
    n_boxes = sum(int(a.shape[0]) for a in pseudo_per_img)
    if n_boxes < 4:
        return {
            "adapted": False, "reason": f"too_few_boxes({n_boxes})",
            "n_steps": 0, "adapt_wall_s": 0.0, "peak_vram_mb": 0.0,
            "n_tgt_imgs": int(x_tcal_64.shape[0]),
            "n_src_unlabeled_imgs": int(x_src_anchor_64.shape[0]) if lambda_anchor > 0 else 0,
            "deploy_passes": 1.0,
        }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
    is_tv = family in ("fasterrcnn_r50_v2", "retinanet_r50_v2", "fcos_r50")
    if is_yolo:
        SC._ensure_yolo_loss_args(model)

    # Adjust lr for heavier ResNet/DETR models so BN affine updates stay well-conditioned
    eff_lr = lr if is_yolo else min(lr, 5e-4)

    # 1. Precompute frozen keep's unlabeled source anchor targets on CPU
    src_ref_batches: list[list[torch.Tensor]] = []
    n_src_fwds = 0
    if lambda_anchor > 0.0:
        model.eval()
        with torch.no_grad():
            for i in range(0, x_src_anchor_64.shape[0], batch_size):
                xb_s = x_src_anchor_64[i:i + batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(not is_yolo and device.type == "cuda")):
                    refs = _extract_source_anchor_tensor(model, family, xb_s, nc)
                src_ref_batches.append([t.detach().float().cpu() for t in refs])
                n_src_fwds += int(xb_s.shape[0])

    # Optional early-BN warm start BEFORE BN affine optimization
    if init_early_bn_delta is not None and ckpt_bn is not None:
        P._apply_state_delta(model, ckpt_bn, init_early_bn_delta)

    # 2. Freeze ALL parameters except BN affine (gamma, beta); keep BN running stats FROZEN (.eval())!
    orig_req = {n: p.requires_grad for n, p in model.named_parameters()}
    bn_params: list[torch.nn.Parameter] = []
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if m.weight is not None:
                m.weight.requires_grad_(True)
                bn_params.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad_(True)
                bn_params.append(m.bias)

    opt = torch.optim.AdamW(bn_params, lr=eff_lr, weight_decay=1e-4)
    active_imgs = [i for i, arr in enumerate(pseudo_per_img) if arr.shape[0] > 0]
    Rf = float(R)
    rng = np.random.default_rng(20261227)
    n_steps = 0
    n_train_fwds = 0
    loss_det_sum = 0.0
    loss_anc_sum = 0.0
    use_bf16 = (not is_yolo) and (device.type == "cuda")

    try:
        for _ep in range(epochs):
            perm = rng.permutation(active_imgs)
            for s in range(0, len(perm), batch_size):
                b_ids = perm[s:s + batch_size]
                if len(b_ids) == 0:
                    continue
                xb = x_tcal_64[b_ids].to(device, non_blocking=True)
                b_idx_l, cls_l, box_l, w_list, u_list = [], [], [], [], []
                for bi, idx in enumerate(b_ids):
                    arr = pseudo_per_img[int(idx)]
                    w_list.append(arr[:, 6].astype(np.float32) if arr.shape[0] else np.zeros((0,), dtype=np.float32))
                    if uncertain_per_img is not None:
                        u_list.append(uncertain_per_img[int(idx)])
                    else:
                        u_list.append(np.zeros((0, 4), dtype=np.float32))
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

                if is_yolo:
                    l_det = _yolo_weighted_masked_loss(
                        model, xb, b_in, w_list, u_list,
                        use_traj_weights=use_traj_weights,
                        use_uncertain_mask=use_uncertain_mask,
                    )
                elif family == "rtdetr_l":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        loss_vec, _ = model(b_in)
                        l_det = loss_vec.sum() / max(xb.shape[0], 1)
                    if use_traj_weights:
                        mean_w = float(np.mean([w.mean() for w in w_list if w.size > 0]))
                        l_det = l_det * mean_w
                elif is_tv:
                    images, targets = batch_to_frcnn_inputs(
                        {"img": xb.cpu(), "batch_idx": b_in["batch_idx"].cpu(), "cls": b_in["cls"].cpu(), "bboxes": b_in["bboxes"].cpu()},
                        R, device,
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        loss_dict = model(images, targets)
                        l_det = sum(loss_dict.values())
                    if use_traj_weights:
                        mean_w = float(np.mean([w.mean() for w in w_list if w.size > 0]))
                        l_det = l_det * mean_w
                else:
                    raise ValueError(family)
                n_train_fwds += int(xb.shape[0])

                if lambda_anchor > 0.0 and src_ref_batches:
                    bi_src = int(rng.integers(0, len(src_ref_batches)))
                    s_lo = bi_src * batch_size
                    xb_s = x_src_anchor_64[s_lo:s_lo + batch_size].to(device, non_blocking=True)
                    refs = [t.to(device, non_blocking=True) for t in src_ref_batches[bi_src]]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        curs = _extract_source_anchor_tensor(model, family, xb_s, nc)
                        l_anc = _source_anchor_loss([c.float() for c in curs], refs, family, nc, R)
                    n_train_fwds += int(xb_s.shape[0])
                else:
                    l_anc = torch.zeros((), device=device)

                loss = l_det + lambda_anchor * l_anc
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bn_params, 5.0)
                opt.step()
                loss_det_sum += float(l_det.item())
                loss_anc_sum += float(l_anc.item())
                n_steps += 1
    finally:
        model.eval()
        for n, p in model.named_parameters():
            p.requires_grad_(orig_req[n])
        del src_ref_batches

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        peak_mb = 0.0

    # Total image-forwards across adaptation (4 consensus states x 64 + anchor + train steps)
    cons_fwds = 4 * int(x_tcal_64.shape[0]) if consensus_meta is not None else int(x_tcal_64.shape[0])
    return {
        "adapted": True,
        "n_steps": n_steps,
        "mean_det_loss": round(loss_det_sum / max(n_steps, 1), 4),
        "mean_anchor_loss": round(loss_anc_sum / max(n_steps, 1), 4),
        "adapt_wall_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": peak_mb,
        "n_tgt_imgs": int(x_tcal_64.shape[0]),
        "n_src_unlabeled_imgs": int(x_src_anchor_64.shape[0]) if lambda_anchor > 0 else 0,
        "n_adapt_img_forwards": int(cons_fwds + n_src_fwds + n_train_fwds),
        "deploy_passes": 1.0,
    }


# =============================================================================
# 5. End-to-End P0/P1 Benchmark Driver
# =============================================================================

def run_ctta_v2_ablation(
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
    spec = meta["spec"]
    obs_layers = list(spec["obs_layers"])
    act_layers = list(spec["act_layers"])
    m1, m2 = act_layers[0], act_layers[1]
    R = int(meta["imgsz"])
    condition = meta["args"].get("condition", "rgb_full")
    suite = ECF.DATASET_SUITES[dataset_name]

    print(f"\n================ C-TTA v2 P0/P1 ABLATION: {family} on {dataset_name} (R={R}) ================", flush=True)
    ckpt_bn = P._ckpt_bn_state(model, obs_layers)
    full_bn_snap = ES._snapshot_bn_full(model)

    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_ref_split"]),
        key=lambda r: r["image_id"],
    )
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(192, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])

    W0, H0 = int(float(src_ref_rows[0]["width"])), int(float(src_ref_rows[0]["height"]))
    g0 = S.letterbox_geometry(W0, H0, R)
    cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(src_ref_rows, R)
    x_src_anchor_64 = x_ref[:64].clone()

    # Offline unlabeled geometry (B_unlab + A3) for physical inverse + Stage-1 check
    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    src_state = P._stats_to_state(src_stats, obs_layers)
    W_fisher = P._fisher_weights(src_stats, obs_layers, "fisher")
    W_joint = P._stack_layers(W_fisher, obs_layers)
    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    A3_phys = {ln: A_phys[ln][:, AX3] for ln in obs_layers}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, obs_layers)
    B_unlab, _, _ = ES.compute_unlabeled_nuisance_raw(model, x_ref, m_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    QB_joint, _ = P._orthonormal_basis(W_joint[:, None] * P._stack_layers(B_unlab, obs_layers), energy=0.90, max_rank=8)
    del ds_ref, x_ref, m_ref
    gc.collect()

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

    targets_out: dict[str, Any] = {}
    C_m1 = ckpt_bn[m1][0].shape[0]
    cfg = ECF.POFA_V1_CFG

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

            # Measure target early-BN stats & physical inverse gains + unlabeled Stage-1 check
            t_stats = exact_stats_multi_layer_single_pass(model, x_tcal_64, device, obs_layers, batch_size=min(eval_batch_size, 32))
            t_state = P._stats_to_state(t_stats, obs_layers)
            d_pool = {ln: t_state[ln] - src_state[ln] for ln in obs_layers}
            d_ckpt = {ln: t_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
            d_jw = W_joint * P._stack_layers(d_pool, obs_layers)
            u3 = P._solve_inversion(A3_joint_w, QB_joint, d_jw, use_oblique=True, lam_rel=0.05)
            inv_gains = IR._u3_to_inv_rgb_gains(u3)

            lolo_vals = []
            for hold_ln in obs_layers:
                obs_other = [ln for ln in obs_layers if ln != hold_ln]
                Wo = P._stack_layers(W_fisher, obs_other)
                Ao = Wo[:, None] * P._stack_layers(A_phys, obs_other)
                Bo = Wo[:, None] * P._stack_layers(B_unlab, obs_other)
                QBo, _ = P._orthonormal_basis(Bo, energy=0.90, max_rank=6)
                do = Wo * P._stack_layers(d_pool, obs_other)
                uo = P._solve_inversion(Ao, QBo, do, use_oblique=True, lam_rel=0.05)
                pw = W_fisher[hold_ln] * (A_phys[hold_ln] @ uo)
                ow = W_fisher[hold_ln] * d_pool[hold_ln]
                lolo_vals.append(float(np.dot(pw, ow) / (np.linalg.norm(pw) * np.linalg.norm(ow) + 1e-12)))
            min_lolo = float(min(lolo_vals))
            lvr = float(d_ckpt[m1][C_m1:].mean())
            u_exp_abs = float(abs(u3[0]))
            s1_pass = not (min_lolo < cfg["lolo_thr"] or lvr > cfg["lvr_max"] or u_exp_abs < cfg["u_exp_min"])

            # Build 4-state trajectory consensus + single-state keep + uncertain regions
            pl_pack = build_trajectory_pseudo_targets(
                model, family, nc, R, cbox, full_bn_snap, ckpt_bn, act_layers, d_ckpt, inv_gains,
                x_tcal_64, device, eval_bs=min(eval_batch_size, 32),
            )
            cons_boxes = pl_pack["consensus"]
            single_boxes = pl_pack["single_keep"]
            unc_boxes = pl_pack["uncertain"]
            pl_meta = pl_pack["meta"]

            # P1-1 Automatic keep vs a025 warm-start rule (strictly unlabeled output-consistency guard!)
            use_a025_auto = (
                pl_meta["a025_ret_025"] >= 0.88
                and 0.90 <= pl_meta["a025_det_ratio_025"] <= 2.50
                and pl_meta["a025_mean_score_delta"] >= -0.02
            )
            a025_delta = {m1: 0.25 * d_ckpt[m1], m2: 0.25 * d_ckpt[m2]}

            # Submit all method evaluations asynchronously into coco_pool
            futs: dict[str, tuple[dict[str, Any], Any, Any]] = {}

            def _submit(mname: str, m_meta: dict[str, Any]):
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                ES._restore_bn_full(model, full_bn_snap)
                futs[mname] = (
                    m_meta,
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_s", "src", dt_s)),
                )

            # Baselines: bn_a025 & tent_n64
            ES._restore_bn_full(model, full_bn_snap)
            P._apply_state_delta(model, ckpt_bn, a025_delta)
            _submit("bn_a025", {"deploy_passes": 1.0, "n_tgt_imgs": 64, "n_src_unlabeled_imgs": 0})

            ES._restore_bn_full(model, full_bn_snap)
            t_meta = ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal_64, device, method="tent", batch_size=4)
            t_meta.update({"n_src_unlabeled_imgs": 0, "deploy_passes": 1.0})
            _submit("tent_n64", t_meta)

            # C-TTA P0/P1 ablation matrix
            ctta_configs = [
                # (name, pseudo_boxes, lambda_anchor, init_delta, traj_w, unc_mask, cmeta)
                ("ctta_no_anchor",       cons_boxes,   0.0, a025_delta, False, False, pl_meta),   # P0-1
                ("ctta_single_state_pl", single_boxes, 2.0, a025_delta, False, False, None),      # P0-2
                ("ctta_v1_keep",         cons_boxes,   2.0, None,       False, False, pl_meta),   # Baseline v1 Keep
                ("ctta_v1_a025",         cons_boxes,   2.0, a025_delta, False, False, pl_meta),   # Baseline v1 a025
                ("ctta_v2_traj_w",       cons_boxes,   2.0, a025_delta, True,  False, pl_meta),   # P0-3
                ("ctta_v2_traj_ign",     cons_boxes,   2.0, a025_delta, True,  True,  pl_meta),   # P0-4
                ("ctta_v2_auto_init",    cons_boxes,   2.0, (a025_delta if use_a025_auto else None), True, True, pl_meta),  # P1-1
            ]
            for cname, pboxes, lam_a, idelta, tw, um, cmeta in ctta_configs:
                ES._restore_bn_full(model, full_bn_snap)
                ameta = adapt_ctta_unified(
                    model, family, nc, R, x_tcal_64, pboxes, (unc_boxes if um else None),
                    x_src_anchor_64, device,
                    lr=1e-3, epochs=2, batch_size=4, lambda_anchor=lam_a,
                    init_early_bn_delta=idelta, ckpt_bn=ckpt_bn,
                    use_traj_weights=tw, use_uncertain_mask=um, consensus_meta=cmeta,
                )
                if cname == "ctta_v2_auto_init":
                    ameta["auto_init_chosen"] = "a025" if use_a025_auto else "keep"
                _submit(cname, ameta)

            methods_res = {}
            summary_parts = []
            for mname, (m_meta, ft, fs) in futs.items():
                _, mt = ft.result()
                _, ms = fs.result()
                dt_pp = round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4)
                ds_pp = round(ms["primary_ap"] - src_base_ap["primary_ap"], 4)
                wc_pp = E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name)
                methods_res[mname] = {
                    **m_meta,
                    "d_tgt_pp": dt_pp, "d_src_pp": ds_pp, "worst_cls_delta_pp": wc_pp,
                    "target": mt, "source": ms,
                }
                if mname in ("tent_n64", "ctta_no_anchor", "ctta_single_state_pl", "ctta_v1_a025", "ctta_v2_traj_w", "ctta_v2_traj_ign", "ctta_v2_auto_init"):
                    summary_parts.append(f"{mname.replace('ctta_','')}={dt_pp:+5.2f}/{ds_pp:+5.2f}")

            targets_out[tname] = {
                "target_base": tgt_base_ap,
                "source_base": src_base_ap,
                "stage1_unlab": {"min_lolo": round(min_lolo, 4), "lvr": round(lvr, 4), "u_exp_abs": round(u_exp_abs, 4), "pass": s1_pass},
                "consensus_meta": pl_meta,
                "auto_init_chosen": "a025" if use_a025_auto else "keep",
                "methods": methods_res,
            }
            print(f"  [{tname:22s}] base={tgt_base_ap['primary_ap']:5.2f}% init={'a25' if use_a025_auto else 'kp ':3s} | " + " | ".join(summary_parts), flush=True)
            del tgt_pack, tgt_ds
            gc.collect()

    return {
        "protocol_version": "ctta_v2_p0p1_ablation_v1",
        "family": family,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "elapsed_sec": round(time.time() - t0, 1),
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
    res = run_ctta_v2_ablation(args.ckpt, args.dataset, eval_batch_size=args.eval_batch_size, coco_workers=args.coco_workers)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[SAVED C-TTA v2] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
