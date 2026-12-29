#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""VISAGE v2.5 Flagship Pipeline: Decorrelated Multi-Scale IROR + Decoupled Cls/Loc + Budgeted Mergeable LoRA.

Directly implements Innovations A, B, C, D and Controlled Ablations from the 2026-12-29 audit:
  - Strict Separation of Teacher Intervention Space vs. Student Optimization Space:
      Student ALWAYS initializes from frozen `keep` (theta_0), never from risky fixed BN warm-start.
  - Innovation A + C (Decorrelated Multi-Family + Multi-Scale Source-Free Teacher Bank `sf_dec`):
      8 orthogonal, 100% source-free interventions grouped into 6 families:
        orig  : keep (1.0x)
        stat  : seq_a050 (fair sequential/online MixNorm — zero layer-mismatch collapse)
        phys  : phys_sharp (unsharp contrast), phys_gamma (dark-lift x^0.65)
        geom  : geom_hflip (horizontal flip)
        scale : scale_125 (1.25x zoom), scale_150 (1.50x zoom) — captures small night/rain objects!
        grad  : grad_tent (1-epoch Tent)
      Family weights sum to <= 1.0 per intervention family so correlated BN/photometric states
      cannot outvote orthogonal geometric/scale evidence.
  - Innovation B (Intervention-Revealed Decoupled Classification & Localization Distillation):
      Computes separate reliability weights per consensus box:
        r_cls = cross-family class-agreement fraction * calibrated family confidence
        r_loc = pairwise cross-intervention geometric IoU stability
      Supervises student via: L_target = r_cls * L_cls + r_loc * L_box_dfl.
  - Innovation D (Controlled Mergeable Conv2d-LoRA + Source-Function-Budgeted Step Control):
      1) Clean single-factor rank sweep `bn_only` vs `lora_r2` vs `lora_r4` vs `lora_r8` under
         IDENTICAL teacher, epochs, LR, and anchor (zero confounding).
      2) Source-function-budgeted adaptation monitors functional drift D_src(theta+dtheta, theta_0)
         on an independent held-out unlabeled source subset (disjoint from both anchor & ID test set)
         and backtracks / shrinks step size whenever D_src exceeds budget eps.
      3) LoRA factors W' = W + (alpha/r)*(B@A) are algebraically merged back into Conv2d.weight ->
         STRICT 1.0x single-scale, single-pass deployment with ZERO extra FLOPs/params.
  - Full Audit Transparency: 4-stage timing breakdown, worst_cls_delta_pp, explicit source access flags.
"""
from __future__ import annotations

import argparse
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
import eval_ctta_v2_ablation as C2
import eval_visage_v2_breakthrough as V2
import diag_teacher_pool_oracle as DIAG


SF_TEACHER_FAMILIES = {
    "keep": "orig",
    "seq_a050": "stat",
    "phys_sharp": "phys",
    "phys_gamma": "phys",
    "geom_hflip": "geom",
    "scale_125": "scale",
    "scale_150": "scale",
    "grad_tent": "grad",
    "r1_student": "prog",
    "r1_hflip": "prog_geom",
}


# =============================================================================
# 1. Source-Free Decorrelated Multi-Scale Consensus with Decoupled (r_cls, r_loc)
# =============================================================================

def build_sf_decorrelated_consensus(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    cbox: tuple[int, int, int, int],
    full_w_snap: dict[str, torch.Tensor],
    x_tcal: torch.Tensor,
    device: torch.device,
    eval_bs: int = 32,
    extra_states: dict[str, dict[int, np.ndarray]] | None = None,
    cached_base_dts: dict[str, dict[int, np.ndarray]] | None = None,
    precomputed_keep_dts: dict[int, np.ndarray] | None = None,
    precomputed_tent_dts: dict[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run 8 strictly source-free orthogonal interventions (incl. 1.25x/1.50x multi-scale)
    and return consensus boxes (K, 8): [x1, y1, x2, y2, dec_score, cls0, r_cls, r_loc].
    """
    t0 = time.perf_counter()
    N = int(x_tcal.shape[0])
    iids = list(range(1, N + 1))
    is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
    bs_i = min(eval_bs, 32 if is_yolo else 16)
    ms_bs = 8 if is_yolo else 4  # Caps 960x960 multiscale VRAM <= 4.5 GiB on non-YOLO

    if cached_base_dts is not None:
        s_dts = {k: v for k, v in cached_base_dts.items()}
    else:
        s_dts = {}
        V2._restore_full_weights(model, full_w_snap)
        s_dts["keep"] = precomputed_keep_dts if precomputed_keep_dts is not None else V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)
        s_dts["geom_hflip"] = V2._unflip_dets_dict(
            V2._infer_all(model, family, nc, R, V2._hflip_content_tensor(x_tcal, cbox), device, bs_i), cbox
        )
        s_dts["scale_125"] = DIAG._infer_multiscale_zoom(model, family, nc, R, cbox, x_tcal, device, scale=1.25, eval_bs=ms_bs)
        if R >= 480:
            s_dts["scale_150"] = DIAG._infer_multiscale_zoom(model, family, nc, R, cbox, x_tcal, device, scale=1.50, eval_bs=ms_bs)
        s_dts["phys_sharp"] = V2._infer_all(model, family, nc, R, V2._apply_unsharp_contrast(x_tcal, cbox, amount=0.65), device, bs_i)
        s_dts["phys_gamma"] = V2._infer_all(model, family, nc, R, DIAG._apply_dark_lift_gamma(x_tcal, cbox, gamma=0.65), device, bs_i)

        full_bn_snap = ES._snapshot_bn_full(model)
        ES.adapt_bn_sequential_online(model, full_bn_snap, x_tcal, alpha=0.50, device=device, batch_size=min(eval_bs, 32))
        s_dts["seq_a050"] = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)

        if precomputed_tent_dts is not None:
            s_dts["grad_tent"] = precomputed_tent_dts
        else:
            V2._restore_full_weights(model, full_w_snap)
            ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal, device, method="tent", batch_size=4)
            s_dts["grad_tent"] = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)
        V2._restore_full_weights(model, full_w_snap)

    if extra_states:
        s_dts.update(extra_states)

    states = list(s_dts.keys())
    fam_counts: dict[str, int] = {}
    for st in states:
        f = SF_TEACHER_FAMILIES.get(st, "other")
        fam_counts[f] = fam_counts.get(f, 0) + 1
    st_w = [1.0 / fam_counts[SF_TEACHER_FAMILIES.get(st, "other")] for st in states]
    n_tot_fams = len(fam_counts)

    # Same-class clustering for consensus, plus class-agnostic spatial overlap for cross-class conflict detection!
    cl_by_img = IR.cluster_multistate_detections(states, s_dts, iids, iou_thr=0.55, min_conf=0.05)

    # Calibrate score floor across detector families (TorchVision RCNN/FCOS/RetinaNet have higher low-score FP density)
    is_tv_fam = family in ("fasterrcnn_r50_v2", "retinanet_r50_v2", "fcos_r50")
    min_dec_sc = 0.28 if is_tv_fam else 0.20
    min_mean_fam_sc = 0.30 if is_tv_fam else 0.22

    consensus_per_img: list[np.ndarray] = []
    n_cons = n_rescued = 0
    r_cls_vals: list[float] = []
    r_loc_vals: list[float] = []

    for iid in iids:
        clusters = cl_by_img.get(iid, [])
        keep_arr = s_dts["keep"][iid]
        n_keep_25 = int((keep_arr[:, 4] >= 0.25).sum()) if keep_arr.shape[0] else 0
        max_boxes_img = max(12, int(2.5 * n_keep_25) + 4)
        # Precompute cluster boxes for class-conflict checking (same location, different class!)
        cl_boxes = np.asarray([c["wbf_box"] for c in clusters], dtype=np.float64) if clusters else np.zeros((0, 4))
        cl_iou_mat = IR._box_iou_matrix(cl_boxes, cl_boxes) if len(clusters) > 1 else np.zeros((len(clusters), len(clusters)))

        kept = []
        for ci, cl in enumerate(clusters):
            mem = cl["members"]
            supp = len(mem)
            fams_present: dict[str, list[float]] = {}
            for si, (_, sc) in mem.items():
                f = SF_TEACHER_FAMILIES.get(states[si], "other")
                fams_present.setdefault(f, []).append(float(sc))
            n_fams = len(fams_present)
            if n_fams < 2:
                continue

            # Family-decorrelated weighted box & confidence
            w_sum = 0.0
            box_acc = np.zeros(4, dtype=np.float64)
            for si, (bx, sc) in mem.items():
                wi = st_w[si] * float(sc)
                box_acc += wi * bx
                w_sum += wi
            bf = box_acc / max(w_sum, 1e-8)
            if (bf[2] - bf[0]) <= 2.0 or (bf[3] - bf[1]) <= 2.0:
                continue

            fam_scores = [float(np.mean(vs)) for vs in fams_present.values()]
            mean_fam_sc = float(np.mean(fam_scores))
            dec_sc = min(0.99, float(sum(fam_scores) / max(n_tot_fams, 1)) * math.sqrt(n_fams / 2.0))
            max_fam_sc = max(fam_scores)

            # Geometric localization stability across agreeing interventions (pairwise IoU)
            boxes_m = np.asarray([b for b, _ in mem.values()], dtype=np.float64)
            iou_m = IR._box_iou_matrix(boxes_m, boxes_m)
            geo_iou = float(np.mean(iou_m[np.triu_indices(boxes_m.shape[0], k=1)])) if supp >= 2 else 0.0

            # Check if another class cluster overlaps this exact box (Loc-OK / Cls-Conflict!)
            cls_conflict_mass = 0.0
            if len(clusters) > 1:
                for cj, other in enumerate(clusters):
                    if cj != ci and int(other["cls"]) != int(cl["cls"]) and cl_iou_mat[ci, cj] >= 0.55:
                        cls_conflict_mass += float(other["wbf_score"]) * len(other["members"])
            own_mass = float(cl["wbf_score"]) * supp
            cls_purity = float(own_mass / max(own_mass + cls_conflict_mass, 1e-6))

            accept = (
                mean_fam_sc >= min_mean_fam_sc
                and (
                    (n_fams >= 2 and dec_sc >= min_dec_sc and geo_iou >= 0.55)
                    or (n_fams >= 3 and dec_sc >= min_dec_sc * 0.80 and geo_iou >= 0.55)
                    or (n_fams >= 2 and max_fam_sc >= 0.50 and geo_iou >= 0.60)
                )
            )
            if not accept:
                continue

            # Innovation B: Decoupled Classification Reliability r_cls vs Localization Reliability r_loc
            fam_frac = min((n_fams - 1.0) / max(n_tot_fams - 1.0, 1.0), 1.0)
            r_cls = float(np.clip((0.35 + 0.45 * fam_frac + 0.45 * dec_sc) * cls_purity, 0.15, 1.40))
            r_loc = float(np.clip(0.25 + 0.95 * max(0.0, (geo_iou - 0.40) / 0.55) + 0.20 * fam_frac, 0.20, 1.40))

            s_keep = float(mem[0][1]) if 0 in mem else 0.0
            if s_keep < 0.25:
                n_rescued += 1
            r_cls_vals.append(r_cls)
            r_loc_vals.append(r_loc)
            kept.append([bf[0], bf[1], bf[2], bf[3], dec_sc, float(cl["cls"]), r_cls, r_loc])

        if len(kept) > max_boxes_img:
            kept.sort(key=lambda r: -r[4])
            kept = kept[:max_boxes_img]
        consensus_per_img.append(np.asarray(kept, dtype=np.float32) if kept else np.zeros((0, 8), dtype=np.float32))
        n_cons += len(kept)

    return {
        "consensus": consensus_per_img,
        "state_dts": s_dts,
        "meta": {
            "n_calib_imgs": N,
            "n_states": len(states),
            "n_families": n_tot_fams,
            "states": states,
            "n_consensus_boxes": n_cons,
            "n_rescued_vs_keep": n_rescued,
            "mean_r_cls": round(float(np.mean(r_cls_vals)), 3) if r_cls_vals else 0.0,
            "mean_r_loc": round(float(np.mean(r_loc_vals)), 3) if r_loc_vals else 0.0,
            "teacher_consensus_s": round(time.perf_counter() - t0, 2),
        },
    }


# =============================================================================
# 2. Innovation B: Decoupled Cls/Loc YOLO Loss (r_cls * L_cls + r_loc * L_box_dfl)
# =============================================================================

def _yolo_decoupled_clsloc_loss(
    model: nn.Module,
    xb: torch.Tensor,
    b_in: dict[str, torch.Tensor],
    r_cls_list: list[np.ndarray],
    r_loc_list: list[np.ndarray],
    decoupled: bool = True,
) -> torch.Tensor:
    """Exact v8DetectionLoss with independent per-instance r_cls (BCE) and r_loc (Box+DFL) weights."""
    from ultralytics.utils.tal import make_anchors

    if not decoupled:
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

    # Independent per-anchor weights: w_cls for classification BCE, w_loc for box + DFL regression
    w_cls = torch.ones((B, pred_scores.shape[1]), device=xb.device, dtype=dtype)
    w_loc = torch.ones((B, pred_scores.shape[1]), device=xb.device, dtype=dtype)
    if max_n > 0:
        rc_gt = torch.ones((B, max_n), device=xb.device, dtype=dtype)
        rl_gt = torch.ones((B, max_n), device=xb.device, dtype=dtype)
        for bi in range(B):
            kc = min(len(r_cls_list[bi]), max_n)
            kl = min(len(r_loc_list[bi]), max_n)
            if kc > 0:
                rc_gt[bi, :kc] = torch.from_numpy(r_cls_list[bi][:kc]).to(xb.device, dtype=dtype)
            if kl > 0:
                rl_gt[bi, :kl] = torch.from_numpy(r_loc_list[bi][:kl]).to(xb.device, dtype=dtype)
        idx_clamped = target_gt_idx.clamp(min=0, max=max(max_n - 1, 0))
        w_cls = torch.where(fg_mask, torch.gather(rc_gt, 1, idx_clamped), w_cls)
        w_loc = torch.where(fg_mask, torch.gather(rl_gt, 1, idx_clamped), w_loc)

    # Classification branch weighted by r_cls
    cls_scores_sum = (target_scores.to(dtype) * w_cls.unsqueeze(-1)).sum().clamp_(min=1.0)
    bce_loss = crit.bce(pred_scores, target_scores.to(dtype)) * w_cls.unsqueeze(-1)
    l_cls = (bce_loss.sum() / cls_scores_sum) * crit.hyp.cls

    # Localization branch weighted by r_loc (decoupled from r_cls!)
    loc_target_scores = target_scores.to(dtype) * w_loc.unsqueeze(-1)
    loc_scores_sum = loc_target_scores.sum().clamp_(min=1.0)
    l_box, l_dfl = crit.bbox_loss(
        pred_distri, pred_bboxes, anchor_points,
        target_bboxes / stride_tensor, loc_target_scores, loc_scores_sum,
        fg_mask, imgsz, stride_tensor,
    )
    return l_box * crit.hyp.box + l_cls + l_dfl * crit.hyp.dfl


# =============================================================================
# 3. Innovation D: Controlled Mergeable LoRA + Source-Function-Budgeted Adapter
# =============================================================================

@torch.no_grad()
def _measure_source_func_drift(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    x_src_val: torch.Tensor,
    ref_val_batches: list[list[torch.Tensor]],
    device: torch.device,
    batch_size: int = 8,
) -> float:
    """Measure functional drift D_src(theta+dtheta, theta_0) on DISJOINT held-out unlabeled source val subset."""
    if not ref_val_batches:
        return 0.0
    is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
    use_bf16 = (not is_yolo) and (device.type == "cuda")
    model.eval()
    tot = 0.0
    for bi, ref_cpu in enumerate(ref_val_batches):
        xb = x_src_val[bi * batch_size:(bi + 1) * batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            cur = C2._extract_source_anchor_tensor(model, family, xb, nc)
            ref = [t.to(device, non_blocking=True) for t in ref_cpu]
            tot += float(C2._source_anchor_loss(cur, ref, family, nc, R).item())
    return tot / max(len(ref_val_batches), 1)


def adapt_visage_v25(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    x_tcal: torch.Tensor,
    pseudo_per_img: list[np.ndarray],      # (K, 8): [x1,y1,x2,y2,sc,cls0,r_cls,r_loc]
    x_src_anchor: torch.Tensor | None,
    x_src_val: torch.Tensor | None,        # Independent held-out unlabeled source subset for Innovation D
    device: torch.device,
    scope: str = "lora_merged",
    lora_rank: int = 4,
    lr_bn: float = 1e-3,
    lr_body: float = 2.5e-4,
    epochs: int = 4,
    batch_size: int = 4,
    lambda_anchor: float = 3.0,
    decoupled_clsloc: bool = False,
    budget_eps: float | None = None,       # Innovation D: explicit source functional drift budget
    cached_src_ref_batches: list[list[torch.Tensor]] | None = None,
    cached_src_val_refs: list[list[torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Always starts from clean frozen keep (theta_0), adapts under controlled scope, merges LoRA -> 1.0x deploy."""
    n_boxes = sum(int(a.shape[0]) for a in pseudo_per_img)
    if n_boxes < 4:
        return {
            "adapted": False, "reason": f"too_few_boxes({n_boxes})",
            "student_adapt_s": 0.0, "peak_vram_mb": 0.0, "deploy_passes": 1.0,
            "online_src_anchor_imgs": 0, "loss_granularity": "none",
        }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
    is_tv = family in ("fasterrcnn_r50_v2", "retinanet_r50_v2", "fcos_r50")
    if is_yolo:
        SC._ensure_yolo_loss_args(model)

    eff_lr_bn = lr_bn if is_yolo else min(lr_bn, 8e-4)
    eff_lr_body = lr_body if is_yolo else min(lr_body, 2.5e-4)
    # Normalize source-anchor scale across architectures (TorchVision FPN MSE is ~10x larger than YOLO logit MSE)
    eff_lam_anchor = (lambda_anchor * 0.12) if is_tv else lambda_anchor
    # Calibrate functional drift budget eps to architecture's anchor loss scale
    eff_budget_eps = None
    if budget_eps is not None:
        eff_budget_eps = float(budget_eps) * (1.0 if is_yolo else (3.0 if is_tv else 6.0))
    use_bf16 = (not is_yolo) and (device.type == "cuda")

    # Reuse checkpoint-level precomputed frozen source references (eliminates 7x-42x redundant forwards!)
    src_ref_batches: list[list[torch.Tensor]] = []
    if lambda_anchor > 0.0 and x_src_anchor is not None:
        if cached_src_ref_batches is not None:
            src_ref_batches = cached_src_ref_batches
        else:
            model.eval()
            with torch.no_grad():
                for i in range(0, x_src_anchor.shape[0], batch_size):
                    xb_s = x_src_anchor[i:i + batch_size].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        refs = C2._extract_source_anchor_tensor(model, family, xb_s, nc)
                    src_ref_batches.append([t.detach().float().cpu() for t in refs])

    src_val_refs: list[list[torch.Tensor]] = []
    if eff_budget_eps is not None and x_src_val is not None:
        if cached_src_val_refs is not None:
            src_val_refs = cached_src_val_refs
        else:
            model.eval()
            with torch.no_grad():
                for i in range(0, x_src_val.shape[0], 8):
                    xb_v = x_src_val[i:i + 8].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        refs = C2._extract_source_anchor_tensor(model, family, xb_v, nc)
                    src_val_refs.append([t.detach().float().cpu() for t in refs])

    param_groups, patched_lora = V2._select_param_groups(model, family, scope, eff_lr_bn, eff_lr_body, lora_rank=lora_rank)
    n_train_params = sum(p.numel() for g in param_groups for p in g["params"])
    opt = torch.optim.AdamW(param_groups)

    active_imgs = [i for i, arr in enumerate(pseudo_per_img) if arr.shape[0] > 0]
    total_steps = max(1, epochs * math.ceil(len(active_imgs) / max(batch_size, 1)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=eff_lr_body * 0.1)

    Rf = float(R)
    rng = np.random.default_rng(20261229)
    n_steps = 0
    n_backtracks = 0
    cur_lam = float(eff_lam_anchor)
    loss_det_sum = loss_anc_sum = 0.0
    final_src_drift = 0.0

    try:
        for _ep in range(epochs):
            # Snapshot trainable params before epoch for Innovation D constrained backtracking
            ep_snap = None
            if budget_eps is not None:
                ep_snap = [p.detach().clone() for g in param_groups for p in g["params"]]

            perm = rng.permutation(active_imgs)
            for s in range(0, len(perm), batch_size):
                b_ids = perm[s:s + batch_size]
                if len(b_ids) == 0:
                    continue
                xb = x_tcal[b_ids].to(device, non_blocking=True)
                b_idx_l, cls_l, box_l, rc_l, rl_l = [], [], [], [], []
                for bi, idx in enumerate(b_ids):
                    arr = pseudo_per_img[int(idx)]
                    if arr.shape[0] == 0:
                        rc_l.append(np.zeros((0,), dtype=np.float32))
                        rl_l.append(np.zeros((0,), dtype=np.float32))
                        continue
                    rc_l.append(arr[:, 6].astype(np.float32) if arr.shape[1] >= 8 else np.ones((arr.shape[0],), dtype=np.float32))
                    rl_l.append(arr[:, 7].astype(np.float32) if arr.shape[1] >= 8 else np.ones((arr.shape[0],), dtype=np.float32))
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

                # Split backward: target graph freed BEFORE source anchor forward (exact same grad, ~45% less VRAM!)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if is_yolo:
                        l_det = _yolo_decoupled_clsloc_loss(model, xb, b_in, rc_l, rl_l, decoupled=decoupled_clsloc)
                    elif family == "rtdetr_l":
                        loss_vec, _ = model(b_in)
                        l_det = loss_vec.sum() / max(xb.shape[0], 1)
                        if decoupled_clsloc:
                            mw = float(np.mean([0.5 * (c.mean() + l.mean()) for c, l in zip(rc_l, rl_l) if c.size > 0]))
                            l_det = l_det * mw
                    elif is_tv:
                        imgs_l, targets_l = batch_to_frcnn_inputs(
                            {"img": xb.cpu(), "batch_idx": b_in["batch_idx"].cpu(), "cls": b_in["cls"].cpu(), "bboxes": b_in["bboxes"].cpu()},
                            R, device,
                        )
                        loss_dict = model(imgs_l, targets_l)
                        if decoupled_clsloc:
                            mc = float(np.mean([c.mean() for c in rc_l if c.size > 0]))
                            ml = float(np.mean([l.mean() for l in rl_l if l.size > 0]))
                            l_det = sum(
                                (mc * v if any(k in name for k in ("cls", "class", "objectness")) else ml * v)
                                for name, v in loss_dict.items()
                            )
                        else:
                            l_det = sum(loss_dict.values())
                    else:
                        raise ValueError(family)

                det_ok = bool(torch.isfinite(l_det).item())
                if not det_ok:
                    continue
                det_val = float(l_det.detach().item())
                l_det.backward()
                del l_det

                anc_val = 0.0
                anc_ok = True
                if cur_lam > 0.0 and src_ref_batches:
                    sb_idx = n_steps % len(src_ref_batches)
                    xb_s = x_src_anchor[sb_idx * batch_size:(sb_idx + 1) * batch_size].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        cur_s = C2._extract_source_anchor_tensor(model, family, xb_s, nc)
                        ref_s = [t.to(device, non_blocking=True) for t in src_ref_batches[sb_idx]]
                        l_anc = C2._source_anchor_loss(cur_s, ref_s, family, nc, R)
                    anc_ok = bool(torch.isfinite(l_anc).item())
                    if anc_ok:
                        anc_val = float(l_anc.detach().item())
                        (cur_lam * l_anc).backward()
                    del l_anc, cur_s, ref_s

                if anc_ok:
                    all_p = [p for g in param_groups for p in g["params"]]
                    torch.nn.utils.clip_grad_norm_(all_p, 3.0)
                    opt.step()
                    sched.step()
                    loss_det_sum += det_val
                    loss_anc_sum += anc_val
                    n_steps += 1
                else:
                    opt.zero_grad(set_to_none=True)

            # Innovation D: Check functional drift on independent held-out source val subset
            if eff_budget_eps is not None and src_val_refs and ep_snap is not None:
                drift = _measure_source_func_drift(model, family, nc, R, x_src_val, src_val_refs, device, batch_size=8)
                final_src_drift = drift
                if drift > eff_budget_eps:
                    # Half-step interpolation back toward pre-epoch snapshot + persistent LR halve + anchor boost
                    n_backtracks += 1
                    all_p = [p for g in param_groups for p in g["params"]]
                    with torch.no_grad():
                        for p, p0 in zip(all_p, ep_snap):
                            p.data.lerp_(p0, 0.5)
                    sched.base_lrs = [lr * 0.5 for lr in sched.base_lrs]
                    for g in opt.param_groups:
                        g["lr"] *= 0.5
                    cur_lam *= 1.5
                    final_src_drift = _measure_source_func_drift(model, family, nc, R, x_src_val, src_val_refs, device, batch_size=8)
    finally:
        if patched_lora:
            V2.merge_and_detach_conv_lora(patched_lora)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    else:
        peak_vram_mb = 0.0

    return {
        "adapted": n_steps > 0,
        "scope": scope,
        "lora_rank": lora_rank if scope == "lora_merged" else 0,
        "decoupled_clsloc": bool(decoupled_clsloc),
        "loss_granularity": ("instance_clsloc" if is_yolo else ("head_branch_clsloc" if is_tv else "batch_scalar")) if decoupled_clsloc else "standard",
        "n_train_params": int(n_train_params),
        "n_steps": n_steps,
        "n_budget_backtracks": n_backtracks,
        "final_src_val_drift": round(final_src_drift, 4),
        "mean_det_loss": round(loss_det_sum / max(n_steps, 1), 4),
        "mean_anchor_loss": round(loss_anc_sum / max(n_steps, 1), 4),
        "student_adapt_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "online_src_anchor_imgs": int(x_src_anchor.shape[0]) if (lambda_anchor > 0 and x_src_anchor is not None) else 0,
        "deploy_passes": 1.0,
    }


# =============================================================================
# 4. Full Controlled VISAGE v2.5 Suite Runner
# =============================================================================

def run_visage_v25(
    ckpt_path: str,
    dataset_name: str,
    protocol_seed: int = 20261218,
    eval_batch_size: int = 32,
    coco_workers: int = 4,
    n_calib: int = 128,
    real_only: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    group_map = E4._load_group_map(ds_cfg["split_csv"])

    model, meta = load_trained_cross_family(ckpt_path, device, classes_hint=classes)
    family = str(meta["family"])
    spec = meta["spec"]
    obs_layers = list(spec["obs_layers"])
    act_layers = list(spec["act_layers"])
    R = int(meta["imgsz"])
    condition = meta["args"].get("condition", "rgb_full")
    suite = ECF.DATASET_SUITES[dataset_name]

    print(f"\n================ VISAGE v2.5 DECORR+CLSLOC+LORA: {family} on {dataset_name} (R={R}, Ncal={n_calib}, real_only={real_only}) ================", flush=True)
    full_w_snap = V2._snapshot_full_weights(model)
    full_bn_snap = ES._snapshot_bn_full(model)
    ckpt_bn = P._ckpt_bn_state(model, obs_layers)

    t_off0 = time.perf_counter()
    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_ref_split"]),
        key=lambda r: r["image_id"],
    )
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(192, max(96, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])

    W0, H0 = int(float(src_ref_rows[0]["width"])), int(float(src_ref_rows[0]["height"]))
    g0 = S.letterbox_geometry(W0, H0, R)
    cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(src_ref_rows, R)
    # Disjoint anchor (64) and independent source-budget val subset (32) — both disjoint from ID test!
    x_src_anchor = x_ref[:64].clone()
    x_src_val = x_ref[64:min(96, x_ref.shape[0])].clone()

    # Precompute frozen source anchor & val refs ONCE per checkpoint (eliminates 7x-42x redundant forwards!)
    is_yolo_fam = family in ("yolo11n", "yolov8n", "yolo11m")
    use_bf16_fam = (not is_yolo_fam) and (device.type == "cuda")
    model.eval()
    cached_src_ref_batches: list[list[torch.Tensor]] = []
    cached_src_val_refs: list[list[torch.Tensor]] = []
    with torch.no_grad():
        for i in range(0, x_src_anchor.shape[0], 4):
            xb_s = x_src_anchor[i:i + 4].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fam):
                refs = C2._extract_source_anchor_tensor(model, family, xb_s, nc)
            cached_src_ref_batches.append([t.detach().float().cpu() for t in refs])
        for i in range(0, x_src_val.shape[0], 8):
            xb_v = x_src_val[i:i + 8].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_fam):
                refs = C2._extract_source_anchor_tensor(model, family, xb_v, nc)
            cached_src_val_refs.append([t.detach().float().cpu() for t in refs])

    # Offline geometry ONLY needed for legacy `v25_t4_bn` comparison (sf_dec needs 0 offline prep!)
    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    src_state = P._stats_to_state(src_stats, obs_layers)
    W_fisher = P._fisher_weights(src_stats, obs_layers, "fisher")
    W_joint = P._stack_layers(W_fisher, obs_layers)
    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    A3_phys = {ln: A_phys[ln][:, P.AX3] for ln in obs_layers}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, obs_layers)
    B_unlab, _, _ = ES.compute_unlabeled_nuisance_raw(model, x_ref, m_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    QB_joint, _ = P._orthonormal_basis(W_joint[:, None] * P._stack_layers(B_unlab, obs_layers), energy=0.90, max_rank=8)
    offline_prep_t4_s = round(time.perf_counter() - t_off0, 2)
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
    views_meta: dict[str, tuple[list[dict], list[dict]]] = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in suite["target_specs"]:
        tname = tspec["name"]
        is_synth = (tspec.get("synthetic_scale") is not None) or (tspec.get("stress_mode") is not None)
        if real_only and is_synth:
            continue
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
                cal_pool = P._sample_deterministic(cal_all, min(max(256, n_calib), len(cal_all)), protocol_seed)
                tgt_rows = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
            else:
                full_t = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
                cal_pool, tgt_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=protocol_seed, calib_frac=0.5)
                cal_pool = P._sample_deterministic(cal_pool, min(max(256, n_calib), len(cal_pool)), protocol_seed)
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
        if n_calib == 64:
            main_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(32, n_pool), replace=False).tolist())
            fb_idx, _, _ = E4.select_disjoint_feedback_indices(tpool_rows, main_idx, group_map, 32, np.random.default_rng(protocol_seed + 713))
            idx_sel = sorted(main_idx + fb_idx)
        else:
            idx_sel = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(n_calib, n_pool), replace=False).tolist())
        # Store as uint8 (4x less CPU RAM, crucial for N=256 multi-target jobs!)
        x_sel = x_tpool[idx_sel]
        x_tcal_u8 = (x_sel.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous() if x_sel.dtype != torch.uint8 else x_sel.clone()
        del x_tpool, x_sel
        prepared.append((tspec, x_tcal_u8, tgt_rows, t_imgs, t_gts, vkey, t_id_map))
    del ds_ho
    gc.collect()

    targets_out: dict[str, Any] = {}
    with ProcessPoolExecutor(
        max_workers=min(max(1, coco_workers), 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        V2._restore_full_weights(model, full_w_snap)
        dt_src_base = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_base_ap = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_src_base)).result()

        for tspec, x_tcal_u8, tgt_rows, t_imgs, t_gts, vkey, t_id_map in prepared:
            x_tcal = x_tcal_u8.to(torch.float32) / 255.0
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

            V2._restore_full_weights(model, full_w_snap)
            dt_tbase = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
            _, tgt_base_ap = coco_pool.submit(P._eval_compact_worker, ("tgt_base", vkey, dt_tbase)).result()
            base_pc = tgt_base_ap["per_class_ap50_95_pct"]

            futs: dict[str, tuple[dict[str, Any], Any, Any]] = {}

            def _submit(mname: str, m_meta: dict[str, Any]):
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                futs[mname] = (
                    m_meta,
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_s", "src", dt_s)),
                )

            # 1. Tent baseline (source-free) — ALSO cache its x_tcal detections for sf_dec (zero duplicate Tent!)
            V2._restore_full_weights(model, full_w_snap)
            tm = ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal, device, method="tent", batch_size=4)
            bs_i_t = min(eval_batch_size, 32 if is_yolo_fam else 16)
            tent_tcal_dts = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i_t)
            tm.update({"offline_src_calib": False, "online_src_anchor_imgs": 0, "teacher_consensus_s": 0.0, "deploy_passes": 1.0})
            _submit("tent_n", tm)

            # 2. Fair Sequential MixNorm a=0.25 (ChatGPT Section 5 gradient-free strong baseline)
            V2._restore_full_weights(model, full_w_snap)
            ts0 = time.perf_counter()
            ES.adapt_bn_sequential_online(model, full_bn_snap, x_tcal, alpha=0.25, device=device, batch_size=min(eval_batch_size, 32))
            _submit("seq_mixnorm_a025", {
                "offline_src_calib": False, "online_src_anchor_imgs": 0,
                "teacher_consensus_s": 0.0, "student_adapt_s": round(time.perf_counter() - ts0, 2), "deploy_passes": 1.0,
            })

            # Legacy 4-state consensus (for direct controlled comparison under identical epochs/LR/anchor)
            V2._restore_full_weights(model, full_w_snap)
            x_cal64 = x_tcal[:min(64, x_tcal.shape[0])]
            t_stats = exact_stats_multi_layer_single_pass(model, x_cal64, device, obs_layers, batch_size=min(eval_batch_size, 32))
            t_state = P._stats_to_state(t_stats, obs_layers)
            d_pool = {ln: t_state[ln] - src_state[ln] for ln in obs_layers}
            d_ckpt = {ln: t_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
            d_jw = W_joint * P._stack_layers(d_pool, obs_layers)
            u3 = P._solve_inversion(A3_joint_w, QB_joint, d_jw, use_oblique=True, lam_rel=0.05)
            inv_gains = IR._u3_to_inv_rgb_gains(u3)
            pl4 = C2.build_trajectory_pseudo_targets(
                model, family, nc, R, cbox, full_bn_snap, ckpt_bn, act_layers, d_ckpt, inv_gains,
                x_tcal, device, eval_bs=min(eval_batch_size, 32),
            )
            pl4_boxes = [
                (np.concatenate([a[:, :6], np.ones((a.shape[0], 2), dtype=np.float32)], axis=1) if a.shape[0] else np.zeros((0, 8), dtype=np.float32))
                for a in pl4["consensus"]
            ]

            # NEW VISAGE v2.5: 8-state Source-Free Decorrelated Multi-Scale Consensus (reusing tent_tcal_dts!)
            pl_sf = build_sf_decorrelated_consensus(
                model, family, nc, R, cbox, full_w_snap, x_tcal, device,
                eval_bs=min(eval_batch_size, 32), precomputed_tent_dts=tent_tcal_dts,
            )
            t_sf_wall = pl_sf["meta"]["teacher_consensus_s"]

            # 3-7. STRICT SINGLE-FACTOR CONTROLLED ABLATIONS (exact same epochs=4, lr, anchor=2.0, init=keep!)
            ctrl_specs = [
                ("v25_t4_bn",              pl4_boxes,          "bn_only",     0, 2.0, False, True,  pl4["meta"]["consensus_wall_s"], None),
                ("v25_sfdec_bn",           pl_sf["consensus"], "bn_only",     0, 2.0, False, False, t_sf_wall, None),
                ("v25_sfdec_lora_r2",      pl_sf["consensus"], "lora_merged", 2, 2.0, False, False, t_sf_wall, None),
                ("v25_sfdec_lora_r4",      pl_sf["consensus"], "lora_merged", 4, 2.0, False, False, t_sf_wall, None),
                ("v25_sfdec_lora_r8",      pl_sf["consensus"], "lora_merged", 8, 2.0, False, False, t_sf_wall, None),
                ("v25_decoupled_lora_r4",  pl_sf["consensus"], "lora_merged", 4, 2.0, True,  False, t_sf_wall, None),
                ("v25_sf_no_anchor_lora",  pl_sf["consensus"], "lora_merged", 4, 0.0, True,  False, t_sf_wall, None),
            ]
            r1_dts = r1_hf = None
            for cname, pboxes, sc_name, rk, lam_a, dec_flag, off_s, twall, beps in ctrl_specs:
                V2._restore_full_weights(model, full_w_snap)
                am = adapt_visage_v25(
                    model, family, nc, R, x_tcal, pboxes,
                    (x_src_anchor if lam_a > 0 else None), (x_src_val if beps is not None else None),
                    device, scope=sc_name, lora_rank=rk, lr_bn=2.5e-3, lr_body=5e-4,
                    epochs=4, batch_size=4, lambda_anchor=lam_a, decoupled_clsloc=dec_flag, budget_eps=beps,
                    cached_src_ref_batches=(cached_src_ref_batches if lam_a > 0 else None),
                    cached_src_val_refs=(cached_src_val_refs if beps is not None else None),
                )
                am.update({"offline_src_calib": off_s, "teacher_consensus_s": twall})
                _submit(cname, am)
                if cname == "v25_decoupled_lora_r4":
                    r1_dts = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i_t)
                    x_hf = V2._hflip_content_tensor(x_tcal, cbox)
                    r1_hf = V2._unflip_dets_dict(V2._infer_all(model, family, nc, R, x_hf, device, bs_i_t), cbox)
                    del x_hf

            # 8. Flagship VISAGE v2.5: 2-Round Progressive + Decoupled Cls/Loc + Source-Function-Budgeted LoRA (r=4)
            pl_r2 = build_sf_decorrelated_consensus(
                model, family, nc, R, cbox, full_w_snap, x_tcal, device, eval_bs=min(eval_batch_size, 32),
                extra_states={"r1_student": r1_dts, "r1_hflip": r1_hf},
                cached_base_dts=pl_sf["state_dts"],
            )
            V2._restore_full_weights(model, full_w_snap)
            am_flag = adapt_visage_v25(
                model, family, nc, R, x_tcal, pl_r2["consensus"], x_src_anchor, x_src_val, device,
                scope="lora_merged", lora_rank=4, lr_bn=2.5e-3, lr_body=5e-4,
                epochs=5, batch_size=4, lambda_anchor=2.0, decoupled_clsloc=True, budget_eps=0.10,
                cached_src_ref_batches=cached_src_ref_batches,
                cached_src_val_refs=cached_src_val_refs,
            )
            am_flag.update({
                "offline_src_calib": False,
                "teacher_consensus_s": round(t_sf_wall + pl_r2["meta"]["teacher_consensus_s"], 2),
                "r2_consensus_boxes": pl_r2["meta"]["n_consensus_boxes"],
            })
            _submit("v25_budgeted_prog2r_lora", am_flag)
            V2._restore_full_weights(model, full_w_snap)

            methods_res = {}
            parts = []
            for mname, (m_meta, ft, fs) in futs.items():
                _, mt = ft.result()
                _, ms = fs.result()
                dt_pp = round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4)
                ds_pp = round(ms["primary_ap"] - src_base_ap["primary_ap"], 4)
                wc_pp = E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name)
                methods_res[mname] = {
                    **m_meta, "d_tgt_pp": dt_pp, "d_src_pp": ds_pp, "worst_cls_delta_pp": wc_pp,
                    "target": mt, "source": ms,
                }
                if mname in ("tent_n", "seq_mixnorm_a025", "v25_t4_bn", "v25_sfdec_bn", "v25_sfdec_lora_r4", "v25_decoupled_lora_r4", "v25_sf_no_anchor_lora", "v25_budgeted_prog2r_lora"):
                    parts.append(f"{mname.replace('v25_','')}={dt_pp:+5.2f}/{ds_pp:+5.2f}")

            targets_out[tname] = {
                "target_base": tgt_base_ap,
                "source_base": src_base_ap,
                "t4_meta": pl4["meta"],
                "sfdec_meta": pl_sf["meta"],
                "methods": methods_res,
            }
            print(f"  [{tname:18s}] base={tgt_base_ap['primary_ap']:5.2f}% (4s={pl4['meta']['n_consensus_boxes']} sf8={pl_sf['meta']['n_consensus_boxes']}) | " + " | ".join(parts), flush=True)
            del tgt_pack, tgt_ds, x_tcal, tent_tcal_dts
            gc.collect()

    return {
        "protocol_version": "visage_v25_decorr_clsloc_lora_v1",
        "family": family,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "n_calib": n_calib,
        "real_only": bool(real_only),
        "offline_prep_t4_s": offline_prep_t4_s,
        "offline_prep_sfdec_s": 0.0,
        "elapsed_sec": round(time.time() - t0, 1),
        "targets": targets_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=list(ECF.DATASET_SUITES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--coco_workers", type=int, default=4)
    ap.add_argument("--n_calib", type=int, default=128)
    ap.add_argument("--real_only", action="store_true")
    args = ap.parse_args()
    res = run_visage_v25(
        args.ckpt, args.dataset,
        eval_batch_size=args.eval_batch_size,
        coco_workers=args.coco_workers,
        n_calib=args.n_calib,
        real_only=args.real_only,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[SAVED VISAGE v2.5] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
