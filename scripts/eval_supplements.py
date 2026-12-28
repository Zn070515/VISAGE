# -*- coding: utf-8 -*-
"""Reviewer-Proof Supplemental Evaluations for VISAGE (Cross-Family + YOLO11n).

Zero retraining. Runs four high-value supplemental diagnostics on any trained VISAGE checkpoint
(YOLO11n, YOLOv8n, Faster R-CNN R50-FPN-v2, RT-DETR-L):

  Supp A — Exact Image-Level TP / FP / FN Decomposition (resolving unlabeled count-ratio caveat):
           Matches detections to GT at IoU >= 0.5 (same-class greedy) at conf >= 0.05 and >= 0.25
           for Keep, early-BN (`m1_m2_std_bn`), and DUA-N64, directly quantifying FP expansion vs TP recovery.

  Supp B — Source-Label-Free Nuisance Basis (B_unlab) & N_ref Sensitivity Ablation:
           Tests N_ref in {32, 64, 128, 192} and a 100% label-free B_unlab constructed purely from
           within-luminance-quartile image contrasts (gradient texture, spatial contrast, chroma energy,
           high-frequency Laplacian energy), measuring theta_min and Stage-1 LOLO gating parity vs labeled B.

  Supp C — Modern External Gradient-TTA Baselines (`Tent-N64`, ICLR 2021 & `SAR-N64`, ICLR 2023):
           Adapts BN affine parameters (gamma, beta) + running stats on the exact same 64 unlabeled
           target images (16 mini-batches of 4) via class-score entropy minimization (Tent) and
           high-entropy-filtered Sharpness-Aware Minimization (SAR), evaluating target AP, source AP,
           worst-class delta, wall-clock time, and peak VRAM.

  Supp D — Simple Heuristic Gate Comparators (`BN-Drift-Gate` & `Conf-Gate`):
           Computes raw early-BN Fisher/z-drift and baseline confidence drop on x_tcal / x_tfb
           for direct comparison against Stage-1 LOLO photometric consistency gating.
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

import cv2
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

AX3 = P.AX3


# =============================================================================
# Supp A: Exact Image-Level TP / FP / FN Decomposition (IoU >= 0.5, same-class)
# =============================================================================

@torch.no_grad()
def evaluate_tp_fp_decomposition(
    model: nn.Module,
    family: str,
    eval_pack: dict[str, Any],
    classes: list[str],
    R: int,
    device: torch.device,
    conf_thresholds: tuple[float, ...] = (0.05, 0.25),
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    """Exact greedy same-class TP / FP / FN / Precision / Recall / F1 at IoU >= 0.5."""
    c2i = {c: i for i, c in enumerate(classes)}
    gts_by_img: dict[str, np.ndarray] = {}
    tmp_gt: dict[str, list[list[float]]] = {}
    for g in eval_pack["gts"]:
        x1, y1, x2, y2 = g["bbox_xyxy"]
        tmp_gt.setdefault(g["image_id"], []).append([x1, y1, x2, y2, 1.0, float(c2i[g["class_name"]])])
    for iid, rows in tmp_gt.items():
        gts_by_img[iid] = np.asarray(rows, dtype=np.float64)

    total_gt = sum(arr.shape[0] for arr in gts_by_img.values())
    counts = {thr: {"tp": 0, "fp": 0, "fn": 0, "n_dt": 0} for thr in conf_thresholds}

    min_conf = min(conf_thresholds)
    model.eval()
    for batch in eval_pack["loader"]:
        xb = batch["img"]
        dets_list = infer_dets_list_adapter(
            model, family, xb, R=R, nc=len(classes), device=device,
            conf=min_conf, iou=0.7, max_det=300, batch_size=xb.shape[0],
        )
        for iid, arr in zip(batch["image_id"], dets_list):
            gt_arr = gts_by_img.get(iid, np.zeros((0, 6), dtype=np.float64))
            for thr in conf_thresholds:
                dt_arr = arr[arr[:, 4] >= thr].astype(np.float64) if arr.shape[0] > 0 else np.zeros((0, 6), dtype=np.float64)
                pairs, _ = E4.greedy_match_same_class(dt_arr, gt_arr, iou_thr=iou_thr)
                tp = len(pairs)
                fp = int(dt_arr.shape[0]) - tp
                fn = int(gt_arr.shape[0]) - tp
                counts[thr]["tp"] += tp
                counts[thr]["fp"] += fp
                counts[thr]["fn"] += fn
                counts[thr]["n_dt"] += int(dt_arr.shape[0])

    out: dict[str, Any] = {"total_gt": int(total_gt)}
    for thr in conf_thresholds:
        c = counts[thr]
        prec = c["tp"] / max(c["tp"] + c["fp"], 1)
        rec = c["tp"] / max(total_gt, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        out[f"conf_{thr:.2f}"] = {
            "tp": int(c["tp"]),
            "fp": int(c["fp"]),
            "fn": int(c["fn"]),
            "n_dt": int(c["n_dt"]),
            "precision_pct": round(100.0 * prec, 2),
            "recall_pct": round(100.0 * rec, 2),
            "f1_pct": round(100.0 * f1, 2),
        }
    return out


# =============================================================================
# Supp B: 100% Label-Free Nuisance Basis B_unlab & N_ref Sensitivity Ablation
# =============================================================================

def compute_unlabeled_nuisance_raw(
    model: nn.Module,
    x_src: torch.Tensor,
    mask_src: torch.Tensor,
    device: torch.device,
    layers: list[str],
    batch_size: int = 16,
) -> tuple[dict[str, np.ndarray], list[str], float]:
    """Construct 100% source-label-free luminance-stratified nuisance basis B_unlab.

    Uses four image-only structural contrasts (top-50% vs bottom-50% strictly within 4 source
    luminance quartiles, zero labels and zero pixel edits):
      1. Luma-normalized gradient texture energy
      2. Within-image spatial luminance standard deviation (local contrast / clutter)
      3. Chroma saturation energy (channel spread)
      4. High-frequency Laplacian edge density
    """
    luma = 0.299 * x_src[:, 0] + 0.587 * x_src[:, 1] + 0.114 * x_src[:, 2]
    m2 = mask_src[:, 0].to(torch.float32)
    m_sum = m2.sum(dim=(1, 2)).clamp(min=1.0)
    mean_luma = (luma * m2).sum(dim=(1, 2)) / m_sum
    img_luma = mean_luma.numpy().astype(np.float64)

    # 1. Gradient texture energy
    dx = (luma[:, :, 1:] - luma[:, :, :-1]).abs() * m2[:, :, 1:] * m2[:, :, :-1]
    dy = (luma[:, 1:, :] - luma[:, :-1, :]).abs() * m2[:, 1:, :] * m2[:, :-1, :]
    grad_np = (((dx.sum(dim=(1, 2)) + dy.sum(dim=(1, 2))) / (2.0 * m_sum)) / (mean_luma + 1e-3)).numpy().astype(np.float64)

    # 2. Spatial luminance std (normalized by mean luma)
    var_luma = (((luma - mean_luma[:, None, None]) ** 2) * m2).sum(dim=(1, 2)) / m_sum
    std_np = (torch.sqrt(var_luma.clamp(min=1e-12)) / (mean_luma + 1e-3)).numpy().astype(np.float64)

    # 3. Chroma saturation energy
    c_max = x_src.max(dim=1).values
    c_min = x_src.min(dim=1).values
    sat_np = (((c_max - c_min) * m2).sum(dim=(1, 2)) / m_sum).numpy().astype(np.float64)

    # 4. High-frequency Laplacian energy
    lap = (4.0 * luma[:, 1:-1, 1:-1] - luma[:, :-2, 1:-1] - luma[:, 2:, 1:-1] - luma[:, 1:-1, :-2] - luma[:, 1:-1, 2:]).abs()
    lap_m = m2[:, 1:-1, 1:-1]
    lap_np = (((lap * lap_m).sum(dim=(1, 2)) / lap_m.sum(dim=(1, 2)).clamp(min=1.0)) / (mean_luma + 1e-3)).numpy().astype(np.float64)

    B_cols = {ln: [] for ln in layers}
    col_names = []
    max_gap = 0.0
    for cname, vals in [
        ("unlab_grad_texture", grad_np),
        ("unlab_spatial_std", std_np),
        ("unlab_chroma_sat", sat_np),
        ("unlab_laplacian_hf", lap_np),
    ]:
        hi, lo = P._within_luma_quartile_split(vals, img_luma, n_strata=4)
        if len(hi) >= 8 and len(lo) >= 8:
            st_a = P._stats_to_state(exact_stats_multi_layer_single_pass(model, x_src[hi], device, layers, batch_size=batch_size), layers)
            st_b = P._stats_to_state(exact_stats_multi_layer_single_pass(model, x_src[lo], device, layers, batch_size=batch_size), layers)
            for ln in layers:
                B_cols[ln].append(st_a[ln] - st_b[ln])
            col_names.append(cname)
            max_gap = max(max_gap, float(abs(img_luma[hi].mean() - img_luma[lo].mean())))
    B_raw = {ln: np.stack(B_cols[ln], axis=1) for ln in layers}
    return B_raw, col_names, round(max_gap, 5)


def run_nref_and_unlabeled_b_ablation(
    model: nn.Module,
    obs_layers: list[str],
    act_layers: list[str],
    ckpt_bn: dict,
    x_ref_full: torch.Tensor,
    m_ref_full: torch.Tensor,
    src_ref_rows_full: list[dict],
    gts_ref_full: list[dict],
    classes: list[str],
    target_tcal_map: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compare labeled B vs 100% label-free B_unlab across N_ref in {32, 64, 128, 192}.

    Returns `(results, cached_stats)` where `cached_stats` contains `src_stats_full` and
    `tgt_stats_by_name` so downstream Supp D avoids redundant GPU passes (100% bit-identical).
    """
    P._restore_bn(model, ckpt_bn)
    m1 = act_layers[0]
    C_m1 = ckpt_bn[m1][0].shape[0]
    cfg = ECF.POFA_V1_CFG
    results: dict[str, Any] = {}

    # Precompute frozen-model target stats ONCE across all targets (avoids 7x duplicate GPU forwards!)
    tgt_stats_cache: dict[str, dict] = {}
    tgt_state_cache: dict[str, dict[str, np.ndarray]] = {}
    for tname, x_tcal in target_tcal_map.items():
        ts = exact_stats_multi_layer_single_pass(model, x_tcal, device, obs_layers, batch_size=batch_size)
        tgt_stats_cache[tname] = ts
        tgt_state_cache[tname] = P._stats_to_state(ts, obs_layers)

    src_stats_full = None
    for n_sub in (32, 64, 128, 192):
        k = min(n_sub, x_ref_full.shape[0])
        x_s = x_ref_full[:k]
        m_s = m_ref_full[:k]
        rows_s = src_ref_rows_full[:k]
        row_ids = {r["image_id"] for r in rows_s}
        gts_s = [g for g in gts_ref_full if g["image_id"] in row_ids]

        src_stats = exact_stats_multi_layer_single_pass(model, x_s, device, obs_layers, batch_size=batch_size)
        if k == x_ref_full.shape[0]:
            src_stats_full = src_stats
        src_state = P._stats_to_state(src_stats, obs_layers)
        W_fisher = P._fisher_weights(src_stats, obs_layers, "fisher")
        W_joint = P._stack_layers(W_fisher, obs_layers)
        A_phys = P._compute_photometric_jacobian(model, x_s, m_s, device, obs_layers, batch_size=batch_size)
        A5_w = W_joint[:, None] * P._stack_layers(A_phys, obs_layers)
        A3_phys = {ln: A_phys[ln][:, AX3] for ln in obs_layers}
        A3_w = W_joint[:, None] * P._stack_layers(A3_phys, obs_layers)
        QA5, _ = P._orthonormal_basis(A5_w, energy=0.999, max_rank=5)
        QA3, _ = P._orthonormal_basis(A3_w, energy=0.999, max_rank=3)

        # Build both labeled B (if k>=64) and unlabeled B_unlab
        variants = {}
        B_unlab, unlab_names, unlab_gap = compute_unlabeled_nuisance_raw(model, x_s, m_s, device, obs_layers, batch_size=batch_size)
        variants["unlabeled_B"] = (B_unlab, unlab_names, unlab_gap)
        if k >= 64:
            B_lab, lab_names, lab_aud = P._compute_semantic_confounder_raw(
                model, x_s, m_s, rows_s, gts_s, classes, device, obs_layers, batch_size=batch_size
            )
            variants["labeled_B"] = (B_lab, lab_names, float(lab_aud.get("max_abs_luma_gap", 0.0)))

        sub_out = {}
        for vname, (B_raw, b_names, lgap) in variants.items():
            Bw = W_joint[:, None] * P._stack_layers(B_raw, obs_layers)
            QB, _ = P._orthonormal_basis(Bw, energy=0.90, max_rank=8)
            ang5 = P._principal_angles_deg(QA5, QB)
            ang3 = P._principal_angles_deg(QA3, QB)
            per_tgt = {}
            for tname in target_tcal_map:
                t_state = tgt_state_cache[tname]
                d_pool = {ln: t_state[ln] - src_state[ln] for ln in obs_layers}
                d_ckpt = {ln: t_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
                d_jw = W_joint * P._stack_layers(d_pool, obs_layers)
                lolo_vals = []
                for hold_ln in obs_layers:
                    obs_other = [ln for ln in obs_layers if ln != hold_ln]
                    Wo = P._stack_layers(W_fisher, obs_other)
                    Ao = Wo[:, None] * P._stack_layers(A_phys, obs_other)
                    Bo = Wo[:, None] * P._stack_layers(B_raw, obs_other)
                    QBo, _ = P._orthonormal_basis(Bo, energy=0.90, max_rank=6)
                    do = Wo * P._stack_layers(d_pool, obs_other)
                    u_o = P._solve_inversion(Ao, QBo, do, use_oblique=True, lam_rel=0.05)
                    pw = W_fisher[hold_ln] * (A_phys[hold_ln] @ u_o)
                    ow = W_fisher[hold_ln] * d_pool[hold_ln]
                    lolo_vals.append(float(np.dot(pw, ow) / (np.linalg.norm(pw) * np.linalg.norm(ow) + 1e-12)))
                min_lolo = round(min(lolo_vals), 4)
                u3 = P._solve_inversion(A3_w, QB, d_jw, use_oblique=True, lam_rel=0.05)
                lvr = round(float(d_ckpt[m1][C_m1:].mean()), 4)
                uexp = round(float(abs(u3[0])), 4)
                s1_pass = not (min_lolo < cfg["lolo_thr"] or lvr > cfg["lvr_max"] or uexp < cfg["u_exp_min"])
                per_tgt[tname] = {"min_lolo_cos": min_lolo, "lvr_m1_signed": lvr, "u_exp_abs": uexp, "stage1_pass": s1_pass}

            sub_out[vname] = {
                "rank_B": int(QB.shape[1]),
                "n_contrasts": len(b_names),
                "max_luma_gap": lgap,
                "theta_min_5ax_deg": round(min(ang5), 2) if ang5 else None,
                "theta_min_3ax_deg": round(min(ang3), 2) if ang3 else None,
                "targets": per_tgt,
            }
        results[f"Nref_{k}"] = sub_out
    if src_stats_full is None:
        src_stats_full = exact_stats_multi_layer_single_pass(model, x_ref_full, device, obs_layers, batch_size=batch_size)
    P._restore_bn(model, ckpt_bn)
    return results, {"src_stats_full": src_stats_full, "tgt_state_cache": tgt_state_cache}


# =============================================================================
# Supp C: Modern External Gradient-TTA Baselines — Tent-N64 & SAR-N64
# =============================================================================

def _snapshot_bn_full(model: nn.Module) -> dict[str, dict[str, Any]]:
    snap = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            snap[name] = {
                "rm": m.running_mean.detach().clone(),
                "rv": m.running_var.detach().clone(),
                "nbt": m.num_batches_tracked.detach().clone(),
                "w": m.weight.detach().clone() if m.weight is not None else None,
                "b": m.bias.detach().clone() if m.bias is not None else None,
                "mom": m.momentum,
            }
    return snap


def _restore_bn_full(model: nn.Module, snap: dict[str, dict[str, Any]]) -> None:
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d) and name in snap:
            s = snap[name]
            m.running_mean.data.copy_(s["rm"])
            m.running_var.data.copy_(s["rv"])
            m.num_batches_tracked.data.copy_(s["nbt"])
            if m.weight is not None and s["w"] is not None:
                m.weight.data.copy_(s["w"])
            if m.bias is not None and s["b"] is not None:
                m.bias.data.copy_(s["b"])
            m.momentum = s["mom"]


def _detection_entropy_loss(
    model: nn.Module,
    family: str,
    xb: torch.Tensor,
    nc: int,
    sar_margin: float | None = None,
) -> torch.Tensor | None:
    """Compute differentiable detection-head class entropy over high-confidence foreground candidates."""
    if family in ("yolo11n", "yolov8n", "yolo11m"):
        # Model is in eval mode for detection head decoding (with BN layers in train mode)
        out = model(xb)
        pred = out[0] if isinstance(out, (list, tuple)) else out  # (B, 4+nc, A)
        cls_scores = pred[:, 4:4 + nc, :].transpose(1, 2).reshape(-1, nc)  # sigmoid probs in (0,1)
        max_p, _ = cls_scores.max(dim=-1)
        fg = max_p >= 0.10
        if not fg.any():
            top_k = min(64, max_p.numel())
            idx = torch.topk(max_p, k=top_k).indices
            p = cls_scores[idx]
        else:
            p = cls_scores[fg]
        # Normalized multi-class probability distribution over foreground classes
        p_norm = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        ent = -(p_norm * torch.log(p_norm.clamp(min=1e-6))).sum(dim=-1)

    elif family == "rtdetr_l":
        out = model(xb)
        # out[1][1] = (1, B, 300, nc) raw decoder logits
        logits = out[1][1][-1].reshape(-1, nc)
        probs = torch.sigmoid(logits)
        max_p, _ = probs.max(dim=-1)
        fg = max_p >= 0.10
        sel_logits = logits[fg] if fg.any() else logits[torch.topk(max_p, k=min(64, max_p.numel())).indices]
        p_soft = torch.softmax(sel_logits, dim=-1)
        ent = -(p_soft * torch.log(p_soft.clamp(min=1e-6))).sum(dim=-1)

    elif family == "fasterrcnn_r50_v2":
        # Hook into roi_heads.box_predictor to read differentiable class logits (K, nc+1)
        captured: list[torch.Tensor] = []

        def _hook(_mod, _inp, out):
            if isinstance(out, (tuple, list)) and len(out) >= 1:
                captured.append(out[0])

        h = model.roi_heads.box_predictor.register_forward_hook(_hook)
        try:
            _ = model(xb)
        finally:
            h.remove()
        if not captured:
            return None
        logits = captured[0]  # (N_roi, nc+1), col 0 is background
        probs = torch.softmax(logits, dim=-1)
        fg_max = probs[:, 1:].max(dim=-1).values
        fg = fg_max >= 0.10
        sel_probs = probs[fg] if fg.any() else probs[torch.topk(fg_max, k=min(64, fg_max.numel())).indices]
        ent = -(sel_probs * torch.log(sel_probs.clamp(min=1e-6))).sum(dim=-1)

    elif family in ("retinanet_r50_v2", "fcos_r50"):
        # Hook into head.classification_head to read differentiable logits (B, N_anc, nc+1)
        captured = []

        def _hook(_mod, _inp, out):
            if torch.is_tensor(out):
                captured.append(out)

        h = model.head.classification_head.register_forward_hook(_hook)
        try:
            _ = model(xb)
        finally:
            h.remove()
        if not captured:
            return None
        logits = captured[0].reshape(-1, captured[0].shape[-1])  # (M, nc+1)
        fg_logits = logits[:, 1:] if logits.shape[-1] == nc + 1 else logits
        probs = torch.sigmoid(fg_logits)
        max_p, _ = probs.max(dim=-1)
        fg = max_p >= 0.10
        sel_logits = fg_logits[fg] if fg.any() else fg_logits[torch.topk(max_p, k=min(128, max_p.numel())).indices]
        p_soft = torch.softmax(sel_logits, dim=-1)
        ent = -(p_soft * torch.log(p_soft.clamp(min=1e-6))).sum(dim=-1)
    else:
        raise ValueError(family)

    if sar_margin is not None:
        keep = ent < float(sar_margin)
        if not keep.any():
            return None
        ent = ent[keep]
    return ent.mean()


@torch.no_grad()
def adapt_bn_sequential_online(
    model: nn.Module,
    full_bn_snap: dict[str, dict[str, Any]],
    x_tcal_64: torch.Tensor,
    alpha: float,
    device: torch.device,
    batch_size: int = 16,
) -> None:
    """True sequential/online All-BN recalibration (upstream BN updates propagate to downstream layers).

    Unlike simultaneous frozen-snapshot replacement (`adapt_bn_subset_alpha`), this runs forward passes
    with all BatchNorm2d layers in `train()` mode and `momentum=None` (exact cumulative moving average)
    so downstream BN layers observe the post-adaptation activation distribution of upstream layers.
    For `alpha < 1.0` (sequential MixNorm), geometrically interpolates each layer's sequential target
    statistics with its frozen source checkpoint statistics in log-variance space.
    """
    _restore_bn_full(model, full_bn_snap)
    bns = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    model.eval()
    for _, m in bns:
        m.train()
        m.reset_running_stats()
        m.momentum = None  # exact cumulative average across mini-batches
    try:
        for s in range(0, x_tcal_64.shape[0], batch_size):
            xb = x_tcal_64[s:s + batch_size].to(device, non_blocking=True)
            _ = model(xb)
    finally:
        model.eval()
        for n, m in bns:
            m.momentum = full_bn_snap[n]["mom"]

    if alpha < 1.0:
        a = float(alpha)
        for n, m in bns:
            src_rm = full_bn_snap[n]["rm"].to(m.running_mean.device, dtype=torch.float64)
            src_rv = full_bn_snap[n]["rv"].to(m.running_var.device, dtype=torch.float64).clamp(min=1e-6)
            tgt_rm = m.running_mean.detach().to(torch.float64)
            tgt_rv = m.running_var.detach().to(torch.float64).clamp(min=1e-6)
            new_rm = (1.0 - a) * src_rm + a * tgt_rm
            new_lv = (1.0 - a) * torch.log(src_rv) + a * torch.log(tgt_rv)
            m.running_mean.data.copy_(new_rm.to(m.running_mean.dtype))
            m.running_var.data.copy_(torch.exp(new_lv.clamp(-20.0, 20.0)).to(m.running_var.dtype))


@torch.no_grad()
def adapt_bn_subset_alpha(
    model: nn.Module,
    layer_names: list[str],
    x_tcal_64: torch.Tensor,
    alpha: float,
    device: torch.device,
    batch_size: int = 16,
    precomputed_stats: dict[str, Any] | None = None,
) -> None:
    """Schneider et al. (NeurIPS 2020) MixNorm / BN-alpha or layer-depth subset adaptation in log-var space."""
    ckpt_st = P._ckpt_bn_state(model, layer_names)
    if precomputed_stats is not None:
        tgt_stats = {ln: precomputed_stats[ln] for ln in layer_names}
    else:
        tgt_stats = exact_stats_multi_layer_single_pass(model, x_tcal_64, device, layer_names, batch_size=min(batch_size, 32))
    tgt_st = P._stats_to_state(tgt_stats, layer_names)
    deltas = {ln: float(alpha) * (tgt_st[ln] - ckpt_st[ln][2]) for ln in layer_names}
    P._apply_state_delta(model, ckpt_st, deltas)


def adapt_tent_or_sar_one_shot(
    model: nn.Module,
    family: str,
    nc: int,
    x_tcal_64: torch.Tensor,
    device: torch.device,
    method: str = "tent",
    lr: float = 2.5e-4,
    batch_size: int = 4,
    sar_rho: float = 0.05,
) -> dict[str, Any]:
    """Fixed-budget one-shot Tent-N64 (ICLR 2021) or SAR-N64 (ICLR 2023) on BN affine params + stats."""
    assert method in ("tent", "sar")
    # Freeze all parameters except BN affine (gamma, beta)
    orig_req = {n: p.requires_grad for n, p in model.named_parameters()}
    bn_params: list[torch.nn.Parameter] = []
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.train()  # updates running stats + uses batch stats
            if m.weight is not None:
                m.weight.requires_grad_(True)
                bn_params.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad_(True)
                bn_params.append(m.bias)

    opt = torch.optim.SGD(bn_params, lr=lr, momentum=0.9) if method == "sar" else torch.optim.Adam(bn_params, lr=lr)
    sar_margin = (0.4 * math.log(max(nc, 2))) if method == "sar" else None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    n_steps = 0
    n_skipped = 0

    try:
        for s in range(0, x_tcal_64.shape[0], batch_size):
            xb = x_tcal_64[s:s + batch_size].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = _detection_entropy_loss(model, family, xb, nc, sar_margin=sar_margin)
            if loss is None or not torch.isfinite(loss):
                n_skipped += 1
                continue
            loss.backward()

            if method == "tent":
                torch.nn.utils.clip_grad_norm_(bn_params, 5.0)
                opt.step()
            else:
                # SAR: SAM first-step ascent + second-step filtered descent
                grad_norm = torch.norm(
                    torch.stack([p.grad.norm(p=2) for p in bn_params if p.grad is not None]), p=2
                )
                if not torch.isfinite(grad_norm) or grad_norm.item() < 1e-12:
                    n_skipped += 1
                    continue
                scale = sar_rho / (grad_norm + 1e-12)
                e_ws = []
                with torch.no_grad():
                    for p in bn_params:
                        if p.grad is not None:
                            ew = p.grad * scale
                            p.add_(ew)
                            e_ws.append((p, ew))
                opt.zero_grad(set_to_none=True)
                # Freeze BN running-stat momentum during SAM's perturbed second forward pass
                # so running_mean/running_var are updated once per batch (unperturbed), not twice.
                saved_moms = []
                for m in model.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        saved_moms.append((m, m.momentum))
                        m.momentum = 0.0
                try:
                    loss2 = _detection_entropy_loss(model, family, xb, nc, sar_margin=sar_margin)
                    if loss2 is not None and torch.isfinite(loss2):
                        loss2.backward()
                finally:
                    for m, mom in saved_moms:
                        m.momentum = mom
                with torch.no_grad():
                    for p, ew in e_ws:
                        p.sub_(ew)
                if loss2 is not None and torch.isfinite(loss2):
                    torch.nn.utils.clip_grad_norm_(bn_params, 5.0)
                    opt.step()
                else:
                    n_skipped += 1
            n_steps += 1
    finally:
        model.eval()
        for n, p in model.named_parameters():
            p.requires_grad_(orig_req[n])

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    else:
        peak_mb = 0.0
    return {
        "method": f"{method}_n64",
        "n_images": int(x_tcal_64.shape[0]),
        "batch_size": int(batch_size),
        "n_steps": int(n_steps),
        "n_skipped": int(n_skipped),
        "adapt_wall_s": round(time.perf_counter() - t0, 4),
        "peak_vram_mb": peak_mb,
    }


# =============================================================================
# Main runner
# =============================================================================

def run_supplements_for_ckpt(
    ckpt_path: str,
    dataset_name: str,
    protocol_seed: int = 20261218,
    batch_size: int = 16,
    eval_batch_size: int = 32,
    coco_workers: int = 8,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    t0 = time.time()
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
    R = int(meta["imgsz"])
    condition = meta["args"].get("condition", "rgb_full")

    suite = ECF.DATASET_SUITES[dataset_name]
    source_ref_split = suite["source_ref_split"]
    source_eval_split = suite["source_eval_split"]
    target_specs = suite["target_specs"]

    print(f"\n================ SUPPLEMENTS (A/B/C/D): {family} on {dataset_name} (R={R}) ================", flush=True)
    ckpt_bn = P._ckpt_bn_state(model, obs_layers)
    full_bn_snap = _snapshot_bn_full(model)

    # Source pools
    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_ref_split),
        key=lambda r: r["image_id"],
    )
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(192, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])

    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(src_ref_rows, R)
    _, gts_ref = ground_truth_for(src_ref_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)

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

    # Prepare compact calibration slices (32/64 imgs) + lightweight target metadata.
    # Full target image datasets (`tgt_ds`) are built lazily one target at a time to cap RAM at ~5-6 GB.
    prepared = []
    views_meta = {"src": (src_eval_imgs, src_eval_gts)}
    target_tcal32_map = {}
    for tspec in target_specs:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None:
            sc_val = float(tspec["synthetic_scale"])
            cbox = _cbox()
            x_tpool = apply_content_brightness_scale(ds_ho.arr, sc_val, cbox)
            tpool_rows = src_ho_rows
            tgt_rows = None
            t_imgs, t_gts = src_eval_imgs, src_eval_gts
            vkey, t_id_map = "src", src_id_map
        elif tspec.get("stress_mode") is not None:
            smode = tspec["stress_mode"]
            cbox = _cbox()
            x_tpool = E5.apply_compound_stress_u8(ds_ho.arr, cbox, smode, base_seed=20261225, workers=8)
            tpool_rows = src_ho_rows
            tgt_rows = None
            t_imgs, t_gts = src_eval_imgs, src_eval_gts
            vkey, t_id_map = "src", src_id_map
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
        x_tcal_32 = x_tpool[main_idx].clone()
        x_tcal_64 = x_tpool[idx_64].clone()
        del x_tpool
        target_tcal32_map[tname] = x_tcal_32
        prepared.append((tspec, x_tcal_32, x_tcal_64, tgt_rows, t_imgs, t_gts, vkey, t_id_map))
    gc.collect()

    # --- Supp B: Label-Free B_unlab & N_ref sensitivity ablation ---
    print("  [Supp B] Running N_ref & label-free B_unlab ablation...", flush=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    supp_b, supp_b_cache = run_nref_and_unlabeled_b_ablation(
        model, obs_layers, act_layers, ckpt_bn, x_ref, m_ref, src_ref_rows, gts_ref,
        classes, target_tcal32_map, device, batch_size=batch_size,
    )

    # --- Supp A (TP/FP), Supp C (Tent-N64, SAR-N64), Supp D (Simple Drift/Conf Gate Stats) ---
    src_stats_ref = supp_b_cache["src_stats_full"]
    tgt_state_cache = supp_b_cache["tgt_state_cache"]
    W_fisher = P._fisher_weights(src_stats_ref, obs_layers, "fisher")

    supp_targets: dict[str, Any] = {}
    with ProcessPoolExecutor(
        max_workers=min(max(1, coco_workers), 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        _restore_bn_full(model, full_bn_snap)
        dt_src_base = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_base_ap = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_src_base)).result()
        src_tp_fp = ECF.compute_tp_fp_from_compact_dets(dt_src_base, src_eval_gts, src_id_map, classes)

        # Source baseline mean confidence for Conf-Gate
        src_dets_sample = infer_dets_list_adapter(model, family, x_ref[:32], R=R, nc=nc, device=device, conf=0.10, batch_size=batch_size)
        src_scores = [float(s) for arr in src_dets_sample for s in arr[:, 4]]
        src_mean_conf = float(np.mean(src_scores)) if src_scores else 0.0

        for tspec, x_tcal_32, x_tcal_64, tgt_rows, t_imgs, t_gts, vkey, t_id_map in prepared:
            tname = tspec["name"]
            if tspec.get("synthetic_scale") is not None:
                tgt_ds = ScaledContentViewDataset(src_eval_ds, float(tspec["synthetic_scale"]), *_cbox())
            elif tspec.get("stress_mode") is not None:
                tgt_ds = E5.CompoundStressViewDataset(src_eval_ds, _cbox(), tspec["stress_mode"], base_seed=20261299, workers=8)
            else:
                tgt_ds = CachedTensorViewDataset(tgt_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_pack = {
                "loader": DataLoader(tgt_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": tgt_ds,
            }
            _restore_bn_full(model, full_bn_snap)
            dt_tbase = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
            _, tgt_base_ap = coco_pool.submit(P._eval_compact_worker, ("tgt_base", vkey, dt_tbase)).result()
            base_pc = tgt_base_ap["per_class_ap50_95_pct"]

            # Supp D: Simple heuristic gate observables (reuses frozen-model target stats from Supp B)
            t_state = tgt_state_cache[tname]
            d_ckpt = {ln: t_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
            early_fisher_drift = math.sqrt(sum(float(np.sum((W_fisher[ln] * d_ckpt[ln]) ** 2)) for ln in act_layers))
            tgt_dets_s = infer_dets_list_adapter(model, family, x_tcal_32, R=R, nc=nc, device=device, conf=0.10, batch_size=batch_size)
            tgt_scores = [float(s) for arr in tgt_dets_s for s in arr[:, 4]]
            tgt_mean_conf = float(np.mean(tgt_scores)) if tgt_scores else 0.0
            simple_gate_obs = {
                "early_bn_fisher_drift": round(early_fisher_drift, 4),
                "src_mean_conf_010": round(src_mean_conf, 4),
                "tgt_mean_conf_010": round(tgt_mean_conf, 4),
                "conf_drop": round(src_mean_conf - tgt_mean_conf, 4),
            }

            # Supp A: Exact TP/FP decomposition directly from compact dt_arr (0 extra GPU pass for keep; only run stdbn/dua for yolo11n which skips eval_pofa)
            do_tp_fp = tname in ("venue_exploratory", "venue_high", "venue_low", "venue_night", "id_test_synth_dark_055")
            tp_fp_block = None
            if do_tp_fp:
                tp_base = ECF.compute_tp_fp_from_compact_dets(dt_tbase, tgt_pack["gts"], t_id_map, classes)
                tp_fp_block = {"keep": tp_base}
                if family in ("yolo11n", "yolov8n"):
                    t64_stats = exact_stats_multi_layer_single_pass(model, x_tcal_64, device, obs_layers, batch_size=batch_size)
                    t64_state = P._stats_to_state(t64_stats, obs_layers)
                    d64 = {ln: t64_state[ln] - ckpt_bn[ln][2] for ln in act_layers}
                    P._apply_state_delta(model, ckpt_bn, d64)
                    dt_stdbn = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                    tp_fp_block["m1_m2_std_bn_n64"] = ECF.compute_tp_fp_from_compact_dets(dt_stdbn, tgt_pack["gts"], t_id_map, classes)
                    _restore_bn_full(model, full_bn_snap)
                    DUA.adapt_dua_one_shot(model, x_tcal_64, device, dua_batch_size=4)
                    dt_dua = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                    tp_fp_block["dua_n64"] = ECF.compute_tp_fp_from_compact_dets(dt_dua, tgt_pack["gts"], t_id_map, classes)
                    _restore_bn_full(model, full_bn_snap)

            # Supp C (Tent-N64 & SAR-N64) + Supp E (MixNorm All-BN & Layer-Depth):
            # Submit all 12 COCOeval futures asynchronously so CPU COCO workers overlap GPU inference (~5x faster on BDD100K).
            tta_futs: dict[str, tuple[dict[str, Any], Any, Any]] = {}
            for mname in ("tent", "sar"):
                _restore_bn_full(model, full_bn_snap)
                meta_tta = adapt_tent_or_sar_one_shot(model, family, nc, x_tcal_64, device, method=mname, batch_size=4)
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                _restore_bn_full(model, full_bn_snap)
                tta_futs[f"{mname}_n64"] = (
                    meta_tta,
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_s", "src", dt_s)),
                )

            all_bn_names = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
            mid_i = len(all_bn_names) // 2
            late_i = max(0, int(len(all_bn_names) * 0.85) - 1)
            depth_specs = [
                ("mixnorm_allbn_a025", all_bn_names, 0.25),
                ("adabn_allbn_a100", all_bn_names, 1.00),
                ("mid2_bn_a025", all_bn_names[mid_i:mid_i + 2], 0.25),
                ("late2_bn_a025", all_bn_names[late_i:late_i + 2], 0.25),
            ]
            # Collect exact frozen-model all-BN stats ONCE per target on x_tcal_64 (reused across all 4 depth/mixnorm specs!)
            _restore_bn_full(model, full_bn_snap)
            all_bn_stats_64 = exact_stats_multi_layer_single_pass(
                model, x_tcal_64, device, all_bn_names, batch_size=min(batch_size, 32)
            ) if all_bn_names else {}
            depth_futs: dict[str, tuple[list[str], float, str, Any, Any]] = {}
            for dname, lnames, alpha_val in depth_specs:
                if not lnames:
                    continue
                _restore_bn_full(model, full_bn_snap)
                adapt_bn_subset_alpha(
                    model, lnames, x_tcal_64, alpha=alpha_val, device=device,
                    batch_size=batch_size, precomputed_stats=all_bn_stats_64,
                )
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                _restore_bn_full(model, full_bn_snap)
                depth_futs[dname] = (
                    lnames,
                    alpha_val,
                    "simultaneous_frozen_snapshot",
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{dname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{dname}_s", "src", dt_s)),
                )
            # Fair sequential/online All-BN comparators (upstream updates propagate to downstream layers)
            for sname, alpha_val in (("seq_mixnorm_allbn_a025", 0.25), ("seq_adabn_allbn_a100", 1.00)):
                if not all_bn_names:
                    continue
                adapt_bn_sequential_online(model, full_bn_snap, x_tcal_64, alpha=alpha_val, device=device, batch_size=min(batch_size, 16))
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                _restore_bn_full(model, full_bn_snap)
                depth_futs[sname] = (
                    all_bn_names,
                    alpha_val,
                    "sequential_online_propagation",
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{sname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{sname}_s", "src", dt_s)),
                )

            grad_tta = {}
            for kname, (meta_tta, ft, fs) in tta_futs.items():
                _, mt = ft.result()
                _, ms = fs.result()
                grad_tta[kname] = {
                    **meta_tta,
                    "d_tgt_pp": round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4),
                    "d_src_pp": round(ms["primary_ap"] - src_base_ap["primary_ap"], 4),
                    "worst_cls_delta_pp": E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name),
                    "target": mt, "source": ms,
                }

            depth_ablation = {}
            for dname, (lnames, alpha_val, proto_tag, ft, fs) in depth_futs.items():
                _, mt = ft.result()
                _, ms = fs.result()
                depth_ablation[dname] = {
                    "layers": lnames if len(lnames) <= 4 else f"all_{len(lnames)}_bn",
                    "alpha": alpha_val,
                    "protocol": proto_tag,
                    "d_tgt_pp": round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4),
                    "d_src_pp": round(ms["primary_ap"] - src_base_ap["primary_ap"], 4),
                    "worst_cls_delta_pp": E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name),
                    "target": mt, "source": ms,
                }

            supp_targets[tname] = {
                "target_base_ap": tgt_base_ap["primary_ap"],
                "source_base_ap": src_base_ap["primary_ap"],
                "simple_gate_obs": simple_gate_obs,
                "tp_fp_decomposition": tp_fp_block,
                "grad_tta": grad_tta,
                "depth_and_mixnorm": depth_ablation,
            }
            tn = grad_tta["tent_n64"]
            sr = grad_tta["sar_n64"]
            mn = depth_ablation["mixnorm_allbn_a025"]
            print(
                f"  [{tname:24s}] Tent64=({tn['d_tgt_pp']:+5.2f}/{tn['d_src_pp']:+5.2f}) | "
                f"SAR64=({sr['d_tgt_pp']:+5.2f}/{sr['d_src_pp']:+5.2f}) | "
                f"MixNorm25=({mn['d_tgt_pp']:+5.2f}/{mn['d_src_pp']:+5.2f}) | "
                f"drift={simple_gate_obs['early_bn_fisher_drift']:.1f} conf_drop={simple_gate_obs['conf_drop']:+.3f}",
                flush=True,
            )
            del tgt_pack, tgt_ds
            gc.collect()

    _restore_bn_full(model, full_bn_snap)
    del model, src_eval_ds, src_eval_pack, prepared, ds_ref, x_ref, ds_ho
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "family": family,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "source_tp_fp": src_tp_fp,
        "supp_b_nref_unlabeled_b": supp_b,
        "targets": supp_targets,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=list(ECF.DATASET_SUITES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--coco_workers", type=int, default=8)
    ap.add_argument("--protocol_seed", type=int, default=20261218)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_supplements_for_ckpt(
        ckpt_path=args.ckpt,
        dataset_name=args.dataset,
        protocol_seed=args.protocol_seed,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        coco_workers=args.coco_workers,
        device=device,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[SAVED SUPPLEMENTS] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
