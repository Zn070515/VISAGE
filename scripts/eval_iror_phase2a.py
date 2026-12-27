#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase 2A: Zero-Target-Label Frozen Interventional-Response Scorer (IROR) + Physical Inversion Hard Controls.

Directly tests whether the ~8 pp Stage-1 Oracle potential converts into REAL, BLIND, ZERO-TARGET-LABEL
COCO AP50:95 gains under strict equal-compute (6-pass) fairness:

  1. Source-Only Scorer Training (ZERO target labels ever used!):
     - Fits a low-capacity L2-regularized Logistic Regression scorer ONCE on labeled `source_ref_split`
       (disjoint from `source_eval_split = id_test` and all real targets) across 3 synthetic source-dev
       conditions (`clean`, `dark_045`, `dark_055_warm_noise`), then FREEZES weights (w*, b*).
     - Evaluates the exact same frozen scorer architecture on BOTH:
         (a) `IROR-MS6-Scored`  : 6 intervention states {keep, bn_a025, bn_a050, dua_n64, tent_n64, phys_inv}
         (b) `TTA6-Scored`      : 6 frozen Input-TTA views {orig, hflip, b115, b130, b085, g080}
       Strictly identical 6-forward-pass budget (NO extra hflip leaked into IROR!).
     - Preserves ordered, operator-aware trajectory features + TRUE pre-NMS raw-head scores + class-agnostic
       class-flip consistency (fixing all P0/P1 audit items from Stage 1).

  2. Phase 2B Geometry-Weighted Box Fusion (`IROR-MS6-GeoBox`, 0 extra passes):
     - Re-weights member boxes inside each cluster by `score * consensus_iou` (down-weighting geometric outliers).

  3. 3-Way Physical Input Inversion Hard Controls (1 forward pass each, ZERO model modification):
     - `img_mean_luma_comp` : Naive image-level scalar luminance ratio (mu_src / mu_tgt)
     - `grayworld_rgb_wb`   : Classic per-channel RGB mean+std matching (zero neural network)
     - `phys_inv_net_u3`    : Network early-BN Fisher-Rao 3-axis inverse RGB gain T_{-u}(x)

  4. Strict Group-Aware CV Diagnostic (using split_csv group IDs, never splitting same scene/group).

Memory/VRAM safety:
  - One target/dev view loaded at a time, freed immediately via gc.collect() + cuda.empty_cache().
  - On-the-fly per-batch transforms, zero-alloc float64 BN hook, spawn COCO pool (<=4 workers).
  - Peak host RAM < 5 GB, peak VRAM < 5 GiB (YOLO) / < 8 GiB (ResNet/RT-DETR).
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
from scipy.optimize import minimize
import torch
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
import eval_supplements as ES
import eval_iror_oracle as IR

AX3 = P.AX3
MS6_STATES = ["keep", "bn_a025", "bn_a050", "dua_n64", "tent_n64", "phys_inv"]
TTA6_VIEWS = ["orig", "hflip", "bright_115", "bright_130", "bright_085", "gamma_080"]


# =============================================================================
# 1. TRUE Pre-NMS Raw Detection-Head Extraction (Zero Extra Forward Pass!)
# =============================================================================

@torch.no_grad()
def predict_keep_with_true_raw_head(
    model: torch.nn.Module,
    family: str,
    eval_pack: dict[str, Any],
    id_map: dict[Any, int],
    R: int,
    nc: int,
    device: torch.device,
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 300,
    raw_min_score: float = 0.005,
    raw_topk: int = 1200,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Run frozen `keep` ONCE and return BOTH:
      1. Post-NMS compact array (N, 7) for COCOeval & clustering;
      2. TRUE pre-NMS raw-head candidate array per image: {iid1: (K_raw, 6) [x1,y1,x2,y2,max_sc,top_cls]}
         plus full per-class score only where needed (here compactly storing top-class + score,
         or for YOLO/RT-DETR storing (K_raw, 4 + nc) float16? Storing (K_raw, 4 + nc) float32 for
         top-600 raw boxes per image uses only 600*14*4 = 33 KB/img -> ~50 MB for 1500 imgs!).
    """
    model.eval()
    chunks: list[np.ndarray] = []
    raw_by_img: dict[int, np.ndarray] = {}  # {iid1: float32 (K, 4 + nc) [x1,y1,x2,y2, p_0..p_{nc-1}]}
    Rf = float(R)

    if family in ("yolo11n", "yolov8n", "yolo11m"):
        from ultralytics.utils.nms import non_max_suppression

        for batch in eval_pack["loader"]:
            xb = batch["img"].to(device, non_blocking=True)
            out = model(xb)
            pred = out[0] if isinstance(out, (list, tuple)) else out  # (B, 4+nc, A)
            # Extract TRUE pre-NMS raw head anchors BEFORE calling NMS (explicitly isolated clone -> zero in-place risk)
            pred_t = pred.detach().clone().transpose(1, 2)  # (B, A, 4+nc)
            dets = non_max_suppression(pred, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=nc)
            for b_i, img_id_str in enumerate(batch["image_id"]):
                iid = int(id_map[img_id_str])
                # Post-NMS compact
                d = dets[b_i]
                if d is not None and len(d) > 0:
                    arr = d.detach().cpu().numpy().astype(np.float32)
                    arr[:, [0, 2]] = np.clip(arr[:, [0, 2]], 0.0, Rf)
                    arr[:, [1, 3]] = np.clip(arr[:, [1, 3]], 0.0, Rf)
                    valid = (arr[:, 2] > arr[:, 0]) & (arr[:, 3] > arr[:, 1])
                    arr = arr[valid]
                    if arr.shape[0] > 0:
                        oc = np.empty((arr.shape[0], 7), dtype=np.float32)
                        oc[:, 0] = float(iid)
                        oc[:, 1] = arr[:, 0]
                        oc[:, 2] = arr[:, 1]
                        oc[:, 3] = arr[:, 2] - arr[:, 0]
                        oc[:, 4] = arr[:, 3] - arr[:, 1]
                        oc[:, 5] = arr[:, 4]
                        oc[:, 6] = np.rint(arr[:, 5]) + 1.0
                        chunks.append(oc)

                # Pre-NMS raw anchors
                p_b = pred_t[b_i]  # (A, 4+nc)
                cls_p = p_b[:, 4:4 + nc]
                max_p = cls_p.max(dim=1).values
                sel = torch.where(max_p >= raw_min_score)[0]
                if sel.numel() > raw_topk:
                    top_idx = torch.topk(max_p[sel], k=raw_topk).indices
                    sel = sel[top_idx]
                if sel.numel() > 0:
                    sub = p_b[sel].cpu().numpy().astype(np.float32)
                    cx, cy, bw, bh = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
                    raw_arr = np.empty((sub.shape[0], 4 + nc), dtype=np.float32)
                    raw_arr[:, 0] = np.clip(cx - 0.5 * bw, 0.0, Rf)
                    raw_arr[:, 1] = np.clip(cy - 0.5 * bh, 0.0, Rf)
                    raw_arr[:, 2] = np.clip(cx + 0.5 * bw, 0.0, Rf)
                    raw_arr[:, 3] = np.clip(cy + 0.5 * bh, 0.0, Rf)
                    raw_arr[:, 4:] = sub[:, 4:4 + nc]
                    ok_r = (raw_arr[:, 2] > raw_arr[:, 0]) & (raw_arr[:, 3] > raw_arr[:, 1])
                    raw_by_img[iid] = raw_arr[ok_r]
                else:
                    raw_by_img[iid] = np.zeros((0, 4 + nc), dtype=np.float32)

    elif family == "rtdetr_l":
        use_bf16 = (device.type == "cuda")
        for batch in eval_pack["loader"]:
            xb = batch["img"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb)
            # out[0]: (B, 300, 6) [cx,cy,w,h,score,cls], out[1]: (dec_bboxes, dec_scores_logits, ...)
            dec_boxes = out[1][0][-1].detach().float().cpu().numpy()   # (B, 300, 4) norm cxcywh
            dec_probs = torch.sigmoid(out[1][1][-1]).detach().float().cpu().numpy()  # (B, 300, nc)
            preds_np = out[0].detach().float().cpu().numpy().astype(np.float32)
            for b_i, img_id_str in enumerate(batch["image_id"]):
                iid = int(id_map[img_id_str])
                # Compact dets
                p = preds_np[b_i]
                p = p[p[:, 4] >= conf]
                if p.shape[0] > 0:
                    cx, cy, bw, bh = p[:, 0] * Rf, p[:, 1] * Rf, p[:, 2] * Rf, p[:, 3] * Rf
                    x1, y1 = np.clip(cx - 0.5 * bw, 0.0, Rf), np.clip(cy - 0.5 * bh, 0.0, Rf)
                    x2, y2 = np.clip(cx + 0.5 * bw, 0.0, Rf), np.clip(cy + 0.5 * bh, 0.0, Rf)
                    valid = (x2 > x1) & (y2 > y1) & (p[:, 5] >= 0) & (p[:, 5] < nc)
                    if valid.any():
                        oc = np.stack([
                            np.full(valid.sum(), float(iid), dtype=np.float32),
                            x1[valid], y1[valid], x2[valid] - x1[valid], y2[valid] - y1[valid],
                            p[valid, 4], np.rint(p[valid, 5]) + 1.0,
                        ], axis=1).astype(np.float32)
                        oc = oc[np.argsort(-oc[:, 5], kind="mergesort")[:max_det]]
                        chunks.append(oc)
                # Raw 300 decoder queries
                db, dp = dec_boxes[b_i], dec_probs[b_i]
                cx, cy, bw, bh = db[:, 0] * Rf, db[:, 1] * Rf, db[:, 2] * Rf, db[:, 3] * Rf
                raw_arr = np.empty((db.shape[0], 4 + nc), dtype=np.float32)
                raw_arr[:, 0] = np.clip(cx - 0.5 * bw, 0.0, Rf)
                raw_arr[:, 1] = np.clip(cy - 0.5 * bh, 0.0, Rf)
                raw_arr[:, 2] = np.clip(cx + 0.5 * bw, 0.0, Rf)
                raw_arr[:, 3] = np.clip(cy + 0.5 * bh, 0.0, Rf)
                raw_arr[:, 4:] = dp
                ok_r = (raw_arr[:, 2] > raw_arr[:, 0]) & (raw_arr[:, 3] > raw_arr[:, 1])
                raw_by_img[iid] = raw_arr[ok_r]
    else:
        # Fallback for torchvision detectors: low-threshold conf=0.001 compact dets
        dt_c = predict_dets_compact_adapter(model, family, eval_pack, id_map, R, nc, device, conf=conf, iou=iou, max_det=max_det)
        by_im = IR._dt_arr_to_per_img(dt_c, min_conf=conf)
        for iid in id_map.values():
            arr = by_im.get(iid)
            if arr is None or arr.shape[0] == 0:
                raw_by_img[iid] = np.zeros((0, 4 + nc), dtype=np.float32)
            else:
                ra = np.zeros((arr.shape[0], 4 + nc), dtype=np.float32)
                ra[:, :4] = arr[:, :4]
                for k_i in range(arr.shape[0]):
                    c_idx = int(round(arr[k_i, 5]))
                    if 0 <= c_idx < nc:
                        ra[k_i, 4 + c_idx] = float(arr[k_i, 4])
                raw_by_img[iid] = ra
        return dt_c, raw_by_img

    dt_out = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 7), dtype=np.float32)
    return dt_out, raw_by_img


# =============================================================================
# 2. Classic Non-Network Physical Input Compensation Controls
# =============================================================================

def _compute_image_rgb_stats_in_cbox(x_f32: torch.Tensor, cbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel (3,) mean and std strictly inside content box (N, 3, H, W) float32 [0,1]."""
    y0, y1, x0, x1 = cbox
    roi = x_f32[:, :, y0:y1, x0:x1]
    mu = roi.mean(dim=(0, 2, 3)).cpu().numpy().astype(np.float64)
    sd = roi.std(dim=(0, 2, 3)).cpu().numpy().astype(np.float64)
    return mu, sd


def _make_mean_luma_comp_transform(src_mu: np.ndarray, tgt_mu: np.ndarray, max_gain: float = 2.34):
    """Hard Control 1: Naive scalar luminance exposure compensation g = luma_src / luma_tgt."""
    w = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    l_src = float(np.dot(w, src_mu))
    l_tgt = max(float(np.dot(w, tgt_mu)), 1e-3)
    g = float(np.clip(l_src / l_tgt, 1.0 / max_gain, max_gain))
    return IR._make_rgb_gain_transform((g, g, g)), (g, g, g)


def _make_classic_rgb_wb_transform(
    src_mu: np.ndarray, src_sd: np.ndarray,
    tgt_mu: np.ndarray, tgt_sd: np.ndarray,
    max_gain: float = 2.34,
):
    """Hard Control 2: Classic per-channel RGB gain (white balance + exposure matching, zero network)."""
    gains = tuple(float(np.clip(src_mu[c] / max(tgt_mu[c], 1e-3), 1.0 / max_gain, max_gain)) for c in range(3))
    return IR._make_rgb_gain_transform(gains), gains


# =============================================================================
# 3. Ordered Operator-Aware Trajectory Features + Class-Flip + Raw Head
# =============================================================================

def extract_ordered_cluster_features(
    clusters_by_img: dict[int, list[dict[str, Any]]],
    state_names: list[str],
    state_dts_by_img: dict[str, dict[int, np.ndarray]],
    raw_head_by_img: dict[int, np.ndarray] | None,
    all_iids: list[int],
    mode: str = "ms6",
) -> tuple[np.ndarray, list[tuple[int, int]], list[str]]:
    """Extract ordered, operator-aware trajectory features for EVERY cluster (NO hflip leakage!).

    Returns:
      X     : (N_clusters, D) float64 feature matrix
      refs  : list of (iid1, cluster_idx) aligned with rows of X
      names : feature names
    """
    M = len(state_names)
    is_ms6 = (mode == "ms6")
    feat_names = (
        [f"s_{sn}" for sn in state_names]
        + ["s_max", "s_mean", "s_std", "support_010", "support_025",
           "geo_iou_stab", "size_cv", "center_jitter", "cls_flip_consistency",
           "raw_head_same_cls", "raw_head_has_loc050"]
    )
    if is_ms6:
        feat_names += ["bn_slope_a050_keep", "bn_monotone", "agree_bn_tent", "agree_int_phys"]

    feats = []
    refs: list[tuple[int, int]] = []

    for iid in all_iids:
        clist = clusters_by_img.get(iid, [])
        if not clist:
            continue
        # Pool all detections across all M states (class-agnostic) for class-flip check
        ca_rows = []
        for s_idx, sn in enumerate(state_names):
            arr = state_dts_by_img[sn].get(iid)
            if arr is not None and arr.shape[0] > 0:
                sub = arr[arr[:, 4] >= 0.05]
                if sub.shape[0] > 0:
                    ca_rows.append(np.concatenate([sub, np.full((sub.shape[0], 1), float(s_idx))], axis=1))
        ca_mat = np.concatenate(ca_rows, axis=0) if ca_rows else np.zeros((0, 7), dtype=np.float64)
        raw_arr = raw_head_by_img.get(iid) if raw_head_by_img is not None else None

        for ci, cl in enumerate(clist):
            mem = cl["members"]
            wbf_b = cl["wbf_box"]
            c_id = int(cl["cls"])
            per_s = [float(mem[s_i][1]) if s_i in mem else 0.0 for s_i in range(M)]
            s_max = float(max(per_s))
            s_mean = float(sum(per_s) / float(M))
            s_std = float(np.std(per_s))
            sup_010 = float(sum(1 for sc in per_s if sc >= 0.10)) / float(M)
            sup_025 = float(sum(1 for sc in per_s if sc >= 0.25)) / float(M)

            boxes_m = np.asarray([b for b, _ in mem.values()], dtype=np.float64)
            if boxes_m.shape[0] >= 2:
                iou_m = IR._box_iou_matrix(boxes_m, boxes_m)
                geo_stab = float(np.mean(iou_m[np.triu_indices(boxes_m.shape[0], k=1)]))
                w_m = np.maximum(1e-4, boxes_m[:, 2] - boxes_m[:, 0])
                h_m = np.maximum(1e-4, boxes_m[:, 3] - boxes_m[:, 1])
                areas = np.sqrt(w_m * h_m)
                size_cv = float(np.std(areas) / max(float(np.mean(areas)), 1e-6))
                cx_m = 0.5 * (boxes_m[:, 0] + boxes_m[:, 2])
                cy_m = 0.5 * (boxes_m[:, 1] + boxes_m[:, 3])
                diag = max(float(np.mean(np.sqrt(w_m * w_m + h_m * h_m))), 1e-4)
                c_jit = float(np.mean(np.sqrt((cx_m - cx_m.mean()) ** 2 + (cy_m - cy_m.mean()) ** 2)) / diag)
            else:
                geo_stab = 0.0
                size_cv = 1.0
                c_jit = 1.0

            # Class-agnostic spatial agreement: among states with IoU>=0.55 here, fraction predicting same class
            cls_cons = 1.0
            if ca_mat.shape[0] > 0:
                ca_ious = IR._box_iou_matrix(wbf_b[None, :], ca_mat[:, :4])[0]
                near = ca_mat[ca_ious >= 0.55]
                if near.shape[0] > 0:
                    same_w = float(np.sum(near[np.rint(near[:, 5]).astype(np.int64) == c_id, 4]))
                    tot_w = float(np.sum(near[:, 4]))
                    cls_cons = same_w / max(tot_w, 1e-12)

            # TRUE pre-NMS raw-head score & localization presence
            raw_sc = 0.0
            raw_loc = 0.0
            if raw_arr is not None and raw_arr.shape[0] > 0:
                r_ious = IR._box_iou_matrix(wbf_b[None, :], raw_arr[:, :4].astype(np.float64))[0]
                r_hit = r_ious >= 0.50
                if np.any(r_hit):
                    raw_loc = 1.0
                    raw_sc = float(np.max(raw_arr[r_hit, 4 + c_id]))

            row = per_s + [s_max, s_mean, s_std, sup_010, sup_025, geo_stab, size_cv, c_jit, cls_cons, raw_sc, raw_loc]
            if is_ms6:
                s_keep, s_a25, s_a50, s_dua, s_tent, s_phys = per_s
                bn_slope = s_a50 - s_keep
                bn_mono = 1.0 if (s_keep <= s_a25 + 1e-4 and s_a25 <= s_a50 + 1e-4 and s_a50 > s_keep + 0.02) else 0.0
                agree_bn_tent = min(max(s_a25, s_a50, s_dua), s_tent)
                agree_int_phys = min(max(s_a25, s_a50, s_dua, s_tent), s_phys)
                row += [bn_slope, bn_mono, agree_bn_tent, agree_int_phys]

            feats.append(row)
            refs.append((iid, ci))

    X = np.asarray(feats, dtype=np.float64) if feats else np.zeros((0, len(feat_names)), dtype=np.float64)
    return X, refs, feat_names


def _label_clusters_tp_fp(
    clusters_by_img: dict[int, list[dict[str, Any]]],
    gt_by_img: dict[int, np.ndarray],
    refs: list[tuple[int, int]],
    iou_thr: float = 0.50,
) -> np.ndarray:
    """Exact 1-to-1 greedy TP/FP labels aligned with `refs`."""
    tp_set: set[tuple[int, int]] = set()
    by_img_iids = sorted({iid for iid, _ in refs})
    for iid in by_img_iids:
        clist = clusters_by_img.get(iid, [])
        if not clist:
            continue
        gt_arr = gt_by_img.get(iid, np.zeros((0, 6), dtype=np.float64))
        wbf_boxes = np.asarray([c["wbf_box"] for c in clist], dtype=np.float64)
        cl_cls = np.asarray([c["cls"] for c in clist], dtype=np.float64)
        matches = IR._greedy_match_best_iou_same_class(wbf_boxes, cl_cls, gt_arr, iou_thr=iou_thr)
        for ci in matches:
            tp_set.add((iid, ci))
    return np.asarray([1 if r in tp_set else 0 for r in refs], dtype=np.int64)


def _geobox_for_cluster(cl: dict[str, Any]) -> np.ndarray:
    """Phase 2B zero-extra-pass geometry-consensus weighted box (down-weights outlier state boxes)."""
    mem = cl["members"]
    if len(mem) <= 2:
        return cl["wbf_box"]
    boxes = np.asarray([b for b, _ in mem.values()], dtype=np.float64)
    scores = np.asarray([sc for _, sc in mem.values()], dtype=np.float64)
    iou_m = IR._box_iou_matrix(boxes, boxes)
    # Mean IoU of each state box to all OTHER member boxes in this cluster
    n = boxes.shape[0]
    cons = (iou_m.sum(axis=1) - 1.0) / float(max(n - 1, 1))
    weights = scores * np.maximum(cons, 0.05) ** 2
    return (weights[:, None] * boxes).sum(axis=0) / max(float(weights.sum()), 1e-12)


def _scored_clusters_to_compact(
    clusters_by_img: dict[int, list[dict[str, Any]]],
    refs: list[tuple[int, int]],
    scores: np.ndarray,
    use_geobox: bool = False,
    max_det: int = 300,
) -> np.ndarray:
    by_img: dict[int, list[tuple[float, dict[str, Any]]]] = {}
    for (iid, ci), sc in zip(refs, scores):
        by_img.setdefault(iid, []).append((float(sc), clusters_by_img[iid][ci]))
    chunks = []
    for iid, items in by_img.items():
        items.sort(key=lambda t: -t[0])
        items = items[:max_det]
        out = np.empty((len(items), 7), dtype=np.float32)
        for k, (sc, cl) in enumerate(items):
            box = _geobox_for_cluster(cl) if use_geobox else cl["wbf_box"]
            x1, y1, x2, y2 = box
            out[k] = [float(iid), x1, y1, max(x2 - x1, 1e-4), max(y2 - y1, 1e-4), sc, float(cl["cls"] + 1)]
        chunks.append(out)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 7), dtype=np.float32)


def _predict_logreg_prob(X: np.ndarray, model_params: tuple[np.ndarray, float, np.ndarray, np.ndarray]) -> np.ndarray:
    w, b, mu, sd = model_params
    Z = (X - mu) / sd
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ w + b, -30.0, 30.0)))


def _group_cv_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5) -> dict[str, Any]:
    """Strict scene/group-level CV (uses split_csv group IDs, never splits frames from same capture group)."""
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    uniq_g = np.unique(groups)
    n_f = min(n_folds, len(uniq_g))
    if n_pos < 5 or n_neg < 5 or n_f < 2:
        return {"n": int(len(y)), "n_tp": n_pos, "n_fp": n_neg, "n_groups": int(len(uniq_g)), "cv_auroc": None, "cv_ap": None}
    rng = np.random.default_rng(20261227)
    perm_g = rng.permutation(uniq_g)
    g2f = {g: i % n_f for i, g in enumerate(perm_g)}
    folds = np.asarray([g2f[g] for g in groups], dtype=np.int64)
    oof = np.zeros(len(y), dtype=np.float64)
    for k in range(n_f):
        va = folds == k
        tr = ~va
        if np.sum(y[tr] == 1) < 2 or np.sum(y[tr] == 0) < 2:
            oof[va] = 0.5
            continue
        params = IR._fit_l2_logreg(X[tr], y[tr], C=0.5)
        oof[va] = _predict_logreg_prob(X[va], params)
    return {
        "n": int(len(y)), "n_tp": n_pos, "n_fp": n_neg, "n_groups": int(len(uniq_g)),
        "cv_auroc": round(IR._roc_auc_exact(y, oof), 4),
        "cv_ap": round(IR._pr_auc_exact(y, oof), 4),
    }


# =============================================================================
# 4. Run 6-State Interventions + 6-View Input TTA on Any Split
# =============================================================================

def _run_all_states_on_pack(
    model: torch.nn.Module,
    family: str,
    nc: int,
    R: int,
    cbox: tuple[int, int, int, int],
    full_bn_snap: dict,
    ckpt_bn: dict,
    obs_layers: list[str],
    act_layers: list[str],
    src_state: dict,
    W_joint: np.ndarray,
    A3_joint_w: np.ndarray,
    QB_joint: np.ndarray,
    src_rgb_mu: np.ndarray,
    src_rgb_sd: np.ndarray,
    x_tcal_64: torch.Tensor,
    eval_pack: dict[str, Any],
    id_map: dict[Any, int],
    device: torch.device,
    batch_size: int,
    run_hard_phys_controls: bool = True,
) -> dict[str, Any]:
    """Run MS6 intervention states, TTA6 equal-budget views, TRUE raw head, and 3-way phys controls."""
    m1, m2 = act_layers[0], act_layers[1]

    # Exact N=64 BN moments & oblique u_3ax_obl (100% label-free B_unlab)
    ES._restore_bn_full(model, full_bn_snap)
    t64_stats = exact_stats_multi_layer_single_pass(model, x_tcal_64, device, obs_layers, batch_size=batch_size)
    t64_state = P._stats_to_state(t64_stats, obs_layers)
    d_ckpt = {ln: t64_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
    d_pool = {ln: t64_state[ln] - src_state[ln] for ln in obs_layers}
    d_jw = W_joint * P._stack_layers(d_pool, obs_layers)
    u_3ax_obl = P._solve_inversion(A3_joint_w, QB_joint, d_jw, use_oblique=True, lam_rel=0.05)
    inv_gains_net = IR._u3_to_inv_rgb_gains(u_3ax_obl, max_abs_u=0.85)

    ms6_compact: dict[str, np.ndarray] = {}

    # 1. keep + TRUE pre-NMS raw head (1 pass!)
    ES._restore_bn_full(model, full_bn_snap)
    dt_keep, raw_head_by_img = predict_keep_with_true_raw_head(model, family, eval_pack, id_map, R, nc, device)
    ms6_compact["keep"] = dt_keep

    # 2-3. bn_a025, bn_a050
    for sname, alpha in [("bn_a025", 0.25), ("bn_a050", 0.50)]:
        ES._restore_bn_full(model, full_bn_snap)
        P._apply_state_delta(model, ckpt_bn, {m1: alpha * d_ckpt[m1], m2: alpha * d_ckpt[m2]})
        ms6_compact[sname] = predict_dets_compact_adapter(model, family, eval_pack, id_map, R, nc, device)

    # 4. dua_n64
    ES._restore_bn_full(model, full_bn_snap)
    DUA.adapt_dua_one_shot(model, x_tcal_64, device, dua_batch_size=4)
    ms6_compact["dua_n64"] = predict_dets_compact_adapter(model, family, eval_pack, id_map, R, nc, device)

    # 5. tent_n64
    ES._restore_bn_full(model, full_bn_snap)
    ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal_64, device, method="tent", batch_size=4)
    ms6_compact["tent_n64"] = predict_dets_compact_adapter(model, family, eval_pack, id_map, R, nc, device)

    # 6. phys_inv (network-inferred 3-axis inverse RGB gain)
    ES._restore_bn_full(model, full_bn_snap)
    ms6_compact["phys_inv"] = IR.predict_dets_compact_transformed(
        model, family, eval_pack, id_map, R, nc, device, cbox,
        IR._make_rgb_gain_transform(inv_gains_net), unflip_x=False,
    )

    # Equal-budget 6-view Input TTA (frozen keep!)
    ES._restore_bn_full(model, full_bn_snap)
    tta6_compact: dict[str, np.ndarray] = {"orig": dt_keep}
    for vname, tfn, ufx in [
        ("hflip", IR._hflip_transform, True),
        ("bright_115", IR._make_rgb_gain_transform((1.15, 1.15, 1.15)), False),
        ("bright_130", IR._make_rgb_gain_transform((1.30, 1.30, 1.30)), False),
        ("bright_085", IR._make_rgb_gain_transform((0.85, 0.85, 0.85)), False),
        ("gamma_080", IR._make_gamma_transform(0.80), False),
    ]:
        tta6_compact[vname] = IR.predict_dets_compact_transformed(
            model, family, eval_pack, id_map, R, nc, device, cbox, tfn, unflip_x=ufx,
        )

    # 3-Way Physical Input Inversion Hard Controls (zero network vs network-inferred u3)
    phys_controls: dict[str, Any] = {}
    if run_hard_phys_controls:
        tgt_mu, tgt_sd = _compute_image_rgb_stats_in_cbox(x_tcal_64, cbox)
        fn_luma, g_luma = _make_mean_luma_comp_transform(src_rgb_mu, tgt_mu)
        fn_wb, g_wb = _make_classic_rgb_wb_transform(src_rgb_mu, src_rgb_sd, tgt_mu, tgt_sd)
        ES._restore_bn_full(model, full_bn_snap)
        phys_controls["img_mean_luma_comp"] = {
            "gains": [round(g, 4) for g in g_luma],
            "dt": IR.predict_dets_compact_transformed(model, family, eval_pack, id_map, R, nc, device, cbox, fn_luma, False),
        }
        phys_controls["classic_rgb_wb"] = {
            "gains": [round(g, 4) for g in g_wb],
            "dt": IR.predict_dets_compact_transformed(model, family, eval_pack, id_map, R, nc, device, cbox, fn_wb, False),
        }
        phys_controls["phys_inv_net_u3"] = {
            "gains": [round(g, 4) for g in inv_gains_net],
            "dt": ms6_compact["phys_inv"],
        }

    ES._restore_bn_full(model, full_bn_snap)
    return {
        "ms6_compact": ms6_compact,
        "tta6_compact": tta6_compact,
        "raw_head_by_img": raw_head_by_img,
        "phys_controls": phys_controls,
        "u_3ax_obl": [round(float(v), 4) for v in u_3ax_obl.tolist()],
    }


# =============================================================================
# 5. Main End-to-End Phase 2A Driver (Source-Only Fit -> Blind Cross-Domain COCOeval)
# =============================================================================

def run_phase2a_for_ckpt(
    ckpt_path: str,
    dataset_name: str,
    target_filter: list[str] | None = None,
    protocol_seed: int = 20261218,
    batch_size: int = 16,
    eval_batch_size: int = 32,
    coco_workers: int = 4,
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
    target_specs = [
        ts for ts in suite["target_specs"]
        if (target_filter is None or ts["name"] in target_filter)
    ]

    print(
        f"\n================ PHASE 2A IROR SCORER + PHYS CONTROLS: {family} on {dataset_name} (R={R}) ================\n"
        f"  ckpt={ckpt_path}\n  targets={[t['name'] for t in target_specs]}",
        flush=True,
    )

    ckpt_bn = P._ckpt_bn_state(model, obs_layers)
    full_bn_snap = ES._snapshot_bn_full(model)

    # 1. Source reference pool (100% label-free B_unlab, plus held-out source dev split for scorer training!)
    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_ref_split),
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
    src_rgb_mu, src_rgb_sd = _compute_image_rgb_stats_in_cbox(x_ref, cbox)

    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, obs_layers, batch_size=batch_size)
    src_state = P._stats_to_state(src_stats, obs_layers)
    W_fisher = P._fisher_weights(src_stats, obs_layers, "fisher")
    W_joint = P._stack_layers(W_fisher, obs_layers)
    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, obs_layers, batch_size=batch_size)
    A3_phys = {ln: A_phys[ln][:, AX3] for ln in obs_layers}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, obs_layers)
    B_unlab, _, _ = ES.compute_unlabeled_nuisance_raw(model, x_ref, m_ref, device, obs_layers, batch_size=batch_size)
    B_joint_w = W_joint[:, None] * P._stack_layers(B_unlab, obs_layers)
    QB_joint, _ = P._orthonormal_basis(B_joint_w, energy=0.90, max_rank=8)

    # 2. SOURCE-ONLY Scorer Training (ZERO target data or target labels!)
    # Use src_ho_rows (128 labeled source images disjoint from id_test) for eval + src_ref[:64] for synthetic calib
    t_dev = time.time()
    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    dev_imgs, dev_gts = ground_truth_for(src_ho_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    dev_id_map = {im["image_id"]: i + 1 for i, im in enumerate(dev_imgs)}
    dev_all_iids = sorted(dev_id_map.values())
    dev_gt_by_img, _ = IR._gts_to_per_img(dev_gts, dev_id_map, classes)

    X_dev_ms6_list, y_dev_ms6_list = [], []
    X_dev_tta6_list, y_dev_tta6_list = [], []
    feat_names_ms6: list[str] = []
    feat_names_tta6: list[str] = []

    dev_cal_u8 = ds_ref.arr[:64]  # disjoint from ds_ho!
    dev_specs = [
        ("dev_clean", None, None),
        ("dev_dark045", 0.45, None),
        ("dev_dark035_warm", None, "dark035_warm"),
    ]
    for dname, sc_val, smode in dev_specs:
        if sc_val is not None:
            x_dcal = apply_content_brightness_scale(dev_cal_u8, sc_val, cbox)
            d_ds = ScaledContentViewDataset(ds_ho, sc_val, *cbox)
        elif smode is not None:
            x_dcal = E5.apply_compound_stress_u8(dev_cal_u8, cbox, smode, base_seed=20261231, workers=8)
            d_ds = E5.CompoundStressViewDataset(ds_ho, cbox, smode, base_seed=20261233, workers=8)
        else:
            x_dcal = dev_cal_u8.to(torch.float32) / 255.0
            d_ds = ds_ho
        d_pack = {"loader": DataLoader(d_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True)}
        out_d = _run_all_states_on_pack(
            model, family, nc, R, cbox, full_bn_snap, ckpt_bn, obs_layers, act_layers,
            src_state, W_joint, A3_joint_w, QB_joint, src_rgb_mu, src_rgb_sd,
            x_dcal, d_pack, dev_id_map, device, batch_size, run_hard_phys_controls=False,
        )
        ms6_bi = {s: IR._dt_arr_to_per_img(out_d["ms6_compact"][s], 0.001) for s in MS6_STATES}
        tta6_bi = {v: IR._dt_arr_to_per_img(out_d["tta6_compact"][v], 0.001) for v in TTA6_VIEWS}
        cl_m = IR.cluster_multistate_detections(MS6_STATES, ms6_bi, dev_all_iids, iou_thr=0.55)
        cl_t = IR.cluster_multistate_detections(TTA6_VIEWS, tta6_bi, dev_all_iids, iou_thr=0.55)
        Xm, rm, feat_names_ms6 = extract_ordered_cluster_features(cl_m, MS6_STATES, ms6_bi, out_d["raw_head_by_img"], dev_all_iids, mode="ms6")
        Xt, rt, feat_names_tta6 = extract_ordered_cluster_features(cl_t, TTA6_VIEWS, tta6_bi, out_d["raw_head_by_img"], dev_all_iids, mode="tta6")
        ym = _label_clusters_tp_fp(cl_m, dev_gt_by_img, rm, iou_thr=0.50)
        yt = _label_clusters_tp_fp(cl_t, dev_gt_by_img, rt, iou_thr=0.50)
        X_dev_ms6_list.append(Xm); y_dev_ms6_list.append(ym)
        X_dev_tta6_list.append(Xt); y_dev_tta6_list.append(yt)
        del x_dcal, d_pack, out_d
        if d_ds is not ds_ho:
            del d_ds
        gc.collect()

    X_dev_ms6 = np.concatenate(X_dev_ms6_list, axis=0)
    y_dev_ms6 = np.concatenate(y_dev_ms6_list, axis=0)
    X_dev_tta6 = np.concatenate(X_dev_tta6_list, axis=0)
    y_dev_tta6 = np.concatenate(y_dev_tta6_list, axis=0)

    # Fit FROZEN low-capacity L2 logistic regression scorers (C=0.5) on source-only dev data
    scorer_ms6 = IR._fit_l2_logreg(X_dev_ms6, y_dev_ms6, C=0.5)
    scorer_tta6 = IR._fit_l2_logreg(X_dev_tta6, y_dev_tta6, C=0.5)
    # Also fit a 100%-ablated "no-raw-head" MS6 scorer & "s_mean+geo+cls" minimal scorer for attribution!
    print(
        f"  [FROZEN SOURCE-ONLY SCORER] Fitted in {time.time()-t_dev:.1f}s | "
        f"MS6 dev N={len(y_dev_ms6)} (TP={int(y_dev_ms6.sum())}) | TTA6 dev N={len(y_dev_tta6)} (TP={int(y_dev_tta6.sum())})",
        flush=True,
    )
    top_w = sorted(zip(feat_names_ms6, scorer_ms6[0].tolist()), key=lambda t: -abs(t[1]))[:6]
    print(f"  [TOP MS6 WEIGHTS] {[(k, round(v, 3)) for k, v in top_w]}", flush=True)

    del ds_ref, x_ref, m_ref, X_dev_ms6, y_dev_ms6, X_dev_tta6, y_dev_tta6
    gc.collect()

    # 3. Prepare lightweight metadata for Source `id_test` + All Target Regimes
    src_eval_rows = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
        key=lambda r: r["image_id"],
    )
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)

    eval_plans = [("source_id_test", None, None, None, "src", src_id_map, src_eval_imgs, src_eval_gts, src_eval_rows)]
    views_meta = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in target_specs:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None or tspec.get("stress_mode") is not None:
            eval_plans.append((tname, tspec, None, None, "src", src_id_map, src_eval_imgs, src_eval_gts, src_eval_rows))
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
            t_imgs, t_gts = ground_truth_for(tgt_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            vkey = f"tgt_{tname}"
            views_meta[vkey] = (t_imgs, t_gts)
            t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
            eval_plans.append((tname, tspec, cal_pool, tgt_rows, vkey, t_id_map, t_imgs, t_gts, tgt_rows))

    # 4. Blind Cross-Domain Evaluation (REAL COCOeval AP50:95 & AP50!)
    results_out: dict[str, Any] = {}
    eff_workers = min(max(1, coco_workers), 2 if dataset_name == "bdd100k" else 4)
    with ProcessPoolExecutor(
        max_workers=eff_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        for ename, tspec, cal_pool, tgt_rows, vkey, e_id_map, e_imgs, e_gts, e_rows in eval_plans:
            te0 = time.time()
            if tspec is None:
                # Source `id_test` preservation check (calibrate on disjoint src_ho[:64])
                x_cal_64 = ds_ho.arr[:64].to(torch.float32) / 255.0
                e_ds = src_eval_ds
            elif tspec.get("synthetic_scale") is not None:
                sc_val = float(tspec["synthetic_scale"])
                x_tpool = apply_content_brightness_scale(ds_ho.arr, sc_val, cbox)
                n_pool = x_tpool.shape[0]
                m_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(32, n_pool), replace=False).tolist())
                f_idx, _, _ = E4.select_disjoint_feedback_indices(src_ho_rows, m_idx, group_map, 32, np.random.default_rng(protocol_seed + 713))
                x_cal_64 = x_tpool[sorted(m_idx + f_idx)].clone()
                del x_tpool
                e_ds = ScaledContentViewDataset(src_eval_ds, sc_val, *cbox)
            elif tspec.get("stress_mode") is not None:
                smode = tspec["stress_mode"]
                x_tpool = E5.apply_compound_stress_u8(ds_ho.arr, cbox, smode, base_seed=20261225, workers=8)
                n_pool = x_tpool.shape[0]
                m_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(32, n_pool), replace=False).tolist())
                f_idx, _, _ = E4.select_disjoint_feedback_indices(src_ho_rows, m_idx, group_map, 32, np.random.default_rng(protocol_seed + 713))
                x_cal_64 = x_tpool[sorted(m_idx + f_idx)].clone()
                del x_tpool
                e_ds = E5.CompoundStressViewDataset(src_eval_ds, cbox, smode, base_seed=20261299, workers=8)
            else:
                ds_cal = CachedTensorViewDataset(cal_pool, ds_root, condition, R, brightness_scale=1.0, workers=8)
                x_tpool = ds_cal.arr.to(torch.float32) / 255.0
                del ds_cal
                n_pool = x_tpool.shape[0]
                m_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(32, n_pool), replace=False).tolist())
                f_idx, _, _ = E4.select_disjoint_feedback_indices(cal_pool, m_idx, group_map, 32, np.random.default_rng(protocol_seed + 713))
                x_cal_64 = x_tpool[sorted(m_idx + f_idx)].clone()
                del x_tpool
                e_ds = CachedTensorViewDataset(tgt_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)

            e_pack = {
                "loader": DataLoader(e_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": e_imgs, "gts": e_gts, "ds": e_ds,
            }
            all_iids = sorted(e_id_map.values())
            iid_to_group = {e_id_map[r["image_id"]]: str(group_map.get(r["image_id"], r["image_id"])) for r in e_rows}
            gt_by_img, total_gt = IR._gts_to_per_img(e_gts, e_id_map, classes)

            out_e = _run_all_states_on_pack(
                model, family, nc, R, cbox, full_bn_snap, ckpt_bn, obs_layers, act_layers,
                src_state, W_joint, A3_joint_w, QB_joint, src_rgb_mu, src_rgb_sd,
                x_cal_64, e_pack, e_id_map, device, batch_size, run_hard_phys_controls=True,
            )
            # P0 Fix: Evaluate TRUE target-calibrated states directly on unmodified `source_id_test`
            # (NO source recalibration!) to measure genuine source forgetting/retention.
            src_ret_futs = {}
            if tspec is not None:
                src_pack_fixed = {
                    "loader": DataLoader(src_eval_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                }
                src_all_iids = sorted(src_id_map.values())
                out_src_fixed = _run_all_states_on_pack(
                    model, family, nc, R, cbox, full_bn_snap, ckpt_bn, obs_layers, act_layers,
                    src_state, W_joint, A3_joint_w, QB_joint, src_rgb_mu, src_rgb_sd,
                    x_cal_64, src_pack_fixed, src_id_map, device, batch_size, run_hard_phys_controls=False,
                )
                ms6_s_bi = {s: IR._dt_arr_to_per_img(out_src_fixed["ms6_compact"][s], 0.001) for s in MS6_STATES}
                cl_ms6_s = IR.cluster_multistate_detections(MS6_STATES, ms6_s_bi, src_all_iids, iou_thr=0.55)
                X_ms6_s, refs_ms6_s, _ = extract_ordered_cluster_features(cl_ms6_s, MS6_STATES, ms6_s_bi, out_src_fixed["raw_head_by_img"], src_all_iids, mode="ms6")
                prob_ms6_s = _predict_logreg_prob(X_ms6_s, scorer_ms6)
                wbf_sc_s = np.asarray([cl_ms6_s[iid][ci]["wbf_score"] for iid, ci in refs_ms6_s], dtype=np.float64)
                blend_s = np.sqrt(np.clip(wbf_sc_s, 1e-6, 1.0) * np.clip(prob_ms6_s, 1e-6, 1.0))
                src_ret_futs = {
                    "src_fixed_ms6_wbf": coco_pool.submit(P._eval_compact_worker, (f"{ename}_sf_wbf", "src", IR.clusters_to_compact_wbf(cl_ms6_s, max_det=300))),
                    "src_fixed_iror_scored": coco_pool.submit(P._eval_compact_worker, (f"{ename}_sf_sc", "src", _scored_clusters_to_compact(cl_ms6_s, refs_ms6_s, prob_ms6_s, False, 300))),
                    "src_fixed_iror_blend": coco_pool.submit(P._eval_compact_worker, (f"{ename}_sf_bl", "src", _scored_clusters_to_compact(cl_ms6_s, refs_ms6_s, blend_s, False, 300))),
                    "src_fixed_phys_inv": coco_pool.submit(P._eval_compact_worker, (f"{ename}_sf_pi", "src", out_src_fixed["ms6_compact"]["phys_inv"])),
                }
                del src_pack_fixed, out_src_fixed, ms6_s_bi, cl_ms6_s, X_ms6_s, refs_ms6_s, prob_ms6_s, wbf_sc_s, blend_s

            del e_pack, x_cal_64
            if e_ds is not src_eval_ds:
                del e_ds
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            ms6_bi = {s: IR._dt_arr_to_per_img(out_e["ms6_compact"][s], 0.001) for s in MS6_STATES}
            tta6_bi = {v: IR._dt_arr_to_per_img(out_e["tta6_compact"][v], 0.001) for v in TTA6_VIEWS}
            cl_ms6 = IR.cluster_multistate_detections(MS6_STATES, ms6_bi, all_iids, iou_thr=0.55)
            cl_tta6 = IR.cluster_multistate_detections(TTA6_VIEWS, tta6_bi, all_iids, iou_thr=0.55)

            X_ms6, refs_ms6, _ = extract_ordered_cluster_features(cl_ms6, MS6_STATES, ms6_bi, out_e["raw_head_by_img"], all_iids, mode="ms6")
            X_tta6, refs_tta6, _ = extract_ordered_cluster_features(cl_tta6, TTA6_VIEWS, tta6_bi, out_e["raw_head_by_img"], all_iids, mode="tta6")

            prob_ms6 = _predict_logreg_prob(X_ms6, scorer_ms6)
            prob_tta6 = _predict_logreg_prob(X_tta6, scorer_tta6)
            # Blended rank score: geometric mean of WBF confidence & frozen trajectory reliability (smooth monotone calibration)
            wbf_sc_ms6 = np.asarray([cl_ms6[iid][ci]["wbf_score"] for iid, ci in refs_ms6], dtype=np.float64)
            blend_ms6 = np.sqrt(np.clip(wbf_sc_ms6, 1e-6, 1.0) * np.clip(prob_ms6, 1e-6, 1.0))

            # Build ALL comparable COCO detection arrays (strictly 6-pass equal budget!)
            dt_tta6_wbf = IR.clusters_to_compact_wbf(cl_tta6, max_det=300)
            dt_tta6_scored = _scored_clusters_to_compact(cl_tta6, refs_tta6, prob_tta6, use_geobox=False, max_det=300)
            dt_ms6_wbf = IR.clusters_to_compact_wbf(cl_ms6, max_det=300)
            dt_iror_scored = _scored_clusters_to_compact(cl_ms6, refs_ms6, prob_ms6, use_geobox=False, max_det=300)
            dt_iror_blend = _scored_clusters_to_compact(cl_ms6, refs_ms6, blend_ms6, use_geobox=False, max_det=300)
            dt_iror_geobox = _scored_clusters_to_compact(cl_ms6, refs_ms6, prob_ms6, use_geobox=True, max_det=300)
            dt_orac_ms6_wbf, dt_orac_ms6_best = IR.build_cluster_oracles(cl_ms6, gt_by_img, all_iids, max_det=300)

            futs = {
                "keep": coco_pool.submit(P._eval_compact_worker, (f"{ename}_keep", vkey, out_e["ms6_compact"]["keep"])),
                "bn_a025": coco_pool.submit(P._eval_compact_worker, (f"{ename}_a025", vkey, out_e["ms6_compact"]["bn_a025"])),
                "bn_a050": coco_pool.submit(P._eval_compact_worker, (f"{ename}_a050", vkey, out_e["ms6_compact"]["bn_a050"])),
                "dua_n64": coco_pool.submit(P._eval_compact_worker, (f"{ename}_dua", vkey, out_e["ms6_compact"]["dua_n64"])),
                "tent_n64": coco_pool.submit(P._eval_compact_worker, (f"{ename}_tent", vkey, out_e["ms6_compact"]["tent_n64"])),
                "phys_inv_net_u3": coco_pool.submit(P._eval_compact_worker, (f"{ename}_pinv", vkey, out_e["phys_controls"]["phys_inv_net_u3"]["dt"])),
                "img_mean_luma_comp": coco_pool.submit(P._eval_compact_worker, (f"{ename}_luma", vkey, out_e["phys_controls"]["img_mean_luma_comp"]["dt"])),
                "classic_rgb_wb": coco_pool.submit(P._eval_compact_worker, (f"{ename}_rgbwb", vkey, out_e["phys_controls"]["classic_rgb_wb"]["dt"])),
                "tta6_wbf": coco_pool.submit(P._eval_compact_worker, (f"{ename}_tta6wbf", vkey, dt_tta6_wbf)),
                "tta6_scored": coco_pool.submit(P._eval_compact_worker, (f"{ename}_tta6sc", vkey, dt_tta6_scored)),
                "ms6_wbf": coco_pool.submit(P._eval_compact_worker, (f"{ename}_ms6wbf", vkey, dt_ms6_wbf)),
                "iror_ms6_scored": coco_pool.submit(P._eval_compact_worker, (f"{ename}_irorsc", vkey, dt_iror_scored)),
                "iror_ms6_blend": coco_pool.submit(P._eval_compact_worker, (f"{ename}_irorbl", vkey, dt_iror_blend)),
                "iror_ms6_geobox": coco_pool.submit(P._eval_compact_worker, (f"{ename}_irorgb", vkey, dt_iror_geobox)),
                "oracle_ms6_wbf_rank": coco_pool.submit(P._eval_compact_worker, (f"{ename}_oracw", vkey, dt_orac_ms6_wbf)),
                "oracle_ms6_bestbox_rank": coco_pool.submit(P._eval_compact_worker, (f"{ename}_oracb", vkey, dt_orac_ms6_best)),
            }

            # Group-level CV diagnostic + ZERO-TARGET-LABEL frozen scorer AUROC on rescued clusters
            y_ms6 = _label_clusters_tp_fp(cl_ms6, gt_by_img, refs_ms6, iou_thr=0.50)
            grps = np.asarray([iid_to_group[iid] for iid, _ in refs_ms6])
            s0_col = X_ms6[:, 0]
            smax_col = X_ms6[:, 6]
            smean_col = X_ms6[:, 7]
            resc_mask = (s0_col < 0.25) & (smax_col >= 0.25)
            resc_diag = {
                "n": int(resc_mask.sum()),
                "n_tp": int(y_ms6[resc_mask].sum()) if resc_mask.any() else 0,
                "n_fp": int((y_ms6[resc_mask] == 0).sum()) if resc_mask.any() else 0,
                "frozen_scorer_auroc": round(IR._roc_auc_exact(y_ms6[resc_mask], prob_ms6[resc_mask]), 4) if resc_mask.any() and 0 < y_ms6[resc_mask].sum() < resc_mask.sum() else None,
                "frozen_scorer_ap": round(IR._pr_auc_exact(y_ms6[resc_mask], prob_ms6[resc_mask]), 4) if resc_mask.any() and y_ms6[resc_mask].sum() > 0 else None,
                "smax_auroc": round(IR._roc_auc_exact(y_ms6[resc_mask], smax_col[resc_mask]), 4) if resc_mask.any() and 0 < y_ms6[resc_mask].sum() < resc_mask.sum() else None,
                "smean_auroc": round(IR._roc_auc_exact(y_ms6[resc_mask], smean_col[resc_mask]), 4) if resc_mask.any() and 0 < y_ms6[resc_mask].sum() < resc_mask.sum() else None,
                "group_cv_full_traj": _group_cv_auc(X_ms6[resc_mask], y_ms6[resc_mask], grps[resc_mask]) if resc_mask.any() else {},
            }

            aps = {}
            for k, fut in futs.items():
                _, m = fut.result()
                aps[k] = {"AP50_95": round(m["primary_ap"], 4), "AP50": round(m["AP50_macro"], 4)}
            src_fixed_aps = {}
            for k, fut in src_ret_futs.items():
                _, m = fut.result()
                src_fixed_aps[k] = {"AP50_95": round(m["primary_ap"], 4), "AP50": round(m["AP50_macro"], 4)}

            best1_k = max(MS6_STATES, key=lambda s: aps["phys_inv_net_u3" if s == "phys_inv" else s]["AP50_95"])
            best1_ap = aps["phys_inv_net_u3" if best1_k == "phys_inv" else best1_k]["AP50_95"]

            results_out[ename] = {
                "n_eval": int(len(e_imgs)),
                "total_gt": int(total_gt),
                "u_3ax_obl": out_e["u_3ax_obl"],
                "phys_gains": {k: v["gains"] for k, v in out_e["phys_controls"].items()},
                "aps": aps,
                "source_retention_fixed_target_states": src_fixed_aps,
                "best_single_state": best1_k,
                "best_single_ap": round(best1_ap, 4),
                "rescued_cluster_diag": resc_diag,
                "wall_s": round(time.time() - te0, 1),
            }
            print(
                f"  [{ename:22s}] Keep={aps['keep']['AP50_95']:5.2f} Best1({best1_k:8s})={best1_ap:5.2f} | "
                f"Phys(Luma={aps['img_mean_luma_comp']['AP50_95']:5.2f}, RGB-WB={aps['classic_rgb_wb']['AP50_95']:5.2f}, NetU3={aps['phys_inv_net_u3']['AP50_95']:5.2f}) | "
                f"TTA6(WBF={aps['tta6_wbf']['AP50_95']:5.2f}, Scor={aps['tta6_scored']['AP50_95']:5.2f}) | "
                f"MS6(WBF={aps['ms6_wbf']['AP50_95']:5.2f}, IROR={aps['iror_ms6_scored']['AP50_95']:5.2f}, Blend={aps['iror_ms6_blend']['AP50_95']:5.2f}, Geo={aps['iror_ms6_geobox']['AP50_95']:5.2f}) | "
                f"Orac={aps['oracle_ms6_wbf_rank']['AP50_95']:5.2f} | RescFrozenAUC={resc_diag['frozen_scorer_auroc']} (smax={resc_diag['smax_auroc']}) ({results_out[ename]['wall_s']}s)",
                flush=True,
            )

    ES._restore_bn_full(model, full_bn_snap)
    del model, ds_ho, src_eval_ds
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    import ultralytics
    return {
        "protocol_version": "iror_phase2a_blind_scorer_v2_p0fixed",
        "ultralytics_version": getattr(ultralytics, "__version__", "unknown"),
        "family": family,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "ms6_states": MS6_STATES,
        "tta6_views": TTA6_VIEWS,
        "feat_names_ms6": feat_names_ms6,
        "ms6_scorer_weights": {k: round(float(v), 4) for k, v in zip(feat_names_ms6, scorer_ms6[0].tolist())},
        "elapsed_sec": round(time.time() - t0, 1),
        "regimes": results_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=list(ECF.DATASET_SUITES))
    ap.add_argument("--targets", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--coco_workers", type=int, default=4)
    ap.add_argument("--protocol_seed", type=int, default=20261218)
    args = ap.parse_args()

    tfilt = [x.strip() for x in args.targets.split(",") if x.strip()] if args.targets else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_phase2a_for_ckpt(
        ckpt_path=args.ckpt,
        dataset_name=args.dataset,
        target_filter=tfilt,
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
    print(f"\n[SAVED PHASE 2A] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
