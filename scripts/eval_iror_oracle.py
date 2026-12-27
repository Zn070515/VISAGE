#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage-1 Oracle Ceiling & Falsification Diagnostic for IROR (Intervention-Response Object Recovery).

Strictly zero-retuning, zero-leakage (disjoint N=64 calibration vs test eval split), memory-safe
(<5 GB host RAM, <8 GiB VRAM even on R=640 BDD100K) diagnostic answering 4 Go/No-Go questions:

  Q1. Complementarity (R_union vs R_best_single & Unique Rescues):
      Do distinct intervention states {keep, bn_a025, bn_a050, seq_bn, prbn_3ax, dua_n64,
      tent_n64, sar_n64, phys_inv} recover genuinely distinct true positives (G_a)?
  Q2. Internal Intervention vs Equal-Compute Input TTA:
      Do internal BN/gradient/physical interventions recover true objects missed by an
      equal-pass (6-view) frozen Input-TTA + WBF baseline?
  Q3. Strict Non-Cheating AP50:95 Ceilings (exact pycocotools COCOeval):
      Compare keep, best_single, input_tta_wbf, multistate_nms, multistate_wbf (6-state & 9-state),
      rescore_only_oracle (keep boxes only, all FPs kept), cluster_wbf_rank_oracle (all FP clusters
      kept), and cluster_bestbox_rank_oracle (best state box per TP cluster, all FP clusters kept).
  Q4. Trajectory Separability (Rescued TP vs Hallucinated FP AUROC / PR-AUC):
      On newly rescued clusters (s0_keep < 0.25 and s_max >= 0.25), does the 9-dim interventional
      response trajectory r_i outperform raw s_max under image-grouped 5-fold CV?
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
from scipy.stats import rankdata
import torch
from torch.utils.data import DataLoader
import torchvision.ops as tv_ops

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

AX3 = P.AX3
ALL_9_STATES = [
    "keep", "bn_a025", "bn_a050", "seq_bn", "prbn_3ax",
    "dua_n64", "tent_n64", "sar_n64", "phys_inv",
]
DIVERSE_6_STATES = ["keep", "bn_a025", "bn_a050", "dua_n64", "tent_n64", "phys_inv"]
BN_ONLY_6_STATES = ["keep", "bn_a025", "bn_a050", "seq_bn", "prbn_3ax", "dua_n64"]
TTA_6_VIEWS = ["orig", "hflip", "bright_115", "bright_130", "bright_085", "gamma_080"]


# =============================================================================
# 1. On-the-fly GPU Input Transforms (Zero Extra Host RAM!)
# =============================================================================

@torch.no_grad()
def predict_dets_compact_transformed(
    model: torch.nn.Module,
    family: str,
    eval_pack: dict[str, Any],
    id_map: dict[Any, int],
    R: int,
    nc: int,
    device: torch.device,
    cbox: tuple[int, int, int, int],
    transform_fn,
    unflip_x: bool = False,
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 300,
) -> np.ndarray:
    """Apply an on-the-fly tensor transform per batch (zero extra host RAM) and return (N, 7) compact array."""
    model.eval()
    chunks: list[np.ndarray] = []
    y0, y1, x0, x1 = cbox
    Rf = float(R)
    for batch in eval_pack["loader"]:
        xb = batch["img"].clone()
        xb = transform_fn(xb, y0, y1, x0, x1)
        dets_list = infer_dets_list_adapter(
            model, family, xb, R=R, nc=nc, device=device,
            conf=conf, iou=iou, max_det=max_det, batch_size=xb.shape[0],
        )
        for img_id_str, arr in zip(batch["image_id"], dets_list):
            if arr.shape[0] == 0:
                continue
            arr = arr.copy()
            if unflip_x:
                old_x1 = arr[:, 0].copy()
                old_x2 = arr[:, 2].copy()
                arr[:, 0] = np.clip(Rf - old_x2, 0.0, Rf)
                arr[:, 2] = np.clip(Rf - old_x1, 0.0, Rf)
                valid = (arr[:, 2] > arr[:, 0]) & (arr[:, 3] > arr[:, 1])
                arr = arr[valid]
                if arr.shape[0] == 0:
                    continue
            iid = float(id_map[img_id_str])
            k = arr.shape[0]
            out_chunk = np.empty((k, 7), dtype=np.float32)
            out_chunk[:, 0] = iid
            out_chunk[:, 1] = arr[:, 0]
            out_chunk[:, 2] = arr[:, 1]
            out_chunk[:, 3] = arr[:, 2] - arr[:, 0]
            out_chunk[:, 4] = arr[:, 3] - arr[:, 1]
            out_chunk[:, 5] = arr[:, 4]
            out_chunk[:, 6] = np.rint(arr[:, 5]) + 1.0
            chunks.append(out_chunk)
    if not chunks:
        return np.zeros((0, 7), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def _make_rgb_gain_transform(gains_rgb: tuple[float, float, float]):
    g = torch.tensor(gains_rgb, dtype=torch.float32).view(1, 3, 1, 1)
    def _fn(xb: torch.Tensor, y0: int, y1: int, x0: int, x1: int) -> torch.Tensor:
        xb[:, :, y0:y1, x0:x1] = torch.clamp(xb[:, :, y0:y1, x0:x1] * g, 0.0, 1.0)
        return xb
    return _fn


def _make_gamma_transform(gamma: float):
    def _fn(xb: torch.Tensor, y0: int, y1: int, x0: int, x1: int) -> torch.Tensor:
        roi = torch.clamp(xb[:, :, y0:y1, x0:x1], 1e-4, 1.0)
        xb[:, :, y0:y1, x0:x1] = torch.clamp(torch.pow(roi, float(gamma)), 0.0, 1.0)
        return xb
    return _fn


def _hflip_transform(xb: torch.Tensor, y0: int, y1: int, x0: int, x1: int) -> torch.Tensor:
    return torch.flip(xb, dims=[3])


def _u3_to_inv_rgb_gains(u3_obl: np.ndarray, max_abs_u: float = 0.85) -> tuple[float, float, float]:
    """Exact inverse diagonal RGB gain of P._apply_photometric_u along AX3=[u_exp, u_rb, u_gm], clamped safely."""
    u_exp = float(np.clip(-u3_obl[0], -max_abs_u, max_abs_u))
    u_rb = float(np.clip(-u3_obl[1], -max_abs_u, max_abs_u))
    u_gm = float(np.clip(-u3_obl[2], -max_abs_u, max_abs_u))
    g_r = math.exp(u_exp + u_rb - 0.5 * u_gm)
    g_g = math.exp(u_exp + u_gm)
    g_b = math.exp(u_exp - u_rb - 0.5 * u_gm)
    return (g_r, g_g, g_b)


# =============================================================================
# 2. Exact Geometry, Clustering, WBF, NMS & Non-Cheating Oracles
# =============================================================================

def _dt_arr_to_per_img(dt_arr: np.ndarray, min_conf: float = 0.001) -> dict[int, np.ndarray]:
    """Convert compact (N, 7) [iid1, x1, y1, w, h, sc, cid1] to {iid1: (K, 6) [x1,y1,x2,y2,sc,cid0]}."""
    by_img: dict[int, list[list[float]]] = {}
    if dt_arr.shape[0] > 0:
        sub = dt_arr[dt_arr[:, 5] >= min_conf]
        for row in sub:
            iid = int(round(row[0]))
            x1, y1, w, h, sc, cid1 = float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[6])
            if w > 0.0 and h > 0.0:
                by_img.setdefault(iid, []).append([x1, y1, x1 + w, y1 + h, sc, cid1 - 1.0])
    return {iid: np.asarray(rows, dtype=np.float64) for iid, rows in by_img.items()}


def _gts_to_per_img(gts: list[dict], id_map: dict[Any, int], classes: list[str]) -> tuple[dict[int, np.ndarray], int]:
    c2i = {c: i for i, c in enumerate(classes)}
    by_img: dict[int, list[list[float]]] = {}
    for g in gts:
        iid = id_map[g["image_id"]]
        x1, y1, x2, y2 = g["bbox_xyxy"]
        by_img.setdefault(iid, []).append([x1, y1, x2, y2, 1.0, float(c2i[g["class_name"]])])
    out = {iid: np.asarray(rows, dtype=np.float64) for iid, rows in by_img.items()}
    total_gt = sum(arr.shape[0] for arr in out.values())
    return out, total_gt


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Exact pairwise IoU matrix (M, N) between xyxy arrays."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float64)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-12, inter / np.maximum(union, 1e-12), 0.0)


def _greedy_match_best_iou_same_class(
    dt_boxes: np.ndarray,
    dt_cls: np.ndarray,
    gt_arr: np.ndarray,
    iou_thr: float = 0.50,
) -> dict[int, tuple[int, float]]:
    """1-to-1 greedy matching prioritizing highest IoU (same class, IoU >= iou_thr).
    Returns {dt_idx: (gt_idx, iou)}.
    """
    if dt_boxes.shape[0] == 0 or gt_arr.shape[0] == 0:
        return {}
    gt_boxes = gt_arr[:, :4]
    gt_cls = np.rint(gt_arr[:, 5]).astype(np.int64)
    dt_c = np.rint(dt_cls).astype(np.int64)
    ious = _box_iou_matrix(dt_boxes, gt_boxes)
    same = dt_c[:, None] == gt_cls[None, :]
    ious = np.where(same & (ious >= iou_thr), ious, -1.0)
    di, gi = np.where(ious >= iou_thr)
    if di.size == 0:
        return {}
    vals = ious[di, gi]
    order = np.argsort(-vals, kind="mergesort")
    used_d: set[int] = set()
    used_g: set[int] = set()
    matches: dict[int, tuple[int, float]] = {}
    for k in order:
        d_idx = int(di[k])
        g_idx = int(gi[k])
        if d_idx in used_d or g_idx in used_g:
            continue
        used_d.add(d_idx)
        used_g.add(g_idx)
        matches[d_idx] = (g_idx, float(vals[k]))
    return matches


def compute_matched_gt_set(
    dt_by_img: dict[int, np.ndarray],
    gt_by_img: dict[int, np.ndarray],
    conf_thr: float,
    iou_thr: float = 0.50,
) -> set[tuple[int, int]]:
    """Return exact set of matched (iid1, gt_idx) pairs at conf >= conf_thr and IoU >= iou_thr."""
    matched: set[tuple[int, int]] = set()
    for iid, gt_arr in gt_by_img.items():
        d_arr = dt_by_img.get(iid)
        if d_arr is None or d_arr.shape[0] == 0:
            continue
        sub = d_arr[d_arr[:, 4] >= conf_thr]
        if sub.shape[0] == 0:
            continue
        pairs, _ = E4.greedy_match_same_class(sub, gt_arr, iou_thr=iou_thr)
        for pair in pairs:
            matched.add((iid, int(pair[1])))
    return matched


def cluster_multistate_detections(
    state_names: list[str],
    state_dts_by_img: dict[str, dict[int, np.ndarray]],
    all_iids: list[int],
    iou_thr: float = 0.55,
    min_conf: float = 0.001,
) -> dict[int, list[dict[str, Any]]]:
    """Canonical 1-box-per-state-per-cluster WBF spatial clustering across `state_names`.

    Guarantees:
      - At most 1 member box per state per cluster (eliminates self-clustering bias and bounds WBF score in [0, 1]).
      - Running fused box is confidence-weighted mean of member boxes (Solovyev et al., IVC 2021).
    """
    M = len(state_names)
    clusters_by_img: dict[int, list[dict[str, Any]]] = {}

    for iid in all_iids:
        # Pool all candidate detections across M states: (x1, y1, x2, y2, sc, cls, state_idx)
        rows = []
        for s_idx, sname in enumerate(state_names):
            arr = state_dts_by_img[sname].get(iid)
            if arr is None or arr.shape[0] == 0:
                continue
            sub = arr[arr[:, 4] >= min_conf]
            if sub.shape[0] == 0:
                continue
            s_col = np.full((sub.shape[0], 1), float(s_idx), dtype=np.float64)
            rows.append(np.concatenate([sub, s_col], axis=1))
        if not rows:
            clusters_by_img[iid] = []
            continue

        pooled = np.concatenate(rows, axis=0)
        order = np.argsort(-pooled[:, 4], kind="mergesort")
        pooled = pooled[order]

        img_clusters: list[dict[str, Any]] = []
        # Group by class for fast exact clustering
        cls_vals = np.rint(pooled[:, 5]).astype(np.int64)
        for c_id in np.unique(cls_vals):
            c_rows = pooled[cls_vals == c_id]
            c_clusters: list[dict[str, Any]] = []
            c_fused_boxes: list[np.ndarray] = []

            for r in c_rows:
                box = r[:4]
                sc = float(r[4])
                s_idx = int(round(r[6]))

                best_ci = -1
                best_iou = iou_thr
                if c_fused_boxes:
                    fb_mat = np.asarray(c_fused_boxes, dtype=np.float64)
                    ious = _box_iou_matrix(box[None, :], fb_mat)[0]
                    # Only match clusters that do not already contain this state
                    for ci_idx in np.where(ious >= iou_thr)[0]:
                        if s_idx not in c_clusters[ci_idx]["members"] and ious[ci_idx] >= best_iou:
                            best_iou = float(ious[ci_idx])
                            best_ci = int(ci_idx)

                if best_ci >= 0:
                    cl = c_clusters[best_ci]
                    cl["members"][s_idx] = (box, sc)
                    w_sum = cl["w_sum"] + sc
                    cl["box_wsum"] = cl["box_wsum"] + sc * box
                    cl["w_sum"] = w_sum
                    fb = cl["box_wsum"] / max(w_sum, 1e-12)
                    cl["wbf_box"] = fb
                    c_fused_boxes[best_ci] = fb
                else:
                    cl = {
                        "cls": int(c_id),
                        "members": {s_idx: (box, sc)},
                        "w_sum": sc,
                        "box_wsum": sc * box,
                        "wbf_box": box.copy(),
                    }
                    c_clusters.append(cl)
                    c_fused_boxes.append(cl["wbf_box"])

            for cl in c_clusters:
                cl["wbf_score"] = float(cl["w_sum"] / float(M))
                cl["max_score"] = float(max(sc for _, sc in cl["members"].values()))
                img_clusters.append(cl)

        clusters_by_img[iid] = img_clusters
    return clusters_by_img


def clusters_to_compact_wbf(clusters_by_img: dict[int, list[dict[str, Any]]], max_det: int = 300) -> np.ndarray:
    chunks = []
    for iid, clist in clusters_by_img.items():
        if not clist:
            continue
        clist_s = sorted(clist, key=lambda c: -c["wbf_score"])[:max_det]
        out = np.empty((len(clist_s), 7), dtype=np.float32)
        for i, cl in enumerate(clist_s):
            x1, y1, x2, y2 = cl["wbf_box"]
            out[i] = [float(iid), x1, y1, max(x2 - x1, 1e-4), max(y2 - y1, 1e-4), cl["wbf_score"], float(cl["cls"] + 1)]
        chunks.append(out)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 7), dtype=np.float32)


def multistate_nms_compact(
    state_names: list[str],
    state_dts_by_img: dict[str, dict[int, np.ndarray]],
    all_iids: list[int],
    iou_thr: float = 0.55,
    max_det: int = 300,
) -> np.ndarray:
    """Naive union of all detections across states + per-class NMS."""
    chunks = []
    for iid in all_iids:
        rows = [state_dts_by_img[s][iid] for s in state_names if iid in state_dts_by_img[s] and state_dts_by_img[s][iid].shape[0] > 0]
        if not rows:
            continue
        arr = np.concatenate(rows, axis=0)
        boxes_t = torch.from_numpy(arr[:, :4].astype(np.float32))
        scores_t = torch.from_numpy(arr[:, 4].astype(np.float32))
        cls_t = torch.from_numpy(np.rint(arr[:, 5]).astype(np.int64))
        keep = tv_ops.batched_nms(boxes_t, scores_t, cls_t, iou_thr)[:max_det].numpy()
        sel = arr[keep]
        out = np.empty((sel.shape[0], 7), dtype=np.float32)
        out[:, 0] = float(iid)
        out[:, 1] = sel[:, 0]
        out[:, 2] = sel[:, 1]
        out[:, 3] = np.maximum(sel[:, 2] - sel[:, 0], 1e-4)
        out[:, 4] = np.maximum(sel[:, 3] - sel[:, 1], 1e-4)
        out[:, 5] = sel[:, 4]
        out[:, 6] = np.rint(sel[:, 5]) + 1.0
        chunks.append(out)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 7), dtype=np.float32)


def build_rescore_only_oracle(
    keep_by_img: dict[int, np.ndarray],
    gt_by_img: dict[int, np.ndarray],
    all_iids: list[int],
    max_det: int = 300,
) -> np.ndarray:
    """Non-cheating Keep-only rescoring oracle: NO new boxes added, NO FPs deleted (only ranked below TPs)."""
    chunks = []
    for iid in all_iids:
        arr = keep_by_img.get(iid)
        if arr is None or arr.shape[0] == 0:
            continue
        gt_arr = gt_by_img.get(iid, np.zeros((0, 6), dtype=np.float64))
        matches = _greedy_match_best_iou_same_class(arr[:, :4], arr[:, 5], gt_arr, iou_thr=0.50)
        new_sc = np.empty(arr.shape[0], dtype=np.float64)
        for di in range(arr.shape[0]):
            if di in matches:
                _, iou_v = matches[di]
                new_sc[di] = 0.50 + 0.50 * iou_v  # in [0.75, 1.0]
            else:
                new_sc[di] = 0.49 * min(max(float(arr[di, 4]), 0.0), 1.0)  # in [0, 0.49]
        order = np.argsort(-new_sc, kind="mergesort")[:max_det]
        sel = arr[order]
        sc_sel = new_sc[order]
        out = np.empty((sel.shape[0], 7), dtype=np.float32)
        out[:, 0] = float(iid)
        out[:, 1] = sel[:, 0]
        out[:, 2] = sel[:, 1]
        out[:, 3] = np.maximum(sel[:, 2] - sel[:, 0], 1e-4)
        out[:, 4] = np.maximum(sel[:, 3] - sel[:, 1], 1e-4)
        out[:, 5] = sc_sel
        out[:, 6] = np.rint(sel[:, 5]) + 1.0
        chunks.append(out)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 7), dtype=np.float32)


def build_cluster_oracles(
    clusters_by_img: dict[int, list[dict[str, Any]]],
    gt_by_img: dict[int, np.ndarray],
    all_iids: list[int],
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Two strict non-cheating multi-state oracles (ALL FP clusters retained, ranked below TP clusters):
      1. `cluster_wbf_rank_oracle`: uses each cluster's WBF-fused box; ranks matched TP clusters above FP clusters.
      2. `cluster_bestbox_rank_oracle`: for matched TP clusters, picks the member state's box with highest GT IoU.
    """
    chunks_wbf = []
    chunks_best = []
    for iid in all_iids:
        clist = clusters_by_img.get(iid, [])
        if not clist:
            continue
        gt_arr = gt_by_img.get(iid, np.zeros((0, 6), dtype=np.float64))
        wbf_boxes = np.asarray([c["wbf_box"] for c in clist], dtype=np.float64)
        cl_cls = np.asarray([c["cls"] for c in clist], dtype=np.float64)
        matches = _greedy_match_best_iou_same_class(wbf_boxes, cl_cls, gt_arr, iou_thr=0.50)

        rows_w = []
        rows_b = []
        for ci, cl in enumerate(clist):
            x1, y1, x2, y2 = cl["wbf_box"]
            if ci in matches:
                g_idx, iou_w = matches[ci]
                sc_w = 0.50 + 0.50 * iou_w
                # Also find best-IoU individual state box within this cluster for the matched GT
                gt_b = gt_arr[g_idx:g_idx + 1, :4]
                mem_boxes = np.asarray([b for b, _ in cl["members"].values()], dtype=np.float64)
                mem_ious = _box_iou_matrix(mem_boxes, gt_b)[:, 0]
                bi = int(np.argmax(mem_ious))
                bx1, by1, bx2, by2 = mem_boxes[bi]
                sc_b = 0.50 + 0.50 * float(mem_ious[bi])
            else:
                sc_w = 0.49 * min(max(cl["max_score"], 0.0), 1.0)
                bx1, by1, bx2, by2 = x1, y1, x2, y2
                sc_b = sc_w
            cid1 = float(cl["cls"] + 1)
            rows_w.append([float(iid), x1, y1, max(x2 - x1, 1e-4), max(y2 - y1, 1e-4), sc_w, cid1])
            rows_b.append([float(iid), bx1, by1, max(bx2 - bx1, 1e-4), max(by2 - by1, 1e-4), sc_b, cid1])

        arr_w = np.asarray(rows_w, dtype=np.float32)
        arr_w = arr_w[np.argsort(-arr_w[:, 5], kind="mergesort")[:max_det]]
        arr_b = np.asarray(rows_b, dtype=np.float32)
        arr_b = arr_b[np.argsort(-arr_b[:, 5], kind="mergesort")[:max_det]]
        chunks_wbf.append(arr_w)
        chunks_best.append(arr_b)

    out_w = np.concatenate(chunks_wbf, axis=0) if chunks_wbf else np.zeros((0, 7), dtype=np.float32)
    out_b = np.concatenate(chunks_best, axis=0) if chunks_best else np.zeros((0, 7), dtype=np.float32)
    return out_w, out_b


# =============================================================================
# 3. Interventional Trajectory Feature Extraction & Image-Grouped CV AUROC
# =============================================================================

FEAT_NAMES = [
    "s0_keep", "s_max", "s_mean", "delta_s",
    "support_010", "support_025", "geo_iou_stab", "size_cv",
    "hflip_iou", "pre_nms_keep",
]


def _roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney ROC-AUC (handles ties properly)."""
    y = y_true.astype(np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score)
    sum_pos = float(np.sum(ranks[y == 1]))
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def _pr_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision (PR-AUC)."""
    y = y_true.astype(np.int64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_s = y[order]
    tp = np.cumsum(y_s)
    prec = tp / np.arange(1, len(y_s) + 1, dtype=np.float64)
    return float(np.sum(prec[y_s == 1]) / float(n_pos))


def _fit_l2_logreg(X_tr: np.ndarray, y_tr: np.ndarray, C: float = 1.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Standardized L2-regularized logistic regression via exact L-BFGS-B."""
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)
    Z = (X_tr - mu) / sd
    n, d = Z.shape
    lam = 1.0 / (max(C, 1e-4) * max(n, 1))

    def _loss_grad(params: np.ndarray):
        w = params[:d]
        b = params[d]
        logits = np.clip(Z @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        loss = float(np.mean(np.logaddexp(0.0, logits) - y_tr * logits) + 0.5 * lam * np.dot(w, w))
        diff = (p - y_tr) / float(n)
        gw = Z.T @ diff + lam * w
        gb = float(np.sum(diff))
        return loss, np.concatenate([gw, [gb]])

    res = minimize(_loss_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d]), mu, sd


def _image_grouped_cv_logreg_auc(
    X: np.ndarray,
    y: np.ndarray,
    img_ids: np.ndarray,
    n_folds: int = 5,
) -> dict[str, Any]:
    """5-fold image-grouped cross-validated logistic regression (zero within-image leakage)."""
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    uniq_imgs = np.unique(img_ids)
    if n_pos < 5 or n_neg < 5 or len(uniq_imgs) < n_folds:
        return {"n": int(len(y)), "n_pos": n_pos, "n_neg": n_neg, "cv_auroc": None, "cv_ap": None}
    rng = np.random.default_rng(20261227)
    perm_imgs = rng.permutation(uniq_imgs)
    fold_map = {int(im): i % n_folds for i, im in enumerate(perm_imgs)}
    folds = np.asarray([fold_map[int(im)] for im in img_ids], dtype=np.int64)

    oof_prob = np.zeros(len(y), dtype=np.float64)
    for k in range(n_folds):
        va = folds == k
        tr = ~va
        if np.sum(y[tr] == 1) < 2 or np.sum(y[tr] == 0) < 2:
            oof_prob[va] = 0.5
            continue
        w, b, mu, sd = _fit_l2_logreg(X[tr], y[tr], C=1.0)
        z_va = (X[va] - mu) / sd
        oof_prob[va] = 1.0 / (1.0 + np.exp(-np.clip(z_va @ w + b, -30.0, 30.0)))
    return {
        "n": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "cv_auroc": round(_roc_auc_exact(y, oof_prob), 4),
        "cv_ap": round(_pr_auc_exact(y, oof_prob), 4),
    }


def evaluate_trajectory_separability(
    clusters_by_img: dict[int, list[dict[str, Any]]],
    gt_by_img: dict[int, np.ndarray],
    hflip_by_img: dict[int, np.ndarray],
    state_names: list[str],
    all_iids: list[int],
) -> dict[str, Any]:
    """Extract 10-dim interventional trajectory r_i per cluster and evaluate TP vs FP separability."""
    M = len(state_names)
    keep_idx = state_names.index("keep")
    feats = []
    labels = []
    iids_arr = []

    for iid in all_iids:
        clist = clusters_by_img.get(iid, [])
        if not clist:
            continue
        gt_arr = gt_by_img.get(iid, np.zeros((0, 6), dtype=np.float64))
        wbf_boxes = np.asarray([c["wbf_box"] for c in clist], dtype=np.float64)
        cl_cls = np.asarray([c["cls"] for c in clist], dtype=np.float64)
        matches = _greedy_match_best_iou_same_class(wbf_boxes, cl_cls, gt_arr, iou_thr=0.50)

        hf_arr = hflip_by_img.get(iid)
        for ci, cl in enumerate(clist):
            mem = cl["members"]
            s0 = float(mem[keep_idx][1]) if keep_idx in mem else 0.0
            scores_all = [float(sc) for _, sc in mem.values()]
            s_max = float(max(scores_all))
            if s_max < 0.05:
                continue  # ignore ultra-low noise background fragments
            s_mean = float(sum(scores_all) / float(M))
            delta_s = s_max - s0
            sup_010 = float(sum(1 for sc in scores_all if sc >= 0.10)) / float(M)
            sup_025 = float(sum(1 for sc in scores_all if sc >= 0.25)) / float(M)

            boxes_m = np.asarray([b for b, _ in mem.values()], dtype=np.float64)
            if boxes_m.shape[0] >= 2:
                iou_m = _box_iou_matrix(boxes_m, boxes_m)
                tri = iou_m[np.triu_indices(boxes_m.shape[0], k=1)]
                geo_stab = float(np.mean(tri))
                areas = np.sqrt(np.maximum(1e-6, (boxes_m[:, 2] - boxes_m[:, 0]) * (boxes_m[:, 3] - boxes_m[:, 1])))
                size_cv = float(np.std(areas) / max(float(np.mean(areas)), 1e-6))
            else:
                geo_stab = 0.0
                size_cv = 1.0

            # View-equivariance: max IoU with same-class hflip detection (conf >= 0.05)
            hf_iou = 0.0
            if hf_arr is not None and hf_arr.shape[0] > 0:
                hf_same = hf_arr[(np.rint(hf_arr[:, 5]).astype(np.int64) == cl["cls"]) & (hf_arr[:, 4] >= 0.05)]
                if hf_same.shape[0] > 0:
                    hf_iou = float(np.max(_box_iou_matrix(cl["wbf_box"][None, :], hf_same[:, :4])[0]))

            pre_nms_keep = 1.0 if s0 >= 0.001 else 0.0
            feats.append([s0, s_max, s_mean, delta_s, sup_010, sup_025, geo_stab, size_cv, hf_iou, pre_nms_keep])
            labels.append(1 if ci in matches else 0)
            iids_arr.append(iid)

    if not feats:
        return {"all_clusters": {}, "rescued_clusters": {}}
    X = np.asarray(feats, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    img_ids = np.asarray(iids_arr, dtype=np.int64)

    def _eval_slice(mask: np.ndarray) -> dict[str, Any]:
        Xs, ys, ims = X[mask], y[mask], img_ids[mask]
        single_aucs = {}
        for j, fn in enumerate(FEAT_NAMES):
            # Negate size_cv since lower CV = more stable
            sc = -Xs[:, j] if fn == "size_cv" else Xs[:, j]
            v = _roc_auc_exact(ys, sc)
            single_aucs[fn] = None if math.isnan(v) else round(v, 4)
        cv_smax = _image_grouped_cv_logreg_auc(Xs[:, [1]], ys, ims)
        cv_wbf = _image_grouped_cv_logreg_auc(Xs[:, [2]], ys, ims)
        cv_full = _image_grouped_cv_logreg_auc(Xs, ys, ims)
        return {
            "n": int(len(ys)),
            "n_tp": int(np.sum(ys == 1)),
            "n_fp": int(np.sum(ys == 0)),
            "tp_rate_pct": round(100.0 * float(np.mean(ys)), 2) if len(ys) else 0.0,
            "single_feature_auroc": single_aucs,
            "cv_smax_only": cv_smax,
            "cv_wbf_smean_only": cv_wbf,
            "cv_full_trajectory": cv_full,
        }

    all_mask = np.ones(len(y), dtype=bool)
    rescued_mask = (X[:, 0] < 0.25) & (X[:, 1] >= 0.25)
    return {
        "all_clusters_smax005": _eval_slice(all_mask),
        "rescued_clusters_s0lt25_smaxge25": _eval_slice(rescued_mask),
    }


# =============================================================================
# 4. Main Diagnostic Runner (Memory-Safe, Lazy Per Target)
# =============================================================================

def run_iror_oracle_for_ckpt(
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
    m1, m2 = act_layers[0], act_layers[1]
    R = int(meta["imgsz"])
    condition = meta["args"].get("condition", "rgb_full")

    suite = ECF.DATASET_SUITES[dataset_name]
    source_ref_split = suite["source_ref_split"]
    source_eval_split = suite["source_eval_split"]
    target_specs = [
        ts for ts in suite["target_specs"]
        if (target_filter is None or ts["name"] in target_filter)
    ]
    if not target_specs:
        raise ValueError(f"No matching targets for {dataset_name} with filter={target_filter}")

    print(
        f"\n================ STAGE-1 IROR ORACLE: {family} on {dataset_name} (R={R}) ================\n"
        f"  ckpt={ckpt_path}\n  targets={[t['name'] for t in target_specs]}",
        flush=True,
    )

    ckpt_bn = P._ckpt_bn_state(model, obs_layers)
    full_bn_snap = ES._snapshot_bn_full(model)

    # 1. Offline source reference basis (100% label-free B_unlab + A_phys, N_ref=192)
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
    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)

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
    del ds_ref, x_ref, m_ref
    gc.collect()

    # Load source eval rows only if any requested target is synthetic/stress
    need_src_ds = any(ts.get("synthetic_scale") is not None or ts.get("stress_mode") is not None for ts in target_specs)
    src_eval_rows = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
        key=lambda r: r["image_id"],
    )
    W0, H0 = int(float(src_eval_rows[0]["width"])), int(float(src_eval_rows[0]["height"]))
    g0 = S.letterbox_geometry(W0, H0, R)
    cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8) if need_src_ds else None

    # Lightweight metadata for spawn COCO pool
    target_plans = []
    views_meta = {}
    if need_src_ds:
        views_meta["src"] = (src_eval_imgs, src_eval_gts)
    for tspec in target_specs:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None or tspec.get("stress_mode") is not None:
            target_plans.append((tspec, None, None, "src", src_id_map, src_eval_imgs, src_eval_gts))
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
            target_plans.append((tspec, cal_pool, tgt_rows, vkey, t_id_map, t_imgs, t_gts))

    results_by_target: dict[str, Any] = {}
    eff_workers = min(max(1, coco_workers), 2 if dataset_name == "bdd100k" else 4)
    with ProcessPoolExecutor(
        max_workers=eff_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        for tspec, cal_pool, tgt_rows, vkey, t_id_map, t_imgs, t_gts in target_plans:
            tname = tspec["name"]
            t_t0 = time.time()
            # Build ONLY this target's calibration slice (64 imgs) + eval dataset
            if tspec.get("synthetic_scale") is not None:
                sc_val = float(tspec["synthetic_scale"])
                x_tpool = apply_content_brightness_scale(ds_ho.arr, sc_val, cbox)
                tpool_rows = src_ho_rows
                tgt_ds = ScaledContentViewDataset(src_eval_ds, sc_val, *cbox)
            elif tspec.get("stress_mode") is not None:
                smode = tspec["stress_mode"]
                x_tpool = E5.apply_compound_stress_u8(ds_ho.arr, cbox, smode, base_seed=20261225, workers=8)
                tpool_rows = src_ho_rows
                tgt_ds = E5.CompoundStressViewDataset(src_eval_ds, cbox, smode, base_seed=20261299, workers=8)
            else:
                ds_cal = CachedTensorViewDataset(cal_pool, ds_root, condition, R, brightness_scale=1.0, workers=8)
                x_tpool = ds_cal.arr.to(torch.float32) / 255.0
                del ds_cal
                tpool_rows = cal_pool
                tgt_ds = CachedTensorViewDataset(tgt_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)

            n_pool = x_tpool.shape[0]
            main_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(32, n_pool), replace=False).tolist())
            fb_idx, _, _ = E4.select_disjoint_feedback_indices(tpool_rows, main_idx, group_map, 32, np.random.default_rng(protocol_seed + 713))
            x_tcal_64 = x_tpool[sorted(main_idx + fb_idx)].clone()
            del x_tpool

            tgt_pack = {
                "loader": DataLoader(tgt_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": tgt_ds,
            }
            all_iids = sorted(t_id_map.values())
            gt_by_img, total_gt = _gts_to_per_img(t_gts, t_id_map, classes)

            # Compute exact N=64 BN moments + oblique u_3ax_obl for physical inversion & PR-BN
            ES._restore_bn_full(model, full_bn_snap)
            t64_stats = exact_stats_multi_layer_single_pass(model, x_tcal_64, device, obs_layers, batch_size=batch_size)
            t64_state = P._stats_to_state(t64_stats, obs_layers)
            d_ckpt = {ln: t64_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
            d_pool = {ln: t64_state[ln] - src_state[ln] for ln in obs_layers}
            d_jw = W_joint * P._stack_layers(d_pool, obs_layers)
            u_3ax_obl = P._solve_inversion(A3_joint_w, QB_joint, d_jw, use_oblique=True, lam_rel=0.05)

            # Sequential BN m2 moment
            P._apply_state_delta(model, ckpt_bn, {m1: d_ckpt[m1]})
            seq_stats = exact_stats_multi_layer_single_pass(model, x_tcal_64, device, obs_layers, batch_size=batch_size)
            seq_state = P._stats_to_state(seq_stats, obs_layers)
            d2_seq = seq_state[m2] - ckpt_bn[m2][2]
            ES._restore_bn_full(model, full_bn_snap)

            inv_gains = _u3_to_inv_rgb_gains(u_3ax_obl, max_abs_u=0.85)

            # --- Collect compact detections for ALL 9 intervention states (async COCOeval) ---
            state_dt_compact: dict[str, np.ndarray] = {}
            state_futs: dict[str, Any] = {}

            def _submit_state(sname: str, dt_c: np.ndarray) -> None:
                state_dt_compact[sname] = dt_c
                state_futs[sname] = coco_pool.submit(P._eval_compact_worker, (f"{tname}_{sname}", vkey, dt_c))

            # 1. keep
            ES._restore_bn_full(model, full_bn_snap)
            _submit_state("keep", predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device))

            # 2-5. Early BN states (bn_a025, bn_a050, seq_bn, prbn_3ax)
            bn_deltas = {
                "bn_a025": {m1: 0.25 * d_ckpt[m1], m2: 0.25 * d_ckpt[m2]},
                "bn_a050": {m1: 0.50 * d_ckpt[m1], m2: 0.50 * d_ckpt[m2]},
                "seq_bn": {m1: d_ckpt[m1], m2: d2_seq},
                "prbn_3ax": {m1: A3_phys[m1] @ u_3ax_obl, m2: A3_phys[m2] @ u_3ax_obl},
            }
            for sname, dlt in bn_deltas.items():
                ES._restore_bn_full(model, full_bn_snap)
                P._apply_state_delta(model, ckpt_bn, dlt)
                _submit_state(sname, predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device))

            # 6. dua_n64
            ES._restore_bn_full(model, full_bn_snap)
            DUA.adapt_dua_one_shot(model, x_tcal_64, device, dua_batch_size=4)
            _submit_state("dua_n64", predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device))

            # 7-8. tent_n64 & sar_n64 (unified fixed SAR!)
            for mname in ("tent", "sar"):
                ES._restore_bn_full(model, full_bn_snap)
                ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal_64, device, method=mname, batch_size=4)
                _submit_state(f"{mname}_n64", predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device))

            # 9. phys_inv (frozen keep model + inverse RGB gain T_{-u})
            ES._restore_bn_full(model, full_bn_snap)
            dt_pinv = predict_dets_compact_transformed(
                model, family, tgt_pack, t_id_map, R, nc, device, cbox,
                _make_rgb_gain_transform(inv_gains), unflip_x=False,
            )
            _submit_state("phys_inv", dt_pinv)

            # --- Equal-Pass (6-view) Frozen Input TTA Controls ---
            ES._restore_bn_full(model, full_bn_snap)
            tta_dt_compact: dict[str, np.ndarray] = {"orig": state_dt_compact["keep"]}
            tta_specs = [
                ("hflip", _hflip_transform, True),
                ("bright_115", _make_rgb_gain_transform((1.15, 1.15, 1.15)), False),
                ("bright_130", _make_rgb_gain_transform((1.30, 1.30, 1.30)), False),
                ("bright_085", _make_rgb_gain_transform((0.85, 0.85, 0.85)), False),
                ("gamma_080", _make_gamma_transform(0.80), False),
            ]
            for vname, tfn, ufx in tta_specs:
                tta_dt_compact[vname] = predict_dets_compact_transformed(
                    model, family, tgt_pack, t_id_map, R, nc, device, cbox, tfn, unflip_x=ufx,
                )

            # Free GPU tensors & image dataset immediately before CPU clustering/oracle analysis!
            del tgt_pack, tgt_ds, x_tcal_64
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # --- Convert compact arrays to per-image dicts (lightweight!) ---
            state_by_img = {s: _dt_arr_to_per_img(state_dt_compact[s], 0.001) for s in ALL_9_STATES}
            tta_by_img = {v: _dt_arr_to_per_img(tta_dt_compact[v], 0.001) for v in TTA_6_VIEWS}

            # Collect state COCOevals before submitting aggregate COCOevals (bounds Windows IPC & pycocotools peak RAM)
            state_aps = {}
            for sname, fut in state_futs.items():
                _, m = fut.result()
                state_aps[sname] = {
                    "AP50_95": round(m["primary_ap"], 4),
                    "AP50": round(m["AP50_macro"], 4),
                    "per_class": m["per_class_ap50_95_pct"],
                }
            state_futs.clear()

            # --- Build Multi-State & Input-TTA WBF / NMS / Oracles and submit COCOevals ---
            cl_tta6 = cluster_multistate_detections(TTA_6_VIEWS, tta_by_img, all_iids, iou_thr=0.55)
            cl_div6 = cluster_multistate_detections(DIVERSE_6_STATES, state_by_img, all_iids, iou_thr=0.55)
            cl_all9 = cluster_multistate_detections(ALL_9_STATES, state_by_img, all_iids, iou_thr=0.55)

            dt_tta6_wbf = clusters_to_compact_wbf(cl_tta6, max_det=300)
            dt_tta6_nms = multistate_nms_compact(TTA_6_VIEWS, tta_by_img, all_iids, iou_thr=0.55, max_det=300)
            dt_div6_wbf = clusters_to_compact_wbf(cl_div6, max_det=300)
            dt_all9_wbf = clusters_to_compact_wbf(cl_all9, max_det=300)
            dt_all9_nms = multistate_nms_compact(ALL_9_STATES, state_by_img, all_iids, iou_thr=0.55, max_det=300)

            dt_rescore_orac = build_rescore_only_oracle(state_by_img["keep"], gt_by_img, all_iids, max_det=300)
            dt_wbf_orac9, dt_best_orac9 = build_cluster_oracles(cl_all9, gt_by_img, all_iids, max_det=300)
            dt_wbf_orac6, dt_best_orac6 = build_cluster_oracles(cl_div6, gt_by_img, all_iids, max_det=300)
            dt_wbf_orac_tta6, _ = build_cluster_oracles(cl_tta6, gt_by_img, all_iids, max_det=300)

            agg_futs = {
                "input_tta6_wbf": coco_pool.submit(P._eval_compact_worker, (f"{tname}_tta6_wbf", vkey, dt_tta6_wbf)),
                "input_tta6_nms": coco_pool.submit(P._eval_compact_worker, (f"{tname}_tta6_nms", vkey, dt_tta6_nms)),
                "multistate6_wbf": coco_pool.submit(P._eval_compact_worker, (f"{tname}_ms6_wbf", vkey, dt_div6_wbf)),
                "multistate9_wbf": coco_pool.submit(P._eval_compact_worker, (f"{tname}_ms9_wbf", vkey, dt_all9_wbf)),
                "multistate9_nms": coco_pool.submit(P._eval_compact_worker, (f"{tname}_ms9_nms", vkey, dt_all9_nms)),
                "oracle_rescore_keep_only": coco_pool.submit(P._eval_compact_worker, (f"{tname}_orac_rescore", vkey, dt_rescore_orac)),
                "oracle_tta6_wbf_rank": coco_pool.submit(P._eval_compact_worker, (f"{tname}_orac_tta6", vkey, dt_wbf_orac_tta6)),
                "oracle_ms6_wbf_rank": coco_pool.submit(P._eval_compact_worker, (f"{tname}_orac_ms6_wbf", vkey, dt_wbf_orac6)),
                "oracle_ms6_bestbox_rank": coco_pool.submit(P._eval_compact_worker, (f"{tname}_orac_ms6_best", vkey, dt_best_orac6)),
                "oracle_ms9_wbf_rank": coco_pool.submit(P._eval_compact_worker, (f"{tname}_orac_ms9_wbf", vkey, dt_wbf_orac9)),
                "oracle_ms9_bestbox_rank": coco_pool.submit(P._eval_compact_worker, (f"{tname}_orac_ms9_best", vkey, dt_best_orac9)),
            }

            # --- Q1 & Q2: Complementarity & Unique Rescues across thresholds (0.25, 0.05, 0.001) ---
            comp_by_thr: dict[str, Any] = {}
            for thr in (0.25, 0.05, 0.001):
                g_sets = {s: compute_matched_gt_set(state_by_img[s], gt_by_img, thr) for s in ALL_9_STATES}
                g_tta_union: set[tuple[int, int]] = set()
                for v in TTA_6_VIEWS:
                    g_tta_union |= compute_matched_gt_set(tta_by_img[v], gt_by_img, thr)
                g_all9 = set().union(*g_sets.values())
                g_div6 = set().union(*(g_sets[s] for s in DIVERSE_6_STATES))
                g_bn6 = set().union(*(g_sets[s] for s in BN_ONLY_6_STATES))
                g_keep = g_sets["keep"]
                best_s = max(ALL_9_STATES, key=lambda s: len(g_sets[s]))

                rescued_vs_keep = {s: len(g_sets[s] - g_keep) for s in ALL_9_STATES if s != "keep"}
                unique_only = {}
                for s in ALL_9_STATES:
                    others = set().union(*(g_sets[o] for o in ALL_9_STATES if o != s))
                    unique_only[s] = len(g_sets[s] - others)

                denom = max(total_gt, 1)
                comp_by_thr[f"conf_{thr:.3f}"] = {
                    "total_gt": int(total_gt),
                    "R_keep_pct": round(100.0 * len(g_keep) / denom, 2),
                    "best_single_state": best_s,
                    "R_best_single_pct": round(100.0 * len(g_sets[best_s]) / denom, 2),
                    "R_union_tta6_pct": round(100.0 * len(g_tta_union) / denom, 2),
                    "R_union_bn6_pct": round(100.0 * len(g_bn6) / denom, 2),
                    "R_union_div6_pct": round(100.0 * len(g_div6) / denom, 2),
                    "R_union_all9_pct": round(100.0 * len(g_all9) / denom, 2),
                    "gain_union9_over_best_single_pp": round(100.0 * (len(g_all9) - len(g_sets[best_s])) / denom, 2),
                    "gain_union9_over_keep_pp": round(100.0 * (len(g_all9) - len(g_keep)) / denom, 2),
                    "internal_only_not_in_tta6_cnt": int(len(g_all9 - g_tta_union)),
                    "internal_only_not_in_tta6_pct": round(100.0 * len(g_all9 - g_tta_union) / denom, 2),
                    "per_state_recall_pct": {s: round(100.0 * len(g_sets[s]) / denom, 2) for s in ALL_9_STATES},
                    "rescued_vs_keep_cnt": rescued_vs_keep,
                    "unique_only_cnt": unique_only,
                }

            # --- Q4: Interventional Trajectory Feature Separability on DIVERSE_6_STATES ---
            traj_sep = evaluate_trajectory_separability(
                cl_div6, gt_by_img, tta_by_img["hflip"], DIVERSE_6_STATES, all_iids,
            )

            # Collect aggregate & oracle COCOeval futures
            agg_aps = {}
            for aname, fut in agg_futs.items():
                _, m = fut.result()
                agg_aps[aname] = {
                    "AP50_95": round(m["primary_ap"], 4),
                    "AP50": round(m["AP50_macro"], 4),
                }

            keep_ap = state_aps["keep"]["AP50_95"]
            best_single_name = max(ALL_9_STATES, key=lambda s: state_aps[s]["AP50_95"])
            best_single_ap = state_aps[best_single_name]["AP50_95"]

            summary_deltas = {
                "keep_ap": round(keep_ap, 2),
                "best_single_state": best_single_name,
                "best_single_ap": round(best_single_ap, 2),
                "input_tta6_wbf_ap": round(agg_aps["input_tta6_wbf"]["AP50_95"], 2),
                "multistate6_wbf_ap": round(agg_aps["multistate6_wbf"]["AP50_95"], 2),
                "multistate9_wbf_ap": round(agg_aps["multistate9_wbf"]["AP50_95"], 2),
                "multistate9_nms_ap": round(agg_aps["multistate9_nms"]["AP50_95"], 2),
                "oracle_rescore_keep_ap": round(agg_aps["oracle_rescore_keep_only"]["AP50_95"], 2),
                "oracle_tta6_wbf_rank_ap": round(agg_aps["oracle_tta6_wbf_rank"]["AP50_95"], 2),
                "oracle_ms6_wbf_rank_ap": round(agg_aps["oracle_ms6_wbf_rank"]["AP50_95"], 2),
                "oracle_ms9_wbf_rank_ap": round(agg_aps["oracle_ms9_wbf_rank"]["AP50_95"], 2),
                "oracle_ms9_bestbox_rank_ap": round(agg_aps["oracle_ms9_bestbox_rank"]["AP50_95"], 2),
                # Key Go/No-Go gaps (pp)
                "gap_ms6_wbf_vs_best_single_pp": round(agg_aps["multistate6_wbf"]["AP50_95"] - best_single_ap, 2),
                "gap_ms6_wbf_vs_tta6_wbf_pp": round(agg_aps["multistate6_wbf"]["AP50_95"] - agg_aps["input_tta6_wbf"]["AP50_95"], 2),
                "gap_orac9_wbf_vs_ms9_wbf_pp": round(agg_aps["oracle_ms9_wbf_rank"]["AP50_95"] - agg_aps["multistate9_wbf"]["AP50_95"], 2),
                "gap_orac9_bestbox_vs_wbf_pp": round(agg_aps["oracle_ms9_bestbox_rank"]["AP50_95"] - agg_aps["oracle_ms9_wbf_rank"]["AP50_95"], 2),
                "gap_orac9_wbf_vs_rescore_keep_pp": round(agg_aps["oracle_ms9_wbf_rank"]["AP50_95"] - agg_aps["oracle_rescore_keep_only"]["AP50_95"], 2),
                "gap_orac6_ms_vs_orac6_tta_pp": round(agg_aps["oracle_ms6_wbf_rank"]["AP50_95"] - agg_aps["oracle_tta6_wbf_rank"]["AP50_95"], 2),
            }

            results_by_target[tname] = {
                "n_eval": int(len(t_imgs)),
                "total_gt": int(total_gt),
                "u_3ax_obl": [round(float(v), 4) for v in u_3ax_obl.tolist()],
                "phys_inv_rgb_gains": [round(g, 4) for g in inv_gains],
                "summary": summary_deltas,
                "state_aps": state_aps,
                "agg_and_oracle_aps": agg_aps,
                "complementarity": comp_by_thr,
                "trajectory_separability": traj_sep,
                "target_wall_s": round(time.time() - t_t0, 1),
            }

            c25 = comp_by_thr["conf_0.250"]
            tr_r = traj_sep.get("rescued_clusters_s0lt25_smaxge25", {})
            smax_auc = (tr_r.get("cv_smax_only") or {}).get("cv_auroc")
            full_auc = (tr_r.get("cv_full_trajectory") or {}).get("cv_auroc")
            print(
                f"  [{tname:24s}] Keep={keep_ap:5.2f} Best1({best_single_name})={best_single_ap:5.2f} | "
                f"TTA6-WBF={summary_deltas['input_tta6_wbf_ap']:5.2f} MS6-WBF={summary_deltas['multistate6_wbf_ap']:5.2f} MS9-WBF={summary_deltas['multistate9_wbf_ap']:5.2f} | "
                f"Orac(Resc={summary_deltas['oracle_rescore_keep_ap']:5.2f}, TTA6={summary_deltas['oracle_tta6_wbf_rank_ap']:5.2f}, "
                f"MS9-WBF={summary_deltas['oracle_ms9_wbf_rank_ap']:5.2f}, MS9-Best={summary_deltas['oracle_ms9_bestbox_rank_ap']:5.2f}) | "
                f"R@0.25: Keep={c25['R_keep_pct']:4.1f} Best1={c25['R_best_single_pct']:4.1f} TTA6={c25['R_union_tta6_pct']:4.1f} All9={c25['R_union_all9_pct']:4.1f} (+{c25['internal_only_not_in_tta6_pct']:.1f}% int-only) | "
                f"RescAUC: smax={smax_auc} -> traj={full_auc} ({results_by_target[tname]['target_wall_s']}s)",
                flush=True,
            )

    ES._restore_bn_full(model, full_bn_snap)
    del model, ds_ho, src_eval_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "protocol_version": "iror_stage1_oracle_v1",
        "family": family,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "states_9": ALL_9_STATES,
        "states_6_diverse": DIVERSE_6_STATES,
        "tta_6_views": TTA_6_VIEWS,
        "elapsed_sec": round(time.time() - t0, 1),
        "targets": results_by_target,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=list(ECF.DATASET_SUITES))
    ap.add_argument("--targets", default=None, help="Optional comma-separated target regime filter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--coco_workers", type=int, default=4)
    ap.add_argument("--protocol_seed", type=int, default=20261218)
    args = ap.parse_args()

    tfilt = [x.strip() for x in args.targets.split(",") if x.strip()] if args.targets else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_iror_oracle_for_ckpt(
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
    print(f"\n[SAVED IROR ORACLE] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
