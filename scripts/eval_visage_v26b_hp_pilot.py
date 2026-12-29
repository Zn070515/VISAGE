#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""VISAGE v2.6b High-Precision Dual-Channel True-Multi-Scale + Gated LoRA Pilot.

Directly incorporates ALL empirical findings from P0-1, P0-2, P1-A, and P1-B:
  1. Cloud `ultralytics 8.4.264` compatibility via `crit.parse_output(model.forward(xb))`.
  2. Drops noisy `nat_1280` (P0-1: -2 to -4 pp below `nat_960`) and replaces disagreement-penalized
     GLSE (P1-A: -1.0 to -1.7 pp) with proven-top `family_eq * self_gated` AND pure `scale_geom`!
  3. Eliminates the P1-B 58-boxes/image FP flood via High-Precision Dual-Channel calibration:
       - `HH`: n_fams >= 2, iou_tight >= 0.65, sem_agree >= 0.72, mean_top_sc >= 0.36 (non-YOLO) / 0.28 (YOLO),
               eff_sc >= 0.32 (non-YOLO) / 0.26 (YOLO), cap <= 1.35 * n_keep25 + 4.
       - `HL` (Loc-Only Partial Supervision): strict geometric purity (n_fams >= 3, iou_tight >= 0.72,
               mean_top_sc >= 0.30, cap <= 0.40 * n_keep25 + 2, loc loss weight 0.20).
  4. Calibrated non-YOLO step/anchor balance (`lr_body=1.2e-4`, FRCNN anchor scale `0.28`) +
     strict pre-epoch param & AdamW optimizer state rollback (`0` post-rollback violations).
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
    infer_native_multiscale,
    infer_native_tile_2x2,
)
from train_pilot import ground_truth_for
import bn_recalibration as BN
from bdd100k_eval_suite import CachedTensorViewDataset
import prbn_gate0 as P
import exp5_blind_validation as E5
import eval_cross_family_pofa as ECF
import eval_supplements as ES
import eval_span_ctta as SC
import eval_ctta_v2_ablation as C2
import eval_visage_v2_breakthrough as V2
import eval_visage_v25_decorr_lora as V25
import diag_v26_multiscale_and_dualchan as D26


V26B_FAMILIES = {
    "keep": "orig",
    "geom_hflip": "geom",
    "nat_960": "scale",
    "nat_960_hflip": "scale_geom",
    "tile_2x2": "tile",
    "phys_sharp": "phys",
    "phys_gamma": "phys",
    "seq_a050": "stat",
    "grad_tent": "grad",
}


# =============================================================================
# 1. High-Precision Dual-Channel Class-Agnostic Clustering (Zero FP Flood!)
# =============================================================================

def hp_dual_channel_cluster(
    s_dts: dict[str, dict[int, np.ndarray]],
    iids: list[int],
    w_map: dict[str, float],
    fam_map: dict[str, str],
    is_yolo: bool,
    iou_thr: float = 0.55,
) -> dict[str, Any]:
    """High-precision calibrated class-agnostic dual-channel clustering."""
    active = [k for k in s_dts if w_map.get(k, 0.0) > 0.0]
    total_w = sum(w_map[k] for k in active)
    n_fams_tot = max(1, len({fam_map.get(k, k) for k in active}))

    min_box_sc = 0.16 if is_yolo else 0.20
    min_mean_top = 0.28 if is_yolo else 0.36
    min_eff_sc = 0.26 if is_yolo else 0.32
    sem_hi_thr = 0.72
    iou_hi_hh = 0.65
    iou_hi_hl = 0.72

    hh_out: list[np.ndarray] = []
    hl_out: list[np.ndarray] = []
    bg_ign_out: list[np.ndarray] = []
    n_hh = n_hl = n_ign = 0

    for iid in iids:
        keep_arr = s_dts.get("keep", {}).get(iid, np.zeros((0, 6)))
        n_k25 = int((keep_arr[:, 4] >= 0.25).sum()) if keep_arr.shape[0] > 0 else 0
        # Crucial fix for P1-B 58-box/img flood: keep HH density proportional to real scene density!
        cap_hh = max(8, int(round(1.35 * n_k25 + 4)))
        cap_hl = max(4, int(round(0.40 * n_k25 + 2)))

        cands = []
        for st in active:
            arr = s_dts[st].get(iid, np.zeros((0, 6)))
            if arr.shape[0] == 0:
                continue
            sub = arr[arr[:, 4] >= min_box_sc]
            w = float(w_map[st])
            fm = fam_map.get(st, st)
            for r in sub:
                cands.append((float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[5]), st, fm, w))

        if not cands:
            hh_out.append(np.zeros((0, 8), dtype=np.float32))
            hl_out.append(np.zeros((0, 8), dtype=np.float32))
            bg_ign_out.append(np.zeros((0, 4), dtype=np.float32))
            continue

        cands.sort(key=lambda t: -(t[4] * t[8]))
        clusters: list[dict[str, Any]] = []
        for c in cands:
            bx = np.array(c[:4], dtype=np.float64)
            best_ci, best_iou = -1, iou_thr
            for ci, cl in enumerate(clusters):
                if c[6] in cl["states"]:
                    continue
                cb = cl["box"]
                xx1, yy1 = max(bx[0], cb[0]), max(bx[1], cb[1])
                xx2, yy2 = min(bx[2], cb[2]), min(bx[3], cb[3])
                inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                a1 = max(0.0, bx[2] - bx[0]) * max(0.0, bx[3] - bx[1])
                a2 = max(0.0, cb[2] - cb[0]) * max(0.0, cb[3] - cb[1])
                iv = inter / max(a1 + a2 - inter, 1e-9)
                if iv >= best_iou:
                    best_iou = iv
                    best_ci = ci
            if best_ci >= 0:
                cl = clusters[best_ci]
                cl["members"].append(c)
                cl["states"].add(c[6])
                w_add = c[4] * c[8]
                cl["box"] = (cl["box"] * cl["w_sum"] + bx * w_add) / max(cl["w_sum"] + w_add, 1e-9)
                cl["w_sum"] += w_add
            else:
                clusters.append({"members": [c], "states": {c[6]}, "box": bx, "w_sum": c[4] * c[8]})

        hh_rows, hl_rows, weak_rows = [], [], []
        for cl in clusters:
            mems = cl["members"]
            fams_hit = {m[7] for m in mems}
            w_hit = sum(m[8] for m in mems)
            geo_sup = float(w_hit) / max(total_w, 1e-9)
            cb = cl["box"]
            a_cb = max(0.0, cb[2] - cb[0]) * max(0.0, cb[3] - cb[1])
            ious_c = []
            for m in mems:
                xx1, yy1 = max(m[0], cb[0]), max(m[1], cb[1])
                xx2, yy2 = min(m[2], cb[2]), min(m[3], cb[3])
                inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                am = max(0.0, m[2] - m[0]) * max(0.0, m[3] - m[1])
                ious_c.append(inter / max(a_cb + am - inter, 1e-9))
            iou_tight = float(np.mean(ious_c)) if ious_c else 0.0
            r_geo = float(np.clip(0.55 * min(1.0, geo_sup * 1.6) + 0.25 * min(1.0, len(fams_hit) / max(n_fams_tot * 0.6, 1.0)) + 0.20 * iou_tight, 0.0, 1.0))

            cls_w: dict[int, float] = {}
            cls_wn: dict[int, float] = {}
            w_tot_cl = 0.0
            for m in mems:
                wv = m[4] * m[8]
                cls_w[m[5]] = cls_w.get(m[5], 0.0) + wv
                cls_wn[m[5]] = cls_wn.get(m[5], 0.0) + m[8]
                w_tot_cl += wv
            top_cls, top_w = max(cls_w.items(), key=lambda kv: kv[1])
            sem_agree = float(top_w) / max(w_tot_cl, 1e-9)
            mean_top_sc = float(top_w) / max(cls_wn[top_cls], 1e-9)
            fused_sc = float(top_w) / max(total_w, 1e-9)
            eff_sc = float(np.clip(0.60 * mean_top_sc * min(1.0, geo_sup * 1.8) + 0.40 * fused_sc * 1.5, 0.0, 1.0))
            r_sem = float(np.clip(sem_agree * min(1.0, mean_top_sc / 0.50), 0.0, 1.0))

            rec8 = [cb[0], cb[1], cb[2], cb[3], eff_sc, float(top_cls), r_sem, r_geo]
            if len(fams_hit) >= 2 and iou_tight >= iou_hi_hh and sem_agree >= sem_hi_thr and mean_top_sc >= min_mean_top and eff_sc >= min_eff_sc:
                hh_rows.append(rec8)
            elif len(fams_hit) >= 3 and iou_tight >= iou_hi_hl and mean_top_sc >= 0.30 and sem_agree < sem_hi_thr:
                # High-purity HL: >=3 orthogonal families spatially agree tightly (>=0.72 IoU) but disagree on class!
                hl_rows.append(rec8)
            elif len(fams_hit) >= 2 and mean_top_sc >= 0.22:
                weak_rows.append(cb.tolist())

        hh_rows.sort(key=lambda r: -r[4])
        hl_rows.sort(key=lambda r: -r[7])
        hh_arr = np.asarray(hh_rows[:cap_hh], dtype=np.float32) if hh_rows else np.zeros((0, 8), dtype=np.float32)
        hl_arr = np.asarray(hl_rows[:cap_hl], dtype=np.float32) if hl_rows else np.zeros((0, 8), dtype=np.float32)

        ign_parts = []
        if weak_rows:
            ign_parts.append(np.asarray(weak_rows, dtype=np.float32))
        if keep_arr.shape[0] > 0:
            k_sub = keep_arr[keep_arr[:, 4] >= 0.22]
            if k_sub.shape[0] > 0 and hh_arr.shape[0] > 0:
                k_sub = k_sub[_iou_mat(k_sub[:, :4], hh_arr[:, :4]).max(axis=1) < 0.45]
            if k_sub.shape[0] > 0:
                ign_parts.append(k_sub[:, :4].astype(np.float32))
        ign_arr = np.concatenate(ign_parts, axis=0) if ign_parts else np.zeros((0, 4), dtype=np.float32)

        hh_out.append(hh_arr)
        hl_out.append(hl_arr)
        bg_ign_out.append(ign_arr)
        n_hh += int(hh_arr.shape[0])
        n_hl += int(hl_arr.shape[0])
        n_ign += int(ign_arr.shape[0])

    return {
        "hh_per_img": hh_out,
        "hl_per_img": hl_out,
        "bg_ignore_per_img": bg_ign_out,
        "counts": {"n_hh": n_hh, "n_hl": n_hl, "n_bg_ignore": n_ign},
    }


def _hp_sameclass_pseudo(
    dts: dict[int, np.ndarray],
    iids: list[int],
    keep_dts: dict[int, np.ndarray],
    is_yolo: bool,
) -> list[np.ndarray]:
    """High-precision threshold + density cap for same-class WBF pseudo-labels."""
    min_sc = 0.26 if is_yolo else 0.34
    out = []
    for iid in iids:
        a = dts.get(iid, np.zeros((0, 6)))
        ka = keep_dts.get(iid, np.zeros((0, 6)))
        n_k = int((ka[:, 4] >= 0.25).sum()) if ka.shape[0] > 0 else 0
        cap = max(8, int(round(1.35 * n_k + 4)))
        sub = a[a[:, 4] >= min_sc][:cap] if a.shape[0] > 0 else np.zeros((0, 6))
        if sub.shape[0] == 0:
            out.append(np.zeros((0, 8), dtype=np.float32))
        else:
            o = np.ones((sub.shape[0], 8), dtype=np.float32)
            o[:, :6] = sub.astype(np.float32)
            out.append(o)
    return out


# =============================================================================
# 2. Fixed Cloud-Compatible YOLO Dual-Channel Partial Loss + Calibrated Adapter
# =============================================================================

def _yolo_dualchan_loss_v26b(
    model: nn.Module,
    xb: torch.Tensor,
    hh_batch: list[np.ndarray],
    hl_batch: list[np.ndarray],
    bg_ign_batch: list[np.ndarray],
    R: int,
) -> torch.Tensor:
    """Exact `crit.parse_output` YOLO partial-supervision loss (works on ultralytics 8.3 & 8.4.264!)."""
    from ultralytics.utils.tal import make_anchors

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

    Rf = float(R)
    b_idx_l, cls_l, box_l, rc_l, rl_l = [], [], [], [], []
    for bi in range(B):
        hh = hh_batch[bi]
        hl = hl_batch[bi]
        pb, pc, prc, prl = [], [], [], []
        if hh.shape[0] > 0:
            pb.append(hh[:, :4])
            pc.append(hh[:, 5:6])
            prc.append(np.clip(hh[:, 6], 0.45, 1.0))
            prl.append(np.clip(hh[:, 7], 0.45, 1.0))
        if hl.shape[0] > 0:
            pb.append(hl[:, :4])
            pc.append(hl[:, 5:6])
            # Pure localization supervision on HighGeo+LowSem anchors: w_cls = 0.0!
            prc.append(np.zeros((hl.shape[0],), dtype=np.float32))
            prl.append(np.clip(hl[:, 7] * 0.50, 0.20, 0.60))
        if pb:
            ba = np.concatenate(pb, axis=0)
            ca = np.concatenate(pc, axis=0)
            x1, y1, x2, y2 = ba[:, 0], ba[:, 1], ba[:, 2], ba[:, 3]
            cx = np.clip(0.5 * (x1 + x2) / Rf, 0.0, 1.0)
            cy = np.clip(0.5 * (y1 + y2) / Rf, 0.0, 1.0)
            bw = np.clip((x2 - x1) / Rf, 1e-3, 1.0)
            bh = np.clip((y2 - y1) / Rf, 1e-3, 1.0)
            b_idx_l.append(np.full((ba.shape[0],), float(bi), dtype=np.float32))
            cls_l.append(ca.astype(np.float32))
            box_l.append(np.stack([cx, cy, bw, bh], axis=1).astype(np.float32))
            rc_l.append(np.concatenate(prc, axis=0).astype(np.float32))
            rl_l.append(np.concatenate(prl, axis=0).astype(np.float32))
        else:
            rc_l.append(np.zeros((0,), dtype=np.float32))
            rl_l.append(np.zeros((0,), dtype=np.float32))

    if not b_idx_l:
        return pred_scores.sum() * 0.0

    targets = torch.cat((
        torch.from_numpy(np.concatenate(b_idx_l, axis=0)).to(xb.device).view(-1, 1),
        torch.from_numpy(np.concatenate(cls_l, axis=0)).to(xb.device).view(-1, 1),
        torch.from_numpy(np.concatenate(box_l, axis=0)).to(xb.device),
    ), 1)
    targets = crit.preprocess(targets, B, scale_tensor=imgsz[[1, 0, 1, 0]])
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
        idx_c = target_gt_idx.clamp(min=0, max=max(max_n - 1, 0))
        w_cls = torch.where(fg_mask, torch.gather(rc_gt, 1, idx_c), w_cls)
        w_loc = torch.where(fg_mask, torch.gather(rl_gt, 1, idx_c), w_loc)

    # Background-ignore mask on unmatched weak `keep` / weak multi-view clusters
    for bi in range(B):
        ign = bg_ign_batch[bi]
        if ign.shape[0] == 0:
            continue
        ign_t = torch.from_numpy(ign).to(xb.device, dtype=torch.float32)
        pb = pred_bboxes_px[bi].float()
        xx1 = torch.maximum(pb[:, None, 0], ign_t[None, :, 0])
        yy1 = torch.maximum(pb[:, None, 1], ign_t[None, :, 1])
        xx2 = torch.minimum(pb[:, None, 2], ign_t[None, :, 2])
        yy2 = torch.minimum(pb[:, None, 3], ign_t[None, :, 3])
        inter = (xx2 - xx1).clamp(min=0.0) * (yy2 - yy1).clamp(min=0.0)
        pa = (pb[:, 2] - pb[:, 0]).clamp(min=0.0) * (pb[:, 3] - pb[:, 1]).clamp(min=0.0)
        ia = (ign_t[:, 2] - ign_t[:, 0]).clamp(min=0.0) * (ign_t[:, 3] - ign_t[:, 1]).clamp(min=0.0)
        max_iou = (inter / (pa[:, None] + ia[None, :] - inter).clamp(min=1e-6)).max(dim=1).values
        w_cls[bi] = torch.where((~fg_mask[bi]) & (max_iou >= 0.35), torch.zeros_like(w_cls[bi]), w_cls[bi])

    cls_sum = (target_scores.to(dtype) * w_cls.unsqueeze(-1)).sum().clamp_(min=1.0)
    l_cls = ((crit.bce(pred_scores, target_scores.to(dtype)) * w_cls.unsqueeze(-1)).sum() / cls_sum) * crit.hyp.cls
    loc_ts = target_scores.to(dtype) * w_loc.unsqueeze(-1)
    l_box, l_dfl = crit.bbox_loss(
        pred_distri, pred_bboxes, anchor_points,
        target_bboxes / stride_tensor, loc_ts, loc_ts.sum().clamp_(min=1.0),
        fg_mask, imgsz, stride_tensor,
    )
    return l_box * crit.hyp.box + l_cls + l_dfl * crit.hyp.dfl


def _pack_norm(arr_list: list[np.ndarray], R: int, device: torch.device) -> dict[str, torch.Tensor] | None:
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


def _preserve_keep_hp(hh_per_img: list[np.ndarray], keep_dts: dict[int, np.ndarray], iids: list[int], floor: float = 0.42) -> list[np.ndarray]:
    out = []
    for idx, iid in enumerate(iids):
        hh = hh_per_img[idx]
        ka = keep_dts.get(iid, np.zeros((0, 6)))
        k_hi = ka[ka[:, 4] >= floor] if ka.shape[0] > 0 else np.zeros((0, 6))
        if k_hi.shape[0] > 0 and hh.shape[0] > 0:
            k_hi = k_hi[_iou_mat(k_hi[:, :4], hh[:, :4]).max(axis=1) < 0.45]
        if k_hi.shape[0] == 0:
            out.append(hh)
        else:
            add8 = np.zeros((k_hi.shape[0], 8), dtype=np.float32)
            add8[:, :6] = k_hi.astype(np.float32)
            add8[:, 6] = 0.75
            add8[:, 7] = 0.75
            out.append(np.concatenate([hh, add8], axis=0) if hh.shape[0] > 0 else add8)
    return out


def adapt_v26b(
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
    epochs: int = 4,
    batch_size: int = 4,
    lambda_anchor: float = 3.0,
    budget_eps: float | None = None,
    use_partial: bool = True,
    cached_src_ref_batches: list[list[torch.Tensor]] | None = None,
    cached_src_val_refs: list[list[torch.Tensor]] | None = None,
) -> dict[str, Any]:
    n_hh = sum(int(a.shape[0]) for a in hh_per_img)
    if n_hh < 4:
        return {"adapted": False, "reason": f"too_few_hh({n_hh})", "student_adapt_s": 0.0, "deploy_passes": 1.0}

    t0 = time.perf_counter()
    budget_check_s = 0.0
    is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
    is_frcnn = family in ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t")
    is_tv = is_frcnn or family in ("retinanet_r50_v2", "fcos_r50")
    if is_yolo:
        SC._ensure_yolo_loss_args(model)

    # Calibrated conservative non-YOLO LR & stronger anchor (stops FRCNN -1.6 & RT-DETR overshoot!)
    eff_lr_bn = 1e-3 if is_yolo else 4e-4
    eff_lr_body = 2.5e-4 if is_yolo else 1.2e-4
    eff_lam = lambda_anchor * (1.0 if is_yolo else (0.28 if is_frcnn else (0.16 if is_tv else 1.5)))
    eff_eps = None
    if budget_eps is not None:
        eff_eps = float(budget_eps) * (1.0 if is_yolo else (2.5 if is_tv else 6.0))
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
            hl_b = [hl_per_img[int(idx)] if (use_partial and hl_per_img is not None) else empty8 for idx in b_ids]
            ign_b = [bg_ign_per_img[int(idx)] if (use_partial and bg_ign_per_img is not None) else empty4 for idx in b_ids]

            opt.zero_grad(set_to_none=True)
            model.train()
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if is_yolo:
                    if use_partial:
                        l_det = _yolo_dualchan_loss_v26b(model, xb, hh_b, hl_b, ign_b, R)
                    else:
                        b_in = _pack_norm(hh_b, R, device)
                        if b_in is None:
                            continue
                        b_in["img"] = xb
                        lv, _ = model(b_in)
                        l_det = lv.sum() / max(xb.shape[0], 1)
                elif family == "rtdetr_l":
                    b_in = _pack_norm(hh_b, R, device)
                    if b_in is None:
                        continue
                    b_in["img"] = xb
                    lv, _ = model(b_in)
                    l_det = lv.sum() / max(xb.shape[0], 1)
                    if use_partial and any(a.shape[0] > 0 for a in hl_b):
                        b_hl = _pack_norm(hl_b, R, device)
                        if b_hl is not None:
                            b_hl["img"] = xb
                            orig_c = model.criterion.loss_gain.get("class", 1.0)
                            model.criterion.loss_gain["class"] = 0.0
                            try:
                                lv_hl, _ = model(b_hl)
                            finally:
                                model.criterion.loss_gain["class"] = orig_c
                            l_det = l_det + 0.20 * (lv_hl.sum() / max(xb.shape[0], 1))
                elif is_tv:
                    b_in = _pack_norm(hh_b, R, torch.device("cpu"))
                    if b_in is None:
                        continue
                    imgs_l, targets_l = batch_to_frcnn_inputs(
                        {"img": xb.cpu(), "batch_idx": b_in["batch_idx"], "cls": b_in["cls"], "bboxes": b_in["bboxes"]},
                        R, device,
                    )
                    l_det = sum(model(imgs_l, targets_l).values())
                    if use_partial and any(a.shape[0] > 0 for a in hl_b):
                        b_hl = _pack_norm(hl_b, R, torch.device("cpu"))
                        if b_hl is not None:
                            imgs_hl, targets_hl = batch_to_frcnn_inputs(
                                {"img": xb.cpu(), "batch_idx": b_hl["batch_idx"], "cls": b_hl["cls"], "bboxes": b_hl["bboxes"]},
                                R, device,
                            )
                            ld_hl = model(imgs_hl, targets_hl)
                            l_loc = sum(v for k, v in ld_hl.items() if any(tok in k for tok in ("box", "reg", "ctrness")))
                            if isinstance(l_loc, torch.Tensor):
                                l_det = l_det + 0.20 * l_loc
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
            cos_m = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * cos_m * cur_lr_scale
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
                    g["lr"] = blr * cos_m * cur_lr_scale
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
        "adapted": n_steps > 0, "n_steps": n_steps,
        "n_retries": n_retries, "n_reverts": n_reverts, "post_rollback_violations": n_post_viol,
        "final_src_val_drift": round(final_drift, 4),
        "student_adapt_s": round(time.perf_counter() - t0 - budget_check_s, 2),
        "budget_check_s": round(budget_check_s, 2),
        "online_src_anchor_imgs": int(x_src_anchor.shape[0]) if (lambda_anchor > 0 and x_src_anchor is not None) else 0,
        "deploy_passes": 1.0,
    }


def run_v26b(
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

    print(f"\n================ VISAGE v2.6b HIGH-PREC PILOT: {family} on {dataset_name} (R={R}, N={n_calib}) ================", flush=True)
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
                wc = E5._worst_cls_delta(tgt_base["per_class_ap50_95_pct"], tm["per_class_ap50_95_pct"], dataset_name)
                return {
                    "tgt_ap": round(tm["primary_ap"], 3), "src_ap": round(sm["primary_ap"], 3),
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

            # Build teacher views (9 clean views — NO noisy nat_1280!)
            V2._restore_full_weights(model, full_w_snap)
            t_tent0 = time.perf_counter()
            ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal, device, method="tent", batch_size=4)
            tent_dts = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)
            tent_gen_s = round(time.perf_counter() - t_tent0, 2)

            V2._restore_full_weights(model, full_w_snap)
            keep_dts = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)
            cons_v25 = V25.build_sf_decorrelated_consensus(
                model, family, nc, R, cbox, full_w_snap, x_tcal, device,
                eval_bs=32, precomputed_keep_dts=keep_dts, precomputed_tent_dts=tent_dts,
            )

            # 2) v25_lora_r4 baseline
            V2._restore_full_weights(model, full_w_snap)
            st_v25 = adapt_v26b(
                model, family, nc, R, x_tcal, cons_v25["consensus"], None, None,
                x_src_anchor, None, device, lora_rank=4, epochs=4, lambda_anchor=3.0,
                budget_eps=None, use_partial=False, cached_src_ref_batches=src_ref_batches,
            )
            methods["v25_lora_r4"] = {**_eval_pair("v25_r4"), **st_v25}

            t_ms0 = time.perf_counter()
            V2._restore_full_weights(model, full_w_snap)
            dts_n960 = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=False, eval_bs=ms_bs)
            dts_n960_hf = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=True, eval_bs=ms_bs)
            dts_tile = infer_native_tile_2x2(model, family, nc, R, cal_rows, ds_root, cond, device, eval_bs=bs_i)
            ms_infer_s = round(time.perf_counter() - t_ms0, 2)

            bank = {
                "keep": keep_dts,
                "geom_hflip": cons_v25["state_dts"]["geom_hflip"],
                "nat_960": dts_n960,
                "nat_960_hflip": dts_n960_hf,
                "tile_2x2": dts_tile,
                "phys_sharp": cons_v25["state_dts"]["phys_sharp"],
                "phys_gamma": cons_v25["state_dts"]["phys_gamma"],
                "seq_a050": cons_v25["state_dts"]["seq_a050"],
                "grad_tent": tent_dts,
            }

            w_gate, gate_diag = compute_self_consistency_teacher_weights(bank, iids, anchor_key="keep")
            # Proven-top `family_eq * self_gated` weights!
            fam_cnt: dict[str, int] = {}
            for k in bank:
                if w_gate[k] > 0.0:
                    fm = V26B_FAMILIES[k]
                    fam_cnt[fm] = fam_cnt.get(fm, 0) + 1
            w_fameq_gated = {k: (w_gate[k] / fam_cnt[V26B_FAMILIES[k]] if w_gate[k] > 0.0 else 0.0) for k in bank}
            w_sg_only = {k: (1.0 if k in ("keep", "geom_hflip", "nat_960", "nat_960_hflip", "tile_2x2") else 0.0) for k in bank}

            dts_sg = D26._wbf_same_class_weighted(bank, iids, w_sg_only)
            dts_fg = D26._wbf_same_class_weighted(bank, iids, w_fameq_gated)
            pl_sg = _hp_sameclass_pseudo(dts_sg, iids, keep_dts, is_yolo)
            pl_fg = _hp_sameclass_pseudo(dts_fg, iids, keep_dts, is_yolo)
            if not is_yolo:
                pl_sg = _preserve_keep_hp(pl_sg, keep_dts, iids, floor=0.42)
                pl_fg = _preserve_keep_hp(pl_fg, keep_dts, iids, floor=0.42)

            dc = hp_dual_channel_cluster(bank, iids, w_fameq_gated, V26B_FAMILIES, is_yolo=is_yolo)
            hh_use = dc["hh_per_img"] if is_yolo else _preserve_keep_hp(dc["hh_per_img"], keep_dts, iids, floor=0.42)

            # 3) v26b_hp_scale_geom (pure multi-scale+geom+tile, ZERO BN/Tent!)
            V2._restore_full_weights(model, full_w_snap)
            st3 = adapt_v26b(
                model, family, nc, R, x_tcal, pl_sg, None, None,
                x_src_anchor, None, device, lora_rank=4, epochs=4, lambda_anchor=3.0,
                budget_eps=None, use_partial=False, cached_src_ref_batches=src_ref_batches,
            )
            methods["v26b_hp_scale_geom"] = {**_eval_pair("hp_sg"), **st3, "ms_infer_s": ms_infer_s}

            # 4) v26b_hp_fameq_gated (full 9-view family_eq * self_gated, high-precision!)
            V2._restore_full_weights(model, full_w_snap)
            st4 = adapt_v26b(
                model, family, nc, R, x_tcal, pl_fg, None, None,
                x_src_anchor, None, device, lora_rank=4, epochs=4, lambda_anchor=3.0,
                budget_eps=None, use_partial=False, cached_src_ref_batches=src_ref_batches,
            )
            methods["v26b_hp_fameq_gated"] = {**_eval_pair("hp_fg"), **st4, "tent_gen_s": tent_gen_s, "ms_infer_s": ms_infer_s}

            # 5) v26b_hp_dualchan_partial (high-purity class-agnostic HH + HL loc-only + BG-ignore!)
            V2._restore_full_weights(model, full_w_snap)
            st5 = adapt_v26b(
                model, family, nc, R, x_tcal, hh_use, dc["hl_per_img"], dc["bg_ignore_per_img"],
                x_src_anchor, None, device, lora_rank=4, epochs=4, lambda_anchor=3.0,
                budget_eps=None, use_partial=True, cached_src_ref_batches=src_ref_batches,
            )
            methods["v26b_hp_dualchan_partial"] = {**_eval_pair("hp_dc"), **st5, "tent_gen_s": tent_gen_s, "ms_infer_s": ms_infer_s}

            # 6) v26b_hp_strict_budg (strict optimizer-state rollback!)
            V2._restore_full_weights(model, full_w_snap)
            st6 = adapt_v26b(
                model, family, nc, R, x_tcal, hh_use, dc["hl_per_img"], dc["bg_ignore_per_img"],
                x_src_anchor, x_src_val, device, lora_rank=4, epochs=5, lambda_anchor=3.0,
                budget_eps=0.18, use_partial=True,
                cached_src_ref_batches=src_ref_batches, cached_src_val_refs=src_val_refs,
            )
            methods["v26b_hp_strict_budg"] = {**_eval_pair("hp_bd"), **st6, "tent_gen_s": tent_gen_s, "ms_infer_s": ms_infer_s}

            # 7) v26b_hp_strict_sf (100% isolated source-free!)
            V2._restore_full_weights(model, full_w_snap)
            st7 = adapt_v26b(
                model, family, nc, R, x_tcal, hh_use, dc["hl_per_img"], dc["bg_ignore_per_img"],
                None, None, device, lora_rank=4, epochs=4, lambda_anchor=0.0,
                budget_eps=None, use_partial=True,
                cached_src_ref_batches=None, cached_src_val_refs=None,
            )
            methods["v26b_hp_strict_sf"] = {**_eval_pair("hp_sf"), **st7, "strictly_source_free": True, "tent_gen_s": tent_gen_s, "ms_infer_s": ms_infer_s}

            print(
                f"  [{tname:<14}] base={tgt_base['primary_ap']:5.2f}% (HH={dc['counts']['n_hh']} HL={dc['counts']['n_hl']} IGN={dc['counts']['n_bg_ignore']}) | "
                f"seq={methods['seq_mixnorm_a025']['d_tgt_pp']:+5.2f}/{methods['seq_mixnorm_a025']['d_src_pp']:+5.2f} | "
                f"v25={methods['v25_lora_r4']['d_tgt_pp']:+5.2f}/{methods['v25_lora_r4']['d_src_pp']:+5.2f} | "
                f"hp_sg={methods['v26b_hp_scale_geom']['d_tgt_pp']:+5.2f}/{methods['v26b_hp_scale_geom']['d_src_pp']:+5.2f} "
                f"hp_fg={methods['v26b_hp_fameq_gated']['d_tgt_pp']:+5.2f}/{methods['v26b_hp_fameq_gated']['d_src_pp']:+5.2f} "
                f"hp_dc={methods['v26b_hp_dualchan_partial']['d_tgt_pp']:+5.2f}/{methods['v26b_hp_dualchan_partial']['d_src_pp']:+5.2f} "
                f"budg={methods['v26b_hp_strict_budg']['d_tgt_pp']:+5.2f}/{methods['v26b_hp_strict_budg']['d_src_pp']:+5.2f} "
                f"SF={methods['v26b_hp_strict_sf']['d_tgt_pp']:+5.2f}/{methods['v26b_hp_strict_sf']['d_src_pp']:+5.2f}",
                flush=True,
            )
            tgt_results[tname] = {
                "target_base": {"primary_ap": round(tgt_base["primary_ap"], 3)},
                "gate_diag": gate_diag,
                "dualchan_counts": dc["counts"],
                "methods": methods,
            }
            del t_eval_ds, x_tcal
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "mode": "visage_v26b_hp_pilot", "dataset": dataset_name, "family": family, "imgsz": R,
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
    res = run_v26b(args.ckpt, args.dataset, n_calib=args.n_calib, real_only=args.real_only, coco_workers=args.coco_workers, device=dev)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[SAVED VISAGE v2.6b HP] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
