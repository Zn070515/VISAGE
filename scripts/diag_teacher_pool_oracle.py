#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P0 Offline Teacher-Pool Diagnostic & Diagnostic Oracle Ceiling Analyzer.

Directly implements Section 9 of the VISAGE v2 audit BEFORE spending GPU hours on student training.
Answers the central bottleneck question:
  "On BDD100K / TiROD / AntMoving, is performance limited by the TEACHER candidate pool
   (missing TPs / correlated FPs) or by STUDENT distillation?"

Evaluates an 11-state multi-modal + multi-scale teacher bank on the dev/val split:
  - Original  : keep (1.0x)
  - Statistic : bn_a050, seq_a050, dua_n64
  - Physical  : phys_inv (offline Jacobian RGB gain), phys_sharp (unsharp), phys_gamma (dark-lift x^0.65)
  - Geometric : geom_hflip (horizontal flip, 0% BN drift)
  - Scale     : scale_125 (1.25x upsampled ROI), scale_150 (1.50x upsampled ROI)
  - Gradient  : grad_tent (1-epoch Tent)

Measures for every target domain:
  1. Individual teacher AP50:95.
  2. Fused teacher AP: 4-state naive, 8-state naive, 11-state naive, 11-state decorrelated (family-capped n_eff),
     and strictly source-free multi-scale+geom+phys+seqBN fusion (`sf_decorr`).
  3. GT Coverage & New-TP / New-FP gain vs `keep`, broken down by object size (Small / Medium / Large).
  4. Error-mode decomposition: TP (IoU>=0.5, cls ok), Loc-OK/Cls-Wrong, Cls-OK/Loc-Drift (0.3<=IoU<0.5), Pure FP.
  5. Pairwise teacher FP-correlation matrix R and effective independent teacher count n_eff.
  6. Diagnostic Oracle AP (offline dev-set GT filter over union candidates — upper bound ONLY, never used in TTA).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
from visage.cross_family import infer_dets_list_adapter, load_trained_cross_family
from train_pilot import ground_truth_for
import bn_recalibration as BN
from bn_safety_observables import exact_stats_multi_layer_single_pass
from bdd100k_eval_suite import CachedTensorViewDataset, apply_content_brightness_scale
import prbn_gate0 as P
import exp4_output_feedback as E4
import exp5_blind_validation as E5
import exp5_dua_baseline as DUA
import eval_cross_family_pofa as ECF
import eval_supplements as ES
import eval_iror_oracle as IR
import eval_visage_v2_breakthrough as V2


TEACHER_FAMILIES = {
    "keep": "orig",
    "bn_a050": "stat",
    "seq_a050": "stat",
    "dua_n64": "stat",
    "phys_inv": "phys",
    "phys_sharp": "phys",
    "phys_gamma": "phys",
    "geom_hflip": "geom",
    "scale_125": "scale",
    "scale_150": "scale",
    "grad_tent": "grad",
}


def _apply_dark_lift_gamma(x: torch.Tensor, cbox: tuple[int, int, int, int], gamma: float = 0.65) -> torch.Tensor:
    y0, y1, x0, x1 = cbox
    out = x.clone()
    roi = out[:, :, y0:y1, x0:x1].clamp(1e-5, 1.0)
    out[:, :, y0:y1, x0:x1] = roi.pow(gamma).clamp(0.0, 1.0)
    return out


@torch.no_grad()
def _infer_multiscale_zoom(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    cbox: tuple[int, int, int, int],
    x_in: torch.Tensor,
    device: torch.device,
    scale: float = 1.25,
    eval_bs: int = 16,
) -> dict[int, np.ndarray]:
    """Run detector at `scale * R` (rounded to stride 32) and map predicted boxes back to R coords."""
    R_hi = int(math.ceil((R * scale) / 32.0) * 32)
    # Resize entire letterboxed tensor cleanly so scaling factor is exact (R_hi / R)
    sx = float(R_hi) / float(R)
    N = int(x_in.shape[0])
    out: dict[int, np.ndarray] = {}
    for s in range(0, N, eval_bs):
        xb = x_in[s:s + eval_bs]
        xb_hi = F.interpolate(xb, size=(R_hi, R_hi), mode="bilinear", align_corners=False)
        dl = infer_dets_list_adapter(
            model, family, xb_hi, R=R_hi, nc=nc, device=device,
            conf=0.05, iou=0.7, max_det=150, batch_size=eval_bs,
        )
        for bi, arr in enumerate(dl):
            a = arr.astype(np.float64).copy()
            if a.shape[0] > 0:
                a[:, :4] /= sx
                a[:, [0, 2]] = np.clip(a[:, [0, 2]], 0.0, float(R))
                a[:, [1, 3]] = np.clip(a[:, [1, 3]], 0.0, float(R))
            out[s + bi + 1] = a
    return out


def _build_gt_by_img(imgs: list[dict], gts: list[dict], classes: list[str]) -> dict[int, np.ndarray]:
    """Return dict[1-based idx -> ndarray (M, 5): [x1,y1,x2,y2,cls0]]."""
    id_to_idx = {im["image_id"]: i + 1 for i, im in enumerate(imgs)}
    c2i = {c: i for i, c in enumerate(classes)}
    by_i: dict[int, list[list[float]]] = {i + 1: [] for i in range(len(imgs))}
    for g in gts:
        idx = id_to_idx.get(g["image_id"])
        if idx is None:
            continue
        x1, y1, x2, y2 = g["bbox_xyxy"]
        cls0 = c2i[g["class_name"]]
        by_i[idx].append([float(x1), float(y1), float(x2), float(y2), float(cls0)])
    return {
        k: (np.asarray(v, dtype=np.float64) if v else np.zeros((0, 5), dtype=np.float64))
        for k, v in by_i.items()
    }


def _dts_dict_to_compact_arr(dts: dict[int, np.ndarray], max_det: int = 300) -> np.ndarray:
    """Convert dict[1-based idx -> (D, 6)] to float32 (N_det, 7): [img_id_1idx, x1, y1, w, h, score, cat_id_1idx]."""
    chunks = []
    for iid in sorted(dts.keys()):
        arr = dts[iid]
        if arr.shape[0] == 0:
            continue
        if arr.shape[0] > max_det:
            arr = arr[np.argsort(-arr[:, 4])[:max_det]]
        n = arr.shape[0]
        c = np.empty((n, 7), dtype=np.float32)
        c[:, 0] = float(iid)
        c[:, 1] = arr[:, 0]
        c[:, 2] = arr[:, 1]
        c[:, 3] = np.maximum(0.0, arr[:, 2] - arr[:, 0])
        c[:, 4] = np.maximum(0.0, arr[:, 3] - arr[:, 1])
        c[:, 5] = arr[:, 4]
        c[:, 6] = arr[:, 5] + 1.0
        chunks.append(c)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 7), dtype=np.float32)


def _eval_coco_ap(dts: dict[int, np.ndarray], vkey: str = "dev") -> float:
    dt_arr = _dts_dict_to_compact_arr(dts)
    _, out = P._eval_compact_worker((vkey, vkey, dt_arr))
    return float(out["primary_ap"])


def _size_bucket(box: np.ndarray, R: int) -> str:
    # Scale-normalized to 640px so AntMoving/TiROD/BDD buckets are directly comparable
    scale = 640.0 / float(R)
    area = max(0.0, (box[2] - box[0]) * scale) * max(0.0, (box[3] - box[1]) * scale)
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def _analyze_candidate_pool(
    dts: dict[int, np.ndarray],
    gt_by_img: dict[int, np.ndarray],
    R: int,
    conf_thr: float = 0.20,
) -> dict[str, Any]:
    """Compute TP, Loc-OK/Cls-Wrong, Cls-OK/Loc-Drift, FP, and S/M/L GT recall."""
    n_gt_tot = 0
    n_gt_hit = 0
    gt_sz_tot = {"small": 0, "medium": 0, "large": 0}
    gt_sz_hit = {"small": 0, "medium": 0, "large": 0}
    n_tp = n_loc_ok_cls_bad = n_cls_ok_loc_drift = n_fp = 0

    for iid, gt in gt_by_img.items():
        dt_all = dts.get(iid, np.zeros((0, 6), dtype=np.float64))
        dt = dt_all[dt_all[:, 4] >= conf_thr] if dt_all.shape[0] else dt_all
        n_g = gt.shape[0]
        n_gt_tot += n_g
        for gi in range(n_g):
            gt_sz_tot[_size_bucket(gt[gi, :4], R)] += 1
        if n_g == 0:
            n_fp += dt.shape[0]
            continue
        if dt.shape[0] == 0:
            continue

        order = np.argsort(-dt[:, 4])
        dt = dt[order]
        ious = IR._box_iou_matrix(dt[:, :4], gt[:, :4])  # (D, G)
        matched_gt = np.zeros(n_g, dtype=bool)
        for di in range(dt.shape[0]):
            c_pred = int(dt[di, 5])
            best_g = int(np.argmax(ious[di]))
            best_iou = float(ious[di, best_g])
            same_cls_mask = (gt[:, 4].astype(int) == c_pred) & (~matched_gt)
            if np.any(same_cls_mask):
                sc_ious = np.where(same_cls_mask, ious[di], -1.0)
                sg = int(np.argmax(sc_ious))
                siou = float(sc_ious[sg])
            else:
                sg, siou = -1, 0.0

            if siou >= 0.50:
                matched_gt[sg] = True
                n_tp += 1
                n_gt_hit += 1
                gt_sz_hit[_size_bucket(gt[sg, :4], R)] += 1
            elif best_iou >= 0.50 and int(gt[best_g, 4]) != c_pred:
                n_loc_ok_cls_bad += 1
            elif 0.30 <= siou < 0.50:
                n_cls_ok_loc_drift += 1
            else:
                n_fp += 1

    return {
        "n_gt": n_gt_tot,
        "recall_all": round(n_gt_hit / max(n_gt_tot, 1), 4),
        "recall_small": round(gt_sz_hit["small"] / max(gt_sz_tot["small"], 1), 4) if gt_sz_tot["small"] else None,
        "recall_medium": round(gt_sz_hit["medium"] / max(gt_sz_tot["medium"], 1), 4) if gt_sz_tot["medium"] else None,
        "recall_large": round(gt_sz_hit["large"] / max(gt_sz_tot["large"], 1), 4) if gt_sz_tot["large"] else None,
        "n_gt_by_size": gt_sz_tot,
        "n_tp": n_tp,
        "n_loc_ok_cls_wrong": n_loc_ok_cls_bad,
        "n_cls_ok_loc_drift": n_cls_ok_loc_drift,
        "n_pure_fp": n_fp,
        "precision": round(n_tp / max(n_tp + n_loc_ok_cls_bad + n_cls_ok_loc_drift + n_fp, 1), 4),
    }


def _fuse_wbf(
    states: list[str],
    s_dts: dict[str, dict[int, np.ndarray]],
    iids: list[int],
    decorrelated: bool = False,
    min_eff_support: float = 1.6,
    min_wbf_score: float = 0.15,
) -> dict[int, np.ndarray]:
    """Fuse multi-state teacher outputs via naive WBF or family-decorrelated effective support."""
    cl_by_img = IR.cluster_multistate_detections(states, s_dts, iids, iou_thr=0.55, min_conf=0.05)
    # Precompute inverse-family-size weights so 3 stat teachers sum to <= 1.0 family weight!
    fam_counts: dict[str, int] = {}
    for st in states:
        fam = TEACHER_FAMILIES.get(st, "other")
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
    st_w = [1.0 / fam_counts[TEACHER_FAMILIES.get(st, "other")] for st in states]

    out: dict[int, np.ndarray] = {}
    for iid in iids:
        rows = []
        for cl in cl_by_img.get(iid, []):
            mem = cl["members"]
            supp = len(mem)
            if decorrelated:
                # Family-decorrelated weighted score & effective independent support
                fams_present: dict[str, list[tuple[np.ndarray, float]]] = {}
                for si, (box, sc) in mem.items():
                    fam = TEACHER_FAMILIES.get(states[si], "other")
                    fams_present.setdefault(fam, []).append((box, float(sc)))
                n_fams = len(fams_present)
                # Within each family take mean score; across families average weighted boxes
                fam_scores = [float(np.mean([sc for _, sc in lst])) for lst in fams_present.values()]
                n_tot_fams = len(fam_counts)
                # Effective support: number of distinct agreeing intervention families + mild bonus for high score
                eff_supp = float(n_fams)
                w_sum = 0.0
                box_acc = np.zeros(4, dtype=np.float64)
                for si, (box, sc) in mem.items():
                    wi = st_w[si] * float(sc)
                    box_acc += wi * box
                    w_sum += wi
                box_f = box_acc / max(w_sum, 1e-8)
                # Decorrelated confidence: sum of family mean scores / total families (calibrated by sqrt(n_fams))
                dec_sc = float(sum(fam_scores) / max(n_tot_fams, 1)) * math.sqrt(max(n_fams, 1) / 2.0)
                dec_sc = min(0.99, dec_sc)
                if eff_supp >= min_eff_support or max(fam_scores) >= 0.45:
                    if dec_sc >= min_wbf_score * 0.5:
                        rows.append([box_f[0], box_f[1], box_f[2], box_f[3], dec_sc, float(cl["cls"])])
            else:
                wbf_s = float(cl["wbf_score"])
                if supp >= 2 and wbf_s >= min_wbf_score:
                    bx = cl["wbf_box"]
                    rows.append([bx[0], bx[1], bx[2], bx[3], wbf_s, float(cl["cls"])])
        out[iid] = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 6), dtype=np.float64)
    return out


def _diagnostic_oracle_from_union(
    states: list[str],
    s_dts: dict[str, dict[int, np.ndarray]],
    gt_by_img: dict[int, np.ndarray],
    iids: list[int],
) -> dict[int, np.ndarray]:
    """OFFLINE DIAGNOSTIC ONLY: keep only candidate boxes from teacher union that match dev GT (IoU>=0.5, same cls)."""
    cl_by_img = IR.cluster_multistate_detections(states, s_dts, iids, iou_thr=0.55, min_conf=0.05)
    out: dict[int, np.ndarray] = {}
    for iid in iids:
        gt = gt_by_img[iid]
        rows = []
        if gt.shape[0] > 0:
            for cl in cl_by_img.get(iid, []):
                bx = np.asarray(cl["wbf_box"], dtype=np.float64)[None, :]
                c = int(cl["cls"])
                same = gt[gt[:, 4].astype(int) == c]
                if same.shape[0] == 0:
                    continue
                ious = IR._box_iou_matrix(bx, same[:, :4])[0]
                if float(ious.max()) >= 0.50:
                    max_sc = max(float(sc) for _, sc in cl["members"].values())
                    rows.append([bx[0, 0], bx[0, 1], bx[0, 2], bx[0, 3], max_sc, float(c)])
        out[iid] = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 6), dtype=np.float64)
    return out


def _teacher_fp_correlation(
    states: list[str],
    s_dts: dict[str, dict[int, np.ndarray]],
    gt_by_img: dict[int, np.ndarray],
    iids: list[int],
    conf_thr: float = 0.20,
) -> tuple[np.ndarray, float]:
    """Compute pairwise teacher FP overlap correlation matrix R and effective independent teacher count n_eff."""
    K = len(states)
    fp_by_st: list[dict[int, np.ndarray]] = []
    for st in states:
        d_fp: dict[int, np.ndarray] = {}
        for iid in iids:
            arr = s_dts[st][iid]
            dt = arr[arr[:, 4] >= conf_thr] if arr.shape[0] else arr
            gt = gt_by_img[iid]
            if dt.shape[0] == 0:
                d_fp[iid] = np.zeros((0, 6), dtype=np.float64)
                continue
            if gt.shape[0] == 0:
                d_fp[iid] = dt
                continue
            ious = IR._box_iou_matrix(dt[:, :4], gt[:, :4])
            is_tp = np.zeros(dt.shape[0], dtype=bool)
            for di in range(dt.shape[0]):
                same = (gt[:, 4].astype(int) == int(dt[di, 5]))
                if np.any(same) and float(ious[di, same].max()) >= 0.50:
                    is_tp[di] = True
            d_fp[iid] = dt[~is_tp]
        fp_by_st.append(d_fp)

    R_mat = np.eye(K, dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, K):
            inter = union = 0
            for iid in iids:
                a, b = fp_by_st[i][iid], fp_by_st[j][iid]
                if a.shape[0] == 0 and b.shape[0] == 0:
                    continue
                if a.shape[0] == 0 or b.shape[0] == 0:
                    union += a.shape[0] + b.shape[0]
                    continue
                pairs, _ = E4.greedy_match_same_class(a, b, iou_thr=0.50)
                m = len(pairs)
                inter += m
                union += a.shape[0] + b.shape[0] - m
            jacc = float(inter / max(union, 1))
            R_mat[i, j] = R_mat[j, i] = round(jacc, 4)
    w = np.ones(K, dtype=np.float64) / K
    n_eff = float((w.sum() ** 2) / max(float(w @ R_mat @ w), 1e-8))
    return R_mat, round(n_eff, 3)


def run_teacher_diagnostic(
    ckpt_path: str,
    dataset_name: str,
    max_dev_imgs: int = 256,
    protocol_seed: int = 20261218,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]

    model, meta = load_trained_cross_family(ckpt_path, device, classes_hint=classes)
    family = str(meta["family"])
    spec = meta["spec"]
    obs_layers = list(spec["obs_layers"])
    act_layers = list(spec["act_layers"])
    m1, m2 = act_layers[0], act_layers[1]
    R = int(meta["imgsz"])
    condition = meta["args"].get("condition", "rgb_full")
    suite = ECF.DATASET_SUITES[dataset_name]

    print(f"\n================ P0 TEACHER-POOL ORACLE DIAGNOSTIC: {family} on {dataset_name} (R={R}, N_dev<={max_dev_imgs}) ================", flush=True)
    full_w_snap = V2._snapshot_full_weights(model)
    full_bn_snap = ES._snapshot_bn_full(model)
    ckpt_bn = P._ckpt_bn_state(model, obs_layers)

    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_ref_split"]),
        key=lambda r: r["image_id"],
    )
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(192, max(64, len(all_src_ref) - 64))
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    W0, H0 = int(float(src_ref_rows[0]["width"])), int(float(src_ref_rows[0]["height"]))
    g0 = S.letterbox_geometry(W0, H0, R)
    cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(src_ref_rows, R)
    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    src_state = P._stats_to_state(src_stats, obs_layers)
    W_fisher = P._fisher_weights(src_stats, obs_layers, "fisher")
    W_joint = P._stack_layers(W_fisher, obs_layers)
    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    A3_phys = {ln: A_phys[ln][:, P.AX3] for ln in obs_layers}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, obs_layers)
    B_unlab, _, _ = ES.compute_unlabeled_nuisance_raw(model, x_ref, m_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    QB_joint, _ = P._orthonormal_basis(W_joint[:, None] * P._stack_layers(B_unlab, obs_layers), energy=0.90, max_rank=8)
    del ds_ref, x_ref, m_ref
    gc.collect()

    out_targets: dict[str, Any] = {}
    for tspec in suite["target_specs"]:
        tname = tspec["name"]
        # Focus diagnostic on real domains (+ key severe shift)
        if tspec.get("synthetic_scale") is not None or tspec.get("stress_mode") is not None:
            continue
        cfilt = tspec.get("col_filter")
        if tspec.get("calib_split") is not None:
            cal_all = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["calib_split"], cfilt)
        else:
            full_t = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
            cal_all, _, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=protocol_seed, calib_frac=0.5)
        dev_rows = P._sample_deterministic(cal_all, min(max_dev_imgs, len(cal_all)), protocol_seed)
        dev_rows = sorted(dev_rows, key=lambda r: r["image_id"])

        dev_ds = CachedTensorViewDataset(dev_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
        x_dev = dev_ds.arr.to(torch.float32) / 255.0
        del dev_ds
        imgs, gts = ground_truth_for(dev_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
        gt_by_img = _build_gt_by_img(imgs, gts, classes)
        P._init_coco_worker({"dev": (imgs, gts)}, classes, dataset_name)
        N = int(x_dev.shape[0])
        iids = list(range(1, N + 1))
        x_cal64 = x_dev[:min(64, N)].clone()

        # Fit target early-BN shift & physical inverse on x_cal64
        V2._restore_full_weights(model, full_w_snap)
        t_stats = exact_stats_multi_layer_single_pass(model, x_cal64, device, obs_layers, batch_size=min(eval_batch_size, 32))
        t_state = P._stats_to_state(t_stats, obs_layers)
        d_pool = {ln: t_state[ln] - src_state[ln] for ln in obs_layers}
        d_ckpt = {ln: t_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
        d_jw = W_joint * P._stack_layers(d_pool, obs_layers)
        u3 = P._solve_inversion(A3_joint_w, QB_joint, d_jw, use_oblique=True, lam_rel=0.05)
        inv_gains = IR._u3_to_inv_rgb_gains(u3)

        # Run ALL 11 teachers on x_dev
        s_dts: dict[str, dict[int, np.ndarray]] = {}
        bs_i = min(eval_batch_size, 16)

        V2._restore_full_weights(model, full_w_snap)
        s_dts["keep"] = V2._infer_all(model, family, nc, R, x_dev, device, bs_i)
        s_dts["geom_hflip"] = V2._unflip_dets_dict(V2._infer_all(model, family, nc, R, V2._hflip_content_tensor(x_dev, cbox), device, bs_i), cbox)
        s_dts["scale_125"] = _infer_multiscale_zoom(model, family, nc, R, cbox, x_dev, device, scale=1.25, eval_bs=max(4, bs_i // 2))
        s_dts["scale_150"] = _infer_multiscale_zoom(model, family, nc, R, cbox, x_dev, device, scale=1.50, eval_bs=max(4, bs_i // 2))

        y0, y1, x0, x1 = cbox
        s_dts["phys_inv"] = V2._infer_all(model, family, nc, R, IR._make_rgb_gain_transform(inv_gains)(x_dev.clone(), y0, y1, x0, x1), device, bs_i)
        s_dts["phys_sharp"] = V2._infer_all(model, family, nc, R, V2._apply_unsharp_contrast(x_dev, cbox, amount=0.65), device, bs_i)
        s_dts["phys_gamma"] = V2._infer_all(model, family, nc, R, _apply_dark_lift_gamma(x_dev, cbox, gamma=0.65), device, bs_i)

        P._apply_state_delta(model, ckpt_bn, {m1: 0.50 * d_ckpt[m1], m2: 0.50 * d_ckpt[m2]})
        s_dts["bn_a050"] = V2._infer_all(model, family, nc, R, x_dev, device, bs_i)

        V2._restore_full_weights(model, full_w_snap)
        ES.adapt_bn_sequential_online(model, full_bn_snap, x_cal64, alpha=0.50, device=device, batch_size=min(eval_batch_size, 32))
        s_dts["seq_a050"] = V2._infer_all(model, family, nc, R, x_dev, device, bs_i)

        V2._restore_full_weights(model, full_w_snap)
        DUA.adapt_dua_one_shot(model, x_cal64, device, dua_batch_size=4)
        s_dts["dua_n64"] = V2._infer_all(model, family, nc, R, x_dev, device, bs_i)

        V2._restore_full_weights(model, full_w_snap)
        ES.adapt_tent_or_sar_one_shot(model, family, nc, x_cal64, device, method="tent", batch_size=4)
        s_dts["grad_tent"] = V2._infer_all(model, family, nc, R, x_dev, device, bs_i)
        V2._restore_full_weights(model, full_w_snap)

        all_states = list(s_dts.keys())
        states_4s = ["keep", "bn_a050", "dua_n64", "phys_inv"]
        states_8s = ["keep", "bn_a050", "seq_a050", "dua_n64", "phys_inv", "phys_sharp", "geom_hflip", "grad_tent"]
        states_sf = ["keep", "seq_a050", "phys_sharp", "phys_gamma", "geom_hflip", "scale_125", "scale_150", "grad_tent"]
        states_scale_only = ["keep", "geom_hflip", "scale_125", "scale_150"]

        # 1. Individual teacher AP + error breakdown
        indiv = {}
        for st in all_states:
            ap = _eval_coco_ap(s_dts[st], "dev")
            ana = _analyze_candidate_pool(s_dts[st], gt_by_img, R, conf_thr=0.20)
            indiv[st] = {"ap50_95": round(ap, 2), **ana}

        # 2. Fused teacher variants + diagnostic Oracle ceilings
        fusions = {
            "fuse_4s_naive": _fuse_wbf(states_4s, s_dts, iids, decorrelated=False),
            "fuse_8s_naive": _fuse_wbf(states_8s, s_dts, iids, decorrelated=False),
            "fuse_11s_naive": _fuse_wbf(all_states, s_dts, iids, decorrelated=False),
            "fuse_11s_decorr": _fuse_wbf(all_states, s_dts, iids, decorrelated=True),
            "fuse_sf_decorr": _fuse_wbf(states_sf, s_dts, iids, decorrelated=True),
            "fuse_scale_geom": _fuse_wbf(states_scale_only, s_dts, iids, decorrelated=True),
            "oracle_4s_union": _diagnostic_oracle_from_union(states_4s, s_dts, gt_by_img, iids),
            "oracle_8s_union": _diagnostic_oracle_from_union(states_8s, s_dts, gt_by_img, iids),
            "oracle_11s_union": _diagnostic_oracle_from_union(all_states, s_dts, gt_by_img, iids),
            "oracle_sf_union": _diagnostic_oracle_from_union(states_sf, s_dts, gt_by_img, iids),
        }
        fused_res = {}
        for fn, fdts in fusions.items():
            ap = _eval_coco_ap(fdts, "dev")
            ana = _analyze_candidate_pool(fdts, gt_by_img, R, conf_thr=0.15)
            fused_res[fn] = {"ap50_95": round(ap, 2), **ana}

        # 3. Pairwise FP correlation matrix & n_eff
        R_mat, n_eff_all = _teacher_fp_correlation(all_states, s_dts, gt_by_img, iids, conf_thr=0.20)
        _, n_eff_stat = _teacher_fp_correlation(["bn_a050", "seq_a050", "dua_n64"], s_dts, gt_by_img, iids, conf_thr=0.20)
        _, n_eff_orth = _teacher_fp_correlation(["keep", "seq_a050", "phys_gamma", "geom_hflip", "scale_150", "grad_tent"], s_dts, gt_by_img, iids, conf_thr=0.20)

        keep_ap = indiv["keep"]["ap50_95"]
        out_targets[tname] = {
            "n_dev_imgs": N,
            "keep_ap": keep_ap,
            "individual_teachers": indiv,
            "fused_and_oracles": fused_res,
            "fp_corr_states": all_states,
            "fp_corr_matrix": R_mat.tolist(),
            "n_eff_all11": n_eff_all,
            "n_eff_stat3": n_eff_stat,
            "n_eff_orth6": n_eff_orth,
        }
        print(
            f"  [{tname:18s}] N={N:3d} keep={keep_ap:5.2f}% | "
            f"s125={indiv['scale_125']['ap50_95']:5.2f} s150={indiv['scale_150']['ap50_95']:5.2f} gam={indiv['phys_gamma']['ap50_95']:5.2f} seq={indiv['seq_a050']['ap50_95']:5.2f} | "
            f"f4={fused_res['fuse_4s_naive']['ap50_95']:5.2f} f11_dec={fused_res['fuse_11s_decorr']['ap50_95']:5.2f} sf_dec={fused_res['fuse_sf_decorr']['ap50_95']:5.2f} | "
            f"OR4={fused_res['oracle_4s_union']['ap50_95']:5.2f} OR11={fused_res['oracle_11s_union']['ap50_95']:5.2f} | "
            f"recS: kp={indiv['keep']['recall_small']} -> OR11={fused_res['oracle_11s_union']['recall_small']} | n_eff(stat3={n_eff_stat:.2f}, orth6={n_eff_orth:.2f})",
            flush=True,
        )
        del x_dev, x_cal64
        gc.collect()

    return {
        "protocol_version": "p0_teacher_pool_oracle_diag_v1",
        "family": family,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "elapsed_sec": round(time.time() - t0, 1),
        "targets": out_targets,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=list(ECF.DATASET_SUITES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_dev_imgs", type=int, default=256)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    args = ap.parse_args()
    res = run_teacher_diagnostic(args.ckpt, args.dataset, max_dev_imgs=args.max_dev_imgs, eval_batch_size=args.eval_batch_size)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[SAVED P0 TEACHER DIAG] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
