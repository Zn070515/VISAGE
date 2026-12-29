#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""VISAGE v3 · E3: Functional Reachability & Subspace Geometry Audit (+ E5 Closed-Form Preview).

Quantifies the 4th pillar of VISAGE v3 (`Functional Reachability`) across parameter
subspaces (`bn_affine`, `neck_fpn`, `cls_head`, `reg_head`, `lora_r4`, `lora_r8`, `lora_r16`):
  1. Exact per-batch recovery Jacobian operator `A_r = J_r U` and Johnson-Lindenstrauss
     source preservation Jacobian operator `A_p = J_p U` in low-dim orthonormal basis `U in R^{P x k}`.
  2. Singular spectra, effective ranks, and Björck-Golub principal angles `cos(theta_i)`
     measuring geometric conflict between Recovery Space and Preservation Space.
  3. Exact Functional Reachability Index `FRI(S, eps)` solved via closed-form damped
     constrained least-squares in `R^k` across preservation budgets `eps in {0.05, 0.15, 0.30, 0.50}`.
  4. Empirical E5 Preview: applies the closed-form 1-step Functional Inverse Control update
     `delta_theta = eta * U v*(lam)` directly to model weights (ZERO AdamW!) and evaluates
     real COCO target dAP and source dAP.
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
from visage.cross_family import batch_to_frcnn_inputs, load_trained_cross_family, predict_dets_compact_adapter
from visage.v26_primitives import TV_FAMILIES, YOLO_FAMILIES, infer_native_multiscale
from train_pilot import ground_truth_for
from bdd100k_eval_suite import CachedTensorViewDataset
import prbn_gate0 as P
import exp5_blind_validation as E5
import eval_span_ctta as SC
import eval_ctta_v2_ablation as C2
import eval_visage_v2_breakthrough as V2
import eval_visage_v25_decorr_lora as V25
import diag_v26_multiscale_and_dualchan as D26
import eval_visage_v26b_hp_pilot as V26B
from v3_e1_tomography import resolve_v3_domains


# =============================================================================
# 1. Cross-Family Parameter Subspace Selectors
# =============================================================================

def select_named_subspace(
    model: nn.Module,
    family: str,
    subspace_name: str,
) -> tuple[list[nn.Parameter], Any]:
    """Enable `requires_grad=True` ONLY on the requested parameter subspace and return (params, lora_handle)."""
    for p in model.parameters():
        p.requires_grad_(False)

    if subspace_name.startswith("lora_r"):
        rank = int(subspace_name.split("lora_r")[1])
        pg, patched = V2._select_param_groups(model, family, "lora_merged", 1e-3, 2e-4, lora_rank=rank)
        params = [p for g in pg for p in g["params"]]
        return params, patched

    selected: list[nn.Parameter] = []
    if subspace_name == "bn_affine":
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                if m.weight is not None:
                    m.weight.requires_grad_(True)
                    selected.append(m.weight)
                if m.bias is not None:
                    m.bias.requires_grad_(True)
                    selected.append(m.bias)
        return selected, None

    for name, p in model.named_parameters():
        nl = name.lower()
        keep = False
        if subspace_name == "neck_fpn":
            if family in TV_FAMILIES:
                keep = ("backbone.fpn" in nl)
            elif family in YOLO_FAMILIES:
                # YOLO11 neck blocks 11..22
                parts = name.split(".")
                if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
                    keep = 11 <= int(parts[1]) <= 22
            elif family == "rtdetr_l":
                parts = name.split(".")
                if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
                    keep = 10 <= int(parts[1]) <= 27
        elif subspace_name == "cls_head":
            if family in TV_FAMILIES:
                keep = ("cls_score" in nl) or ("classification_head" in nl) or ("cls_logits" in nl)
            elif family in YOLO_FAMILIES:
                keep = ("cv3" in nl)
            elif family == "rtdetr_l":
                keep = ("score_head" in nl) or ("enc_score_head" in nl)
        elif subspace_name == "reg_head":
            if family in TV_FAMILIES:
                keep = ("bbox_pred" in nl) or ("regression_head" in nl) or ("bbox_regression" in nl)
            elif family in YOLO_FAMILIES:
                keep = ("cv2" in nl)
            elif family == "rtdetr_l":
                keep = ("bbox_head" in nl) or ("enc_bbox_head" in nl)
        if keep:
            p.requires_grad_(True)
            selected.append(p)
    return selected, None


def _flatten_grads(params: list[nn.Parameter]) -> torch.Tensor:
    parts = []
    for p in params:
        if p.grad is None:
            parts.append(torch.zeros(p.numel(), dtype=torch.float32))
        else:
            parts.append(p.grad.detach().float().reshape(-1).cpu())
    return torch.cat(parts, dim=0) if parts else torch.zeros(0, dtype=torch.float32)


def _apply_flat_delta(params: list[nn.Parameter], delta_cpu: torch.Tensor) -> None:
    off = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.data.add_(delta_cpu[off:off + n].view_as(p).to(p.device, dtype=p.dtype))
            off += n


# =============================================================================
# 2. Subspace Geometry, Principal Angles & Closed-Form Functional Reachability
# =============================================================================

def _effective_rank_sv(s: np.ndarray) -> float:
    s = np.asarray(s, dtype=np.float64)
    s = s[s > 1e-12]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(math.exp(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0)))))


def analyze_subspace_reachability(
    G_r: np.ndarray,   # (m_r, P) per-batch recovery loss gradients
    G_p: np.ndarray,   # (m_p, P) per-projection source preservation gradients
    r_vals: np.ndarray, # (m_r,) current recovery loss values (target reduction r* = alpha * r_vals)
    k_max: int = 32,
    eps_grid: tuple[float, ...] = (0.05, 0.15, 0.30, 0.50),
) -> dict[str, Any]:
    """Compute orthonormal basis U in R^{P x k}, projected Jacobians A_r = J_r U & A_p = J_p U,
    Björck-Golub principal angles, and exact Functional Reachability Index FRI(eps)."""
    m_r, P = G_r.shape
    m_p = G_p.shape[0]
    if P == 0 or m_r == 0 or m_p == 0:
        return {"valid": False, "n_params": int(P)}

    # Normalize row scales only when building the spanning basis U (keep exact scales in A_r, A_p!)
    rn = np.linalg.norm(G_r, axis=1, keepdims=True)
    pn = np.linalg.norm(G_p, axis=1, keepdims=True)
    G_r_unit = G_r / np.maximum(rn, 1e-9)
    G_p_unit = G_p / np.maximum(pn, 1e-9)
    M_union = np.vstack([G_r_unit, G_p_unit]).astype(np.float64)  # (m_r + m_p, P)

    # Thin SVD on (m_tot x P) without ever forming (P x P) matrix!
    # Gram matrix K_gram = M_union @ M_union.T is tiny (<= 64 x 64)!
    K_gram = M_union @ M_union.T
    eigvals, eigvecs = np.linalg.eigh(K_gram)
    ord_idx = np.argsort(-eigvals)
    eigvals = eigvals[ord_idx]
    eigvecs = eigvecs[:, ord_idx]
    keep = eigvals > 1e-9
    k = min(k_max, int(keep.sum()))
    if k < 2:
        return {"valid": False, "n_params": int(P), "rank_k": int(k)}

    # Orthonormal basis U: (P, k)
    U = (M_union.T @ eigvecs[:, :k]) / np.sqrt(eigvals[:k])[None, :]
    # Re-orthogonalize U via thin QR (on tiny k columns) for machine-precision orthonormality
    U, _ = np.linalg.qr(U, mode="reduced")  # (P, k)

    # Projected exact Jacobian operators in R^k:
    # Note: recovery target is reducing loss by r* = -r_target (so J_r Delta_theta = -r_target)
    A_r = G_r.astype(np.float64) @ U  # (m_r, k)
    A_p = G_p.astype(np.float64) @ U  # (m_p, k)

    _, s_r, vt_r = np.linalg.svd(A_r, full_matrices=False)
    _, s_p, vt_p = np.linalg.svd(A_p, full_matrices=False)

    # Principal angles between top-d recovery subspace and top-d preservation subspace
    d_ang = min(8, int((s_r > 1e-9).sum()), int((s_p > 1e-9).sum()))
    if d_ang >= 1:
        Q_r = vt_r[:d_ang].T  # (k, d_ang)
        Q_p = vt_p[:d_ang].T  # (k, d_ang)
        cos_angles = np.clip(np.linalg.svd(Q_r.T @ Q_p, compute_uv=False), 0.0, 1.0)
        mean_cos = float(np.mean(cos_angles))
        max_cos = float(np.max(cos_angles))
        # Alignment of mean recovery gradient with preservation subspace
        gbar = A_r.mean(axis=0)
        gbar_norm = float(np.linalg.norm(gbar))
        proj_p = Q_p @ (Q_p.T @ gbar)
        mean_grad_conflict = float(np.linalg.norm(proj_p) / max(gbar_norm, 1e-12))
    else:
        cos_angles = np.zeros(0)
        mean_cos = max_cos = mean_grad_conflict = 0.0

    # Exact Functional Reachability Index (FRI):
    # Target decrease r* = -0.25 * r_vals (25% local linearized loss reduction)
    r_star = -0.25 * np.maximum(r_vals.astype(np.float64), 1e-4)
    r_star_norm2 = float(np.sum(r_star ** 2))
    Hr = A_r.T @ A_r  # (k, k)
    Hp = A_p.T @ A_p  # (k, k)
    rhs = A_r.T @ r_star
    tr_r = float(np.trace(Hr))
    mu = max(1e-6, 1e-2 * tr_r / k)

    # Unconstrained optimum (lam = 0) gives baseline preservation drift norm ||A_p v0||_2
    v0 = np.linalg.solve(Hr + mu * np.eye(k), rhs)
    p_drift_uncon = float(np.linalg.norm(A_p @ v0))
    fri_uncon = float(np.clip(1.0 - float(np.sum((A_r @ v0 - r_star) ** 2)) / max(r_star_norm2, 1e-12), 0.0, 1.0))

    # Solve exact constrained QCQP via bisection on Lagrange multiplier lam >= 0:
    #   min_v ||A_r v - r*||^2 + lam ||A_p v||^2 + mu ||v||^2   s.t.  ||A_p v|| <= eps * p_drift_uncon
    fri_by_eps: dict[str, dict[str, float]] = {}
    v_ctrl_solutions: dict[str, np.ndarray] = {}
    tr_p = max(float(np.trace(Hp)), 1e-12)
    lam_scale = max(tr_r / tr_p, 1.0)
    for eps in eps_grid:
        target_p = float(eps) * max(p_drift_uncon, 1e-12)
        v_best = v0
        if p_drift_uncon > target_p:
            # Find upper bracket hi where ||A_p v(hi)|| <= target_p
            lo, hi = 0.0, lam_scale
            for _ in range(30):
                vh = np.linalg.solve(Hr + hi * Hp + mu * np.eye(k), rhs)
                if float(np.linalg.norm(A_p @ vh)) <= target_p:
                    v_best = vh
                    break
                lo = hi
                hi *= 4.0
            # Bisect between lo and hi
            for _ in range(36):
                mid = math.sqrt(lo * hi) if lo > 0.0 else 0.5 * hi
                vm = np.linalg.solve(Hr + mid * Hp + mu * np.eye(k), rhs)
                pm = float(np.linalg.norm(A_p @ vm))
                if pm > target_p:
                    lo = mid
                else:
                    hi = mid
                    v_best = vm
        res_err2 = float(np.sum((A_r @ v_best - r_star) ** 2))
        fri_val = float(np.clip(1.0 - res_err2 / max(r_star_norm2, 1e-12), 0.0, 1.0))
        fri_by_eps[f"eps_{eps:.2f}"] = {
            "fri": round(fri_val, 4),
            "rel_p_drift": round(float(np.linalg.norm(A_p @ v_best)) / max(p_drift_uncon, 1e-12), 4),
            "v_norm": round(float(np.linalg.norm(v_best)), 5),
        }
        v_ctrl_solutions[f"eps_{eps:.2f}"] = v_best

    return {
        "valid": True,
        "n_params": int(P),
        "basis_k": int(k),
        "erank_Jr": round(_effective_rank_sv(s_r), 3),
        "erank_Jp": round(_effective_rank_sv(s_p), 3),
        "top_sv_Jr": round(float(s_r[0]), 5) if s_r.size else 0.0,
        "top_sv_Jp": round(float(s_p[0]), 5) if s_p.size else 0.0,
        "mean_rec_grad_norm": round(float(np.mean(rn)), 5),
        "principal_angles_cos_mean": round(mean_cos, 4),
        "principal_angles_cos_max": round(max_cos, 4),
        "mean_grad_conflict_cos": round(mean_grad_conflict, 4),
        "fri_unconstrained": round(fri_uncon, 4),
        "fri_by_eps": fri_by_eps,
        "_U": U,
        "_v_solutions": v_ctrl_solutions,
        "_v0": v0,
    }


def _extract_e3_preservation_tensors(
    model: nn.Module,
    family: str,
    xb: torch.Tensor,
    nc: int,
    R: int,
) -> list[torch.Tensor]:
    """Differentiable source preservation functional outputs covering backbone, FPN, AND cls/reg heads."""
    outs = C2._extract_source_anchor_tensor(model, family, xb, nc)
    if family in ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t"):
        # Add deterministic-grid RoI head outputs so cls_head & reg_head also have exact J_p gradients!
        prev_train = model.training
        model.eval()
        try:
            imgs, _ = model.transform([xb[i] for i in range(xb.shape[0])], None)
            feats = model.backbone(imgs.tensors)
            B = xb.shape[0]
            # 4x4 fixed grid of overlapping regions covering the image (zero RPN index jitter)
            step = float(R) / 4.0
            grid = []
            for gy in range(4):
                for gx in range(4):
                    x1 = max(0.0, gx * step - 0.15 * step)
                    y1 = max(0.0, gy * step - 0.15 * step)
                    x2 = min(float(R), (gx + 1) * step + 0.15 * step)
                    y2 = min(float(R), (gy + 1) * step + 0.15 * step)
                    grid.append([x1, y1, x2, y2])
            grid_t = torch.tensor(grid, device=xb.device, dtype=torch.float32)
            proposals = [grid_t for _ in range(B)]
            box_feats = model.roi_heads.box_roi_pool(feats, proposals, imgs.image_sizes)
            box_feats = model.roi_heads.box_head(box_feats)
            cls_logits, box_reg = model.roi_heads.box_predictor(box_feats)
            outs = list(outs) + [cls_logits, box_reg]
        finally:
            if prev_train:
                model.train()
    return outs


def _compute_det_loss_single_batch(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    xb: torch.Tensor,
    pl_b: list[np.ndarray],
    device: torch.device,
    use_bf16: bool,
) -> torch.Tensor | None:
    is_yolo = family in YOLO_FAMILIES
    is_tv = family in TV_FAMILIES
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        if is_yolo or family == "rtdetr_l":
            b_in = V26B._pack_norm(pl_b, R, device)
            if b_in is None:
                return None
            b_in["img"] = xb
            lv, _ = model(b_in)
            return lv.sum() / max(xb.shape[0], 1)
        elif is_tv:
            b_in = V26B._pack_norm(pl_b, R, torch.device("cpu"))
            if b_in is None:
                return None
            imgs_l, targets_l = batch_to_frcnn_inputs(
                {"img": xb.cpu(), "batch_idx": b_in["batch_idx"], "cls": b_in["cls"], "bboxes": b_in["bboxes"]},
                R, device,
            )
            return sum(model(imgs_l, targets_l).values())
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", choices=["bdd100k", "tirod"], required=True)
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--n_calib", type=int, default=48)
    ap.add_argument("--m_r", type=int, default=16, help="Number of target recovery batches for J_r")
    ap.add_argument("--m_p", type=int, default=24, help="Number of JL source preservation projections for J_p")
    ap.add_argument("--coco_workers", type=int, default=4)
    ap.add_argument("--protocol_seed", type=int, default=20261218)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_cfg = X.resolve_dataset(args.dataset, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)

    model, meta = load_trained_cross_family(args.ckpt, device=device, classes_hint=classes)
    family = str(meta["family"])
    R = int(meta["imgsz"])
    cond = meta["args"].get("condition", "rgb_full")
    is_yolo = family in YOLO_FAMILIES
    use_bf16 = (not is_yolo) and (device.type == "cuda")
    if is_yolo:
        SC._ensure_yolo_loss_args(model)

    dom_filter = args.domains
    if dom_filter is None:
        dom_filter = ["venue_night", "night_rainy"] if args.dataset == "bdd100k" else ["venue_low", "High_Fog"]

    bundle = resolve_v3_domains(args.dataset, R, cond, args.n_calib, protocol_seed=args.protocol_seed, domains_filter=dom_filter)
    ds_root = bundle["ds_root"]
    ann_loader = bundle["ann_loader"]

    # Source reference & eval packs
    ds_sref = CachedTensorViewDataset(bundle["src_ref_rows"][:32], ds_root, cond, R, brightness_scale=1.0, workers=8)
    x_src_ref = ds_sref.arr.to(torch.float32) / 255.0
    del ds_sref

    src_eval_imgs, src_eval_gts = ground_truth_for(bundle["src_eval_rows"], cond, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_eval_ds = CachedTensorViewDataset(bundle["src_eval_rows"], ds_root, cond, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}
    full_w_snap = V2._snapshot_full_weights(model)

    views_meta: dict[str, tuple[list[dict], list[dict]]] = {"src": (src_eval_imgs, src_eval_gts)}
    prepared = []
    for tsp in bundle["targets"]:
        dn = tsp["name"]
        ev_imgs, ev_gts = ground_truth_for(tsp["eval_rows"], cond, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
        views_meta[f"ev_{dn}"] = (ev_imgs, ev_gts)
        ev_id_map = {im["image_id"]: i + 1 for i, im in enumerate(ev_imgs)}
        prepared.append((dn, tsp["cal_rows"], tsp["eval_rows"], ev_imgs, ev_gts, ev_id_map))

    subspaces = ["bn_affine", "neck_fpn", "cls_head", "reg_head", "lora_r4", "lora_r8", "lora_r16"]
    print(f"\n================ VISAGE v3 · E3 FUNCTIONAL REACHABILITY: {family} on {args.dataset} ================", flush=True)

    with ProcessPoolExecutor(
        max_workers=min(max(1, args.coco_workers), 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, args.dataset),
    ) as coco_pool:
        V2._restore_full_weights(model, full_w_snap)
        dt_sb = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_base = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_sb)).result()

        dom_results: dict[str, Any] = {}
        for dn, cal_rows, ev_rows, ev_imgs, ev_gts, ev_id_map in prepared:
            d_t0 = time.time()
            ds_cal = CachedTensorViewDataset(cal_rows, ds_root, cond, R, brightness_scale=1.0, workers=8)
            x_tcal = ds_cal.arr.to(torch.float32) / 255.0
            del ds_cal
            iids = list(range(1, len(cal_rows) + 1))

            t_eval_ds = CachedTensorViewDataset(ev_rows, ds_root, cond, R, brightness_scale=1.0, workers=8)
            tgt_pack = {
                "loader": DataLoader(t_eval_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": ev_imgs, "gts": ev_gts, "ds": t_eval_ds,
            }
            V2._restore_full_weights(model, full_w_snap)
            dt_tb = predict_dets_compact_adapter(model, family, tgt_pack, ev_id_map, R, nc, device)
            _, tgt_base = coco_pool.submit(P._eval_compact_worker, ("tgt_base", f"ev_{dn}", dt_tb)).result()

            # Build unlabeled multi-scale recovery pseudo-targets (keep + nat_960 + nat_960_hflip)
            bs_i = 16 if is_yolo else 8
            ms_bs = 8 if is_yolo else 4
            keep_dts = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)
            dts_n960 = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=False, eval_bs=ms_bs)
            dts_n960_hf = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=True, eval_bs=ms_bs)
            w_rec = {"keep": 1.0, "nat_960": 1.0, "nat_960_hflip": 1.0}
            rec_wbf = D26._wbf_same_class_weighted({"keep": keep_dts, "nat_960": dts_n960, "nat_960_hflip": dts_n960_hf}, iids, w_rec)
            pl_rec = V26B._hp_sameclass_pseudo(rec_wbf, iids, keep_dts, is_yolo)
            active_idx = [i for i, a in enumerate(pl_rec) if a.shape[0] > 0]

            # Fixed random JL Rademacher directions for source preservation functional p(theta)
            subspace_reports: dict[str, Any] = {}
            e5_preview: dict[str, Any] = {}

            for sname in subspaces:
                V2._restore_full_weights(model, full_w_snap)
                params, lora_handle = select_named_subspace(model, family, sname)
                n_p = sum(p.numel() for p in params)
                if n_p == 0 or len(active_idx) < 4:
                    subspace_reports[sname] = {"valid": False, "n_params": int(n_p)}
                    if lora_handle:
                        V2.merge_and_detach_conv_lora(lora_handle)
                    continue

                try:
                    # 1. Collect per-batch recovery gradients G_r (m_r x P)
                    bs_g = 2
                    g_r_list, r_val_list = [], []
                    for bi in range(0, min(len(active_idx), args.m_r * bs_g), bs_g):
                        b_ids = active_idx[bi:bi + bs_g]
                        xb = x_tcal[b_ids].to(device, non_blocking=True)
                        pl_b = [pl_rec[i] for i in b_ids]
                        for p in params:
                            p.grad = None
                        loss = _compute_det_loss_single_batch(model, family, nc, R, xb, pl_b, device, use_bf16)
                        if loss is not None and bool(torch.isfinite(loss).item()):
                            loss.backward()
                            g_r_list.append(_flatten_grads(params).numpy())
                            r_val_list.append(float(loss.detach().item()))
                        del loss

                    # 2. Collect JL source preservation gradients G_p (m_p x P)
                    g_p_list = []
                    rng_jl = np.random.default_rng(12345)
                    model.eval()
                    for pi in range(args.m_p):
                        s0 = (pi * 4) % max(x_src_ref.shape[0] - 4, 1)
                        xb_s = x_src_ref[s0:s0 + 4].to(device, non_blocking=True)
                        for p in params:
                            p.grad = None
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            outs_s = _extract_e3_preservation_tensors(model, family, xb_s, nc, R)
                            # Project flattened source anchor outputs along deterministic Rademacher vector
                            proj_sum = torch.zeros((), device=device)
                            for ot in outs_s:
                                if not ot.requires_grad:
                                    continue
                                f = ot.float().reshape(-1)
                                stride = max(1, f.numel() // 8192)
                                fs = f[::stride]
                                rad = torch.from_numpy(
                                    rng_jl.choice([-1.0, 1.0], size=fs.numel()).astype(np.float32)
                                ).to(device) / math.sqrt(max(fs.numel(), 1))
                                proj_sum = proj_sum + (fs * rad).sum()
                        if proj_sum.requires_grad and bool(torch.isfinite(proj_sum).item()):
                            proj_sum.backward()
                            g_p_list.append(_flatten_grads(params).numpy())
                        del proj_sum, outs_s

                    if len(g_r_list) < 2 or len(g_p_list) < 2:
                        subspace_reports[sname] = {"valid": False, "n_params": int(n_p)}
                        continue

                    G_r = np.stack(g_r_list, axis=0)
                    G_p = np.stack(g_p_list, axis=0)
                    r_vals = np.array(r_val_list, dtype=np.float64)

                    res = analyze_subspace_reachability(G_r, G_p, r_vals, k_max=32)
                    U = res.pop("_U", None)
                    v_sols = res.pop("_v_solutions", None)
                    v0 = res.pop("_v0", None)
                    subspace_reports[sname] = res

                    # 3. Empirical E5 Preview on `lora_r8` and `bn_affine`:
                    #    Snapshot params IN-PLACE (preserving the exact same LoRA A matrix!),
                    #    apply 1-shot closed-form functional inverse control delta_theta = eta * U v*(eps=0.15),
                    #    and measure REAL COCO target & source AP!
                    if res.get("valid") and sname in ("lora_r8", "bn_affine") and U is not None and v_sols is not None:
                        v_ctrl = v_sols["eps_0.15"]
                        delta_raw = U @ v_ctrl
                        dn_norm = float(np.linalg.norm(delta_raw))
                        p0_sub = [p.detach().clone() for p in params]
                        for step_cap in (0.015, 0.05):
                            with torch.no_grad():
                                for p, p0 in zip(params, p0_sub):
                                    p.data.copy_(p0)
                            scale_s = min(1.0, step_cap / max(dn_norm, 1e-12))
                            _apply_flat_delta(params, torch.from_numpy((delta_raw * scale_s).astype(np.float32)))
                            dt_t = predict_dets_compact_adapter(model, family, tgt_pack, ev_id_map, R, nc, device)
                            dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                            _, tm = coco_pool.submit(P._eval_compact_worker, (f"cf_{sname}_t", f"ev_{dn}", dt_t)).result()
                            _, sm = coco_pool.submit(P._eval_compact_worker, (f"cf_{sname}_s", "src", dt_s)).result()
                            e5_preview[f"{sname}_cap{step_cap}"] = {
                                "step_cap": step_cap,
                                "tgt_ap": round(tm["primary_ap"], 3),
                                "src_ap": round(sm["primary_ap"], 3),
                                "d_tgt_pp": round(tm["primary_ap"] - tgt_base["primary_ap"], 3),
                                "d_src_pp": round(sm["primary_ap"] - src_base["primary_ap"], 3),
                            }
                        with torch.no_grad():
                            for p, p0 in zip(params, p0_sub):
                                p.data.copy_(p0)
                    del G_r, G_p, g_r_list, g_p_list
                finally:
                    if lora_handle:
                        V2.merge_and_detach_conv_lora(lora_handle)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                sr = subspace_reports[sname]
                if sr.get("valid"):
                    f15 = sr["fri_by_eps"]["eps_0.15"]["fri"]
                    print(
                        f"  [E3 {dn} | {sname:10s}] P={sr['n_params']:8d} k={sr['basis_k']:2d} | "
                        f"eRank(Jr/Jp)={sr['erank_Jr']:.2f}/{sr['erank_Jp']:.2f} | "
                        f"conflict_cos={sr['principal_angles_cos_mean']:.3f} (grad={sr['mean_grad_conflict_cos']:.3f}) | "
                        f"FRI(uncon)={sr['fri_unconstrained']:.3f} FRI(0.15)={f15:.3f}",
                        flush=True,
                    )

            dom_results[dn] = {
                "tgt_keep_ap": round(tgt_base["primary_ap"], 3),
                "src_keep_ap": round(src_base["primary_ap"], 3),
                "elapsed_sec": round(time.time() - d_t0, 1),
                "subspaces": subspace_reports,
                "e5_closed_form_preview": e5_preview,
            }
            del x_tcal, t_eval_ds, tgt_pack
            gc.collect()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "mode": "visage_v3_e3_reachability",
            "ckpt": args.ckpt,
            "dataset": args.dataset,
            "family": family,
            "imgsz": R,
            "nc": nc,
            "elapsed_sec": round(time.time() - t0, 1),
            "domains": dom_results,
        }, f, indent=2)
    print(f"[E3 DONE] saved {args.out} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
