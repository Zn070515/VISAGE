# -*- coding: utf-8 -*-
"""Gate 0 Feasibility & Falsification Benchmark for PR-BN v2
(Confounder-Aware Photometric Response Inversion in Local Fisher-Rao Geometry).

Zero retraining. Evaluates all 7 pre-registered hypotheses (H1-H7) and decisive falsification
controls across AntMoving (+), TiROD (-), and BDD100K (pure synth_055 + confounded venue_night):

  H1: Low-rank stability & out-of-sample linearity of source photometric response Jacobian A.
  H2: Luminance-matched semantic/scene/class-prior confounder subspace B geometry, principal
      angles theta(A, B), and real target-domain variance decomposition (R^2 by A, B, [A, B]).
      (B uses 1-to-1 luminance-matched class contrasts & within-luminance-quartile density/scale/
      texture contrasts so natural daytime brightness variation does NOT leak into B.)
  H3: Principal-angle conditioning vs inversion amplification (1 / sin(theta_min)).
  H4: Scale-invariant regularized oblique projection vs unregularized oblique (lam=0) & OLS
      under synthetic confounded shifts with finite N=32 sampling noise.
  H5: Decoupled multi-layer joint observation [model.0.bn, model.1.bn, model.2.cv1.bn] vs single
      layer (at identical scale-invariant relative ridge lam_rel), plus real-domain LOLO check.
  H6: End-to-end frozen-detector AP controls:
        - baseline
        - std_bn_a100 (standard single-layer BN replacement using d_ckpt = s_tgt - s_ckpt)
        - std_interp_a050_logvar (log-variance / geometric scalar interpolation alpha=0.50)
        - prbn_ortho (joint multi-layer Fisher-Rao orthogonal projection onto A)
        - prbn_v2_obl_l005 / l020 / capped (5-axis regularized oblique PR-BN v2)
        - prbn_v2_3axis_obl (non-collinear 3-axis [log_exposure, wb_rb, wb_gm] oblique PR-BN v2)
        - ctrl_matched_norm_scalar (exact Fisher norm match to prbn_v2_obl_capped along d_ckpt)
        - ctrl_matched_scalar_3ax (exact Fisher norm match to prbn_v2_3axis_obl along d_ckpt)
        - ctrl_random_subspace_3draw (3-draw average of random rank-5 subspace with matched norm)
        - ctrl_orth_complement (pure non-photometric residual (I - P_A) d_pool)
        - prbn_v2_3ax_m1_m2 vs std_bn_m1_m2 (multi-layer decoupled intervention test)
  H7: Local Fisher-Rao metric vs Euclidean metric vs z-score metric at identical scale-invariant
      relative ridge lam_rel (and lam_rel = 0).
"""
from __future__ import annotations
import os, sys, gc, json, time, math, argparse, collections, contextlib, io
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
cv2.setNumThreads(1)
torch.set_num_threads(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, sampling as S, external as X
from train_pilot import build_model, ground_truth_for
import bn_recalibration as BN
from bn_safety_observables import exact_stats_multi_layer_single_pass
from bdd100k_eval_suite import CachedTensorViewDataset, ScaledContentViewDataset, apply_content_brightness_scale

OBS_LAYERS = ["model.0.bn", "model.1.bn", "model.2.cv1.bn"]
BDD_SUP9 = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "traffic sign"]
PHOTO_NAMES = ["log_exposure", "log_contrast", "log_gamma", "wb_rb", "wb_gm"]
PHOTO_DELTAS = [0.25, 0.20, 0.20, 0.15, 0.15]
AX3 = [0, 3, 4]  # non-collinear physical basis: [log_exposure, wb_rb, wb_gm]
VAR_EPS = 1e-6


def _build_content_mask(rows: list[dict], R: int) -> torch.Tensor:
    """Boolean mask (N, 1, R, R) marking strictly unpadded letterbox content pixels."""
    N = len(rows)
    mask = torch.zeros((N, 1, R, R), dtype=torch.bool)
    for i, r in enumerate(rows):
        W, H = int(float(r["width"])), int(float(r["height"]))
        g = S.letterbox_geometry(W, H, R)
        oy, nh, ox, nw = g["oy"], g["nh"], g["ox"], g["nw"]
        mask[i, 0, oy:oy + nh, ox:ox + nw] = True
    return mask


def _apply_photometric_u(x_f32: torch.Tensor, mask: torch.Tensor, u: np.ndarray) -> torch.Tensor:
    """Apply physical photometric perturbation u=[log_exp, log_contrast, log_gamma, wb_rb, wb_gm]
    strictly inside the unpadded content region (leaving letterbox fill untouched).
    """
    u_exp, u_con, u_gam, u_rb, u_gm = [float(v) for v in u]
    out = x_f32.clone()
    m = mask
    m3 = m.expand_as(out)
    g_r = math.exp(u_exp + u_rb - 0.5 * u_gm)
    g_g = math.exp(u_exp + u_gm)
    g_b = math.exp(u_exp - u_rb - 0.5 * u_gm)
    gains = torch.tensor([g_r, g_g, g_b], dtype=torch.float32).view(1, 3, 1, 1)
    y = out * gains
    if abs(u_con) > 1e-8:
        mf = m.to(torch.float32)
        denom = mf.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        mean_c = (y * mf).sum(dim=(2, 3), keepdim=True) / denom
        y = mean_c + math.exp(u_con) * (y - mean_c)
    y = torch.clamp(y, 0.0, 1.0)
    if abs(u_gam) > 1e-8:
        gamma = math.exp(u_gam)
        y = torch.pow(torch.clamp(y, 1e-4, 1.0), gamma)
        y = torch.clamp(y, 0.0, 1.0)
    return torch.where(m3, y, out)


def _stats_to_state(stats_dict: dict, layers: list[str]) -> dict[str, np.ndarray]:
    """Convert {layer: (mean_t, var_t)} into float64 state vectors s_l = [mu; log(var + eps)]."""
    out = {}
    for ln in layers:
        m, v = stats_dict[ln]
        mu = m.detach().cpu().numpy().astype(np.float64)
        lv = np.log(np.maximum(v.detach().cpu().numpy().astype(np.float64), 0.0) + VAR_EPS)
        out[ln] = np.concatenate([mu, lv], axis=0)
    return out


def _ckpt_bn_state(model, layers: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = {}
    for ln in layers:
        mod = model.get_submodule(ln)
        rm = mod.running_mean.detach().cpu().numpy().astype(np.float64).copy()
        rv = mod.running_var.detach().cpu().numpy().astype(np.float64).copy()
        sv = np.concatenate([rm, np.log(np.maximum(rv, 0.0) + VAR_EPS)], axis=0)
        out[ln] = (rm, rv, sv)
    return out


def _restore_bn(model, ckpt_state: dict):
    for ln, (rm, rv, _) in ckpt_state.items():
        mod = model.get_submodule(ln)
        mod.running_mean.data.copy_(torch.from_numpy(rm).to(mod.running_mean.device, dtype=mod.running_mean.dtype))
        mod.running_var.data.copy_(torch.from_numpy(rv).to(mod.running_var.device, dtype=mod.running_var.dtype))


def _apply_state_delta(model, ckpt_state: dict, delta_by_layer: dict[str, np.ndarray]):
    """Apply state delta [d_mu; d_logv] to frozen checkpoint BN layers (log-variance / geometric var update)."""
    _restore_bn(model, ckpt_state)
    for ln, ds in delta_by_layer.items():
        rm, rv, _ = ckpt_state[ln]
        C = rm.shape[0]
        new_mu = rm + ds[:C]
        new_lv = np.log(np.maximum(rv, 0.0) + VAR_EPS) + ds[C:]
        new_var = np.maximum(np.exp(np.clip(new_lv, -20.0, 20.0)) - VAR_EPS, 1e-6)
        mod = model.get_submodule(ln)
        mod.running_mean.data.copy_(torch.from_numpy(new_mu).to(mod.running_mean.device, dtype=mod.running_mean.dtype))
        mod.running_var.data.copy_(torch.from_numpy(new_var).to(mod.running_var.device, dtype=mod.running_var.dtype))


def _fisher_weights(src_stats: dict, layers: list[str], metric: str = "fisher") -> dict[str, np.ndarray]:
    """Compute diagonal whitening weights W_l for metric in {'fisher', 'euclidean', 'zscore'}."""
    out = {}
    for ln in layers:
        _, v = src_stats[ln]
        v_np = np.maximum(v.detach().cpu().numpy().astype(np.float64), 1e-6)
        C = v_np.shape[0]
        if metric == "fisher":
            w_mu = 1.0 / np.sqrt(v_np)
            w_lv = np.full(C, 1.0 / math.sqrt(2.0), dtype=np.float64)
        elif metric == "euclidean":
            w_mu = np.ones(C, dtype=np.float64)
            w_lv = np.ones(C, dtype=np.float64)
        elif metric == "zscore":
            w_mu = 1.0 / np.sqrt(v_np)
            w_lv = np.ones(C, dtype=np.float64)
        else:
            raise ValueError(metric)
        out[ln] = np.concatenate([w_mu, w_lv], axis=0)
    return out


def _orthonormal_basis(M: np.ndarray, energy: float = 0.90, max_rank: int = 8) -> tuple[np.ndarray, np.ndarray]:
    if M.size == 0 or M.shape[1] == 0:
        return np.zeros((M.shape[0], 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    U, S_vals, _ = np.linalg.svd(M, full_matrices=False)
    tot = float(np.sum(S_vals ** 2))
    if tot <= 1e-18:
        return np.zeros((M.shape[0], 0), dtype=np.float64), S_vals
    cum = np.cumsum(S_vals ** 2) / tot
    r = int(np.searchsorted(cum, energy) + 1)
    r = max(1, min(r, max_rank, int(np.sum(S_vals > 1e-10))))
    return U[:, :r], S_vals


def _principal_angles_deg(Q1: np.ndarray, Q2: np.ndarray) -> list[float]:
    if Q1.shape[1] == 0 or Q2.shape[1] == 0:
        return []
    _, s, _ = np.linalg.svd(Q1.T @ Q2, full_matrices=False)
    s = np.clip(s, 0.0, 1.0)
    return [float(math.degrees(math.acos(float(x)))) for x in s]


def _effective_rank(sv: np.ndarray) -> float:
    p = sv ** 2
    tot = float(np.sum(p))
    if tot <= 1e-18:
        return 0.0
    p = p[p > 1e-18] / tot
    return float(math.exp(-np.sum(p * np.log(p))))


def _solve_inversion(A_w: np.ndarray, Q_B: np.ndarray, d_w: np.ndarray,
                     use_oblique: bool = True, lam_rel: float = 0.05) -> np.ndarray:
    """Scale-invariant regularized (oblique or orthogonal) inversion in whitened coordinates:
        u_hat = argmin_u || M_B (d_w - A_w u) ||^2 + (lam_rel * s_H) ||u||^2
    where M_B = I - Q_B Q_B^T (if use_oblique) else I, and s_H = trace(M_A^T M_A) / p.
    Using lam_rel * s_H guarantees identical relative regularization across metrics (H7)
    and across single-layer vs multi-layer scopes (H5).
    """
    if use_oblique and Q_B.shape[1] > 0:
        MA = A_w - Q_B @ (Q_B.T @ A_w)
        Md = d_w - Q_B @ (Q_B.T @ d_w)
    else:
        MA = A_w
        Md = d_w
    p = A_w.shape[1]
    if lam_rel <= 0.0:
        u_hat, _, _, _ = np.linalg.lstsq(MA, Md, rcond=1e-8)
        return u_hat
    G = MA.T @ MA
    s_H = max(float(np.trace(G)) / max(p, 1), 1e-12)
    lam_eff = float(lam_rel) * s_H
    H = G + lam_eff * np.eye(p, dtype=np.float64)
    return np.linalg.solve(H, MA.T @ Md)


def _r2_onto_basis(Q: np.ndarray, d_w: np.ndarray) -> float:
    denom = float(np.dot(d_w, d_w))
    if denom <= 1e-18 or Q.shape[1] == 0:
        return 0.0
    proj = Q @ (Q.T @ d_w)
    return float(np.dot(proj, proj) / denom)


def _compute_photometric_jacobian(model, x_src: torch.Tensor, mask_src: torch.Tensor,
                                  device, layers: list[str], batch_size: int = 32) -> dict[str, np.ndarray]:
    """Centered finite-difference photometric Jacobian A_l (D_l x 5) on source pool x_src."""
    p = len(PHOTO_NAMES)
    A_by_layer = {ln: [] for ln in layers}
    for k in range(p):
        delta = PHOTO_DELTAS[k]
        u_pos = np.zeros(p, dtype=np.float64); u_pos[k] = +delta
        u_neg = np.zeros(p, dtype=np.float64); u_neg[k] = -delta
        xp = _apply_photometric_u(x_src, mask_src, u_pos)
        xn = _apply_photometric_u(x_src, mask_src, u_neg)
        sp = _stats_to_state(exact_stats_multi_layer_single_pass(model, xp, device, layers, batch_size=batch_size), layers)
        sn = _stats_to_state(exact_stats_multi_layer_single_pass(model, xn, device, layers, batch_size=batch_size), layers)
        for ln in layers:
            A_by_layer[ln].append((sp[ln] - sn[ln]) / (2.0 * delta))
    return {ln: np.stack(A_by_layer[ln], axis=1) for ln in layers}


def _luminance_matched_contrast(pos_idxs: list[int], neg_idxs: list[int], img_luma: np.ndarray,
                                max_luma_gap: float = 0.08) -> tuple[list[int], list[int]]:
    """1-to-1 nearest-luminance greedy matching between pos_idxs and neg_idxs (zero pixel edits)."""
    if not pos_idxs or not neg_idxs:
        return [], []
    avail = list(neg_idxs)
    avail_luma = np.array([img_luma[i] for i in avail], dtype=np.float64)
    used = np.zeros(len(avail), dtype=bool)
    p_matched, n_matched = [], []
    # Match in randomized deterministic order (by index) to avoid tail skew
    for pi in pos_idxs:
        lp = img_luma[pi]
        diffs = np.abs(avail_luma - lp)
        diffs[used] = 1e9
        best_j = int(np.argmin(diffs))
        if diffs[best_j] <= max_luma_gap:
            used[best_j] = True
            p_matched.append(pi)
            n_matched.append(avail[best_j])
    return p_matched, n_matched


def _within_luma_quartile_split(values: np.ndarray, img_luma: np.ndarray, n_strata: int = 4) -> tuple[list[int], list[int]]:
    """Split images into top-50% vs bottom-50% of `values` STRICTLY WITHIN each luminance quantile stratum.
    Guarantees identical luminance distribution between high and low subsets with zero pixel edits.
    """
    n = len(values)
    order_luma = np.argsort(img_luma)
    strata = np.array_split(order_luma, n_strata)
    hi_all, lo_all = [], []
    for st in strata:
        if len(st) < 4:
            continue
        ord_v = st[np.argsort(values[st])]
        m = len(ord_v) // 2
        lo_all.extend(ord_v[:m].tolist())
        hi_all.extend(ord_v[-m:].tolist())
    return sorted(hi_all), sorted(lo_all)


def _compute_semantic_confounder_raw(model, x_src: torch.Tensor, mask_src: torch.Tensor,
                                     rows_src: list[dict], gts_src: list[dict], classes: list[str],
                                     device, layers: list[str],
                                     batch_size: int = 32) -> tuple[dict[str, np.ndarray], list[str], dict]:
    """Construct LUMINANCE-MATCHED source-only semantic/scene/class-prior shift vectors B_raw
    WITHOUT modifying any pixels and WITHOUT leaking natural daytime brightness variation into B.

    Every column of B is a paired contrast s(S_A) - s(S_B) where S_A and S_B have matched
    content luminance distributions:
      - Class presence: 1-to-1 nearest-luminance matching of images with class c vs without class c.
      - Box density, object scale, and luma-normalized texture energy: top-50% vs bottom-50%
        stratified STRICTLY WITHIN each of 4 source luminance quartiles.
    """
    n_src = len(rows_src)
    id_to_i = {r["image_id"]: i for i, r in enumerate(rows_src)}
    cls_imgs = collections.defaultdict(set)
    box_counts = np.zeros(n_src, dtype=np.float64)
    box_areas = [[] for _ in range(n_src)]
    for g in gts_src:
        ii = id_to_i.get(g["image_id"])
        if ii is None:
            continue
        cls_imgs[g["class_name"]].add(ii)
        box_counts[ii] += 1.0
        x1, y1, x2, y2 = g["bbox_xyxy"]
        box_areas[ii].append(max(0.0, x2 - x1) * max(0.0, y2 - y1))
    med_area = np.array([float(np.median(a)) if a else 0.0 for a in box_areas], dtype=np.float64)

    luma = 0.299 * x_src[:, 0] + 0.587 * x_src[:, 1] + 0.114 * x_src[:, 2]
    m2 = mask_src[:, 0].to(torch.float32)
    m_sum = m2.sum(dim=(1, 2)).clamp(min=1.0)
    mean_luma_t = (luma * m2).sum(dim=(1, 2)) / m_sum
    img_luma = mean_luma_t.numpy().astype(np.float64)

    dx = (luma[:, :, 1:] - luma[:, :, :-1]).abs() * m2[:, :, 1:] * m2[:, :, :-1]
    dy = (luma[:, 1:, :] - luma[:, :-1, :]).abs() * m2[:, 1:, :] * m2[:, :-1, :]
    grad_energy = ((dx.sum(dim=(1, 2)) + dy.sum(dim=(1, 2))) / (2.0 * m_sum)) / (mean_luma_t + 1e-3)
    grad_np = grad_energy.numpy().astype(np.float64)

    # Contrast pairs (name, idx_pos, idx_neg) — all luminance-matched!
    contrasts = []
    all_idx = set(range(n_src))
    for c in classes:
        pos = sorted(cls_imgs[c])
        neg = sorted(all_idx - cls_imgs[c])
        if len(pos) >= 16 and len(neg) >= 16:
            pm, nm = _luminance_matched_contrast(pos, neg, img_luma, max_luma_gap=0.06)
            if len(pm) >= 12:
                contrasts.append((f"cls_{c}_luma_matched", pm, nm))

    for cname, vals in [
        ("density_hi_vs_lo_luma_strat", box_counts),
        ("scale_hi_vs_lo_luma_strat", med_area),
        ("texture_hi_vs_lo_luma_strat", grad_np),
    ]:
        hi, lo = _within_luma_quartile_split(vals, img_luma, n_strata=4)
        if len(hi) >= 16 and len(lo) >= 16:
            contrasts.append((cname, hi, lo))

    B_cols = {ln: [] for ln in layers}
    col_names = []
    luma_gaps = {}
    for name, idx_a, idx_b in contrasts:
        st_a = _stats_to_state(exact_stats_multi_layer_single_pass(model, x_src[idx_a], device, layers, batch_size=batch_size), layers)
        st_b = _stats_to_state(exact_stats_multi_layer_single_pass(model, x_src[idx_b], device, layers, batch_size=batch_size), layers)
        for ln in layers:
            B_cols[ln].append(st_a[ln] - st_b[ln])
        col_names.append(name)
        luma_gaps[name] = round(float(abs(img_luma[idx_a].mean() - img_luma[idx_b].mean())), 5)

    B_raw = {ln: np.stack(B_cols[ln], axis=1) for ln in layers}
    audit = {
        "n_contrasts": len(col_names),
        "max_abs_luma_gap": round(max(luma_gaps.values()) if luma_gaps else 0.0, 5),
        "per_contrast_luma_gap": luma_gaps,
    }
    return B_raw, col_names, audit


def _stack_layers(d_map: dict[str, np.ndarray], layers: list[str]) -> np.ndarray:
    return np.concatenate([d_map[ln] for ln in layers], axis=0)


# --- Ultra-fast compact-array parallel COCOeval worker (10x faster IPC on Windows!) ---
_COCO_W = {}


def _build_coco_gt(imgs, gts, classes):
    from pycocotools.coco import COCO
    img_id_to_idx = {im["image_id"]: i + 1 for i, im in enumerate(imgs)}
    cat_to_id = {c: i + 1 for i, c in enumerate(classes)}
    coco_gt_dict = {
        "images": [{"id": img_id_to_idx[im["image_id"]], "width": im["width"], "height": im["height"]} for im in imgs],
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)],
        "annotations": [],
    }
    for aid, g in enumerate(gts, 1):
        x1, y1, x2, y2 = g["bbox_xyxy"]
        w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if w <= 0 or h <= 0:
            continue
        coco_gt_dict["annotations"].append({
            "id": aid,
            "image_id": img_id_to_idx[g["image_id"]],
            "category_id": cat_to_id[g["class_name"]],
            "bbox": [x1, y1, w, h],
            "area": w * h,
            "iscrowd": 0,
            "ignore": 0,
        })
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = coco_gt_dict
        coco_gt.createIndex()
    return coco_gt, coco_gt_dict, img_id_to_idx


def _init_coco_worker(views_meta: dict, classes: list[str], dataset_name: str):
    """Build COCO GT objects ONCE per worker process for each view (eliminates repeated GT indexing & IPC)."""
    _COCO_W["classes"] = classes
    _COCO_W["dataset"] = dataset_name
    _COCO_W["views"] = {}
    for vkey, (imgs, gts) in views_meta.items():
        coco_gt, gt_dict, _ = _build_coco_gt(imgs, gts, classes)
        gt_counts = collections.Counter(g["class_name"] for g in gts)
        _COCO_W["views"][vkey] = (coco_gt, gt_dict, gt_counts)


def _eval_compact_worker(args_tuple):
    """Evaluate compact float32 detection array (N_det, 7): [img_id_1idx, x1, y1, w, h, score, cat_id_1idx]."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    eval_key, vkey, dt_arr = args_tuple
    coco_gt, gt_dict, gt_counts = _COCO_W["views"][vkey]
    classes = _COCO_W["classes"]
    dataset_name = _COCO_W["dataset"]

    with contextlib.redirect_stdout(io.StringIO()):
        if dt_arr.shape[0] > 0:
            coco_dt = coco_gt.loadRes(dt_arr)
        else:
            coco_dt = COCO()
            coco_dt.dataset = {"images": gt_dict["images"], "categories": gt_dict["categories"], "annotations": []}
            coco_dt.createIndex()
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [300]
        ev.params.areaRng = [[0.0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.params.useCats = 1
        ev.evaluate()
        ev.accumulate()

    prec = ev.eval["precision"]  # (T=10, R=101, K, A=1, M=1)
    ap_per_cls = {}
    ap50_per_cls = {}
    for ci, c in enumerate(classes):
        p_all = prec[:, :, ci, 0, 0]
        valid = p_all[p_all > -1]
        ap_per_cls[c] = float(valid.mean()) if valid.size else float("nan")
        p50 = prec[0, :, ci, 0, 0]
        v50 = p50[p50 > -1]
        ap50_per_cls[c] = float(v50.mean()) if v50.size else float("nan")

    ap_valid = [v for v in ap_per_cls.values() if not math.isnan(v)]
    ap50_valid = [v for v in ap50_per_cls.values() if not math.isnan(v)]
    out = {
        "AP50_95_macro": round(float(np.mean(ap_valid)) * 100.0, 4) if ap_valid else 0.0,
        "AP50_macro": round(float(np.mean(ap50_valid)) * 100.0, 4) if ap50_valid else 0.0,
        "per_class_ap50_95_pct": {
            c: (None if math.isnan(ap_per_cls[c]) else round(float(ap_per_cls[c]) * 100.0, 4)) for c in classes
        },
        "per_class_ap50_pct": {
            c: (None if math.isnan(ap50_per_cls[c]) else round(float(ap50_per_cls[c]) * 100.0, 4)) for c in classes
        },
    }
    if dataset_name == "bdd100k":
        sup = float(np.mean([ap_per_cls[c] for c in BDD_SUP9])) * 100.0
        out["AP50_95_sup9"] = round(sup, 4)
        out["primary_ap"] = out["AP50_95_sup9"]
    else:
        sup_vals = [ap_per_cls[c] for c in classes if gt_counts[c] >= 30 and not math.isnan(ap_per_cls[c])]
        out["AP50_95_sup"] = round(float(np.mean(sup_vals)) * 100.0, 4) if sup_vals else out["AP50_95_macro"]
        out["primary_ap"] = out["AP50_95_macro"]
    return eval_key, out


@torch.no_grad()
def _predict_dets_compact(model, eval_pack: dict, img_id_to_1idx: dict[str, int],
                          R: int, nc: int, device,
                          conf: float = 0.001, iou: float = 0.7, max_det: int = 300) -> np.ndarray:
    """Return compact float64 array (N_det, 7) ready for direct pycocotools COCO.loadRes(ndarray):
       [image_id, x, y, w, h, score, category_id]. Zero Python dict overhead!
    """
    from ultralytics.utils.nms import non_max_suppression
    loader = eval_pack["loader"]
    model.eval()
    chunks = []
    for batch in loader:
        im = batch["img"].to(device, non_blocking=True)
        out = model(im)
        if isinstance(out, (list, tuple)):
            out = out[0]
        dets = non_max_suppression(out, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=nc)
        for img_id, det in zip(batch["image_id"], dets):
            if det is None or len(det) == 0:
                continue
            d = det.detach().cpu().numpy().astype(np.float64)
            x1 = np.clip(d[:, 0], 0.0, float(R))
            y1 = np.clip(d[:, 1], 0.0, float(R))
            x2 = np.clip(d[:, 2], 0.0, float(R))
            y2 = np.clip(d[:, 3], 0.0, float(R))
            w = x2 - x1
            h = y2 - y1
            keep = (w > 0.0) & (h > 0.0)
            if not np.any(keep):
                continue
            n_k = int(np.sum(keep))
            arr = np.empty((n_k, 7), dtype=np.float64)
            arr[:, 0] = float(img_id_to_1idx[img_id])
            arr[:, 1] = x1[keep]
            arr[:, 2] = y1[keep]
            arr[:, 3] = w[keep]
            arr[:, 4] = h[keep]
            arr[:, 5] = d[keep, 4]
            arr[:, 6] = d[keep, 5] + 1.0  # 1-indexed COCO category_id
            chunks.append(arr)
    if not chunks:
        return np.zeros((0, 7), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def _sample_deterministic(rows: list[dict], n: int, seed: int) -> list[dict]:
    rows_s = sorted(rows, key=lambda r: r["image_id"])
    if len(rows_s) <= n:
        return rows_s
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(rows_s), size=n, replace=False).tolist())
    return [rows_s[i] for i in idx]


def run_domain_gate0(domain_tag: str, run_dir: str, dataset_name: str, target_specs: list[dict],
                     source_ref_split: str, source_eval_split: str,
                     n_src_ref: int, n_tgt_calib: int, seed: int, device, batch_size: int = 32,
                     coco_workers: int = 10) -> dict:
    t0 = time.time()
    print(f"\n================ GATE 0 (v2): {domain_tag} ({dataset_name}) ================", flush=True)
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = ds_cfg["classes"]
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]

    ck_path = os.path.join(ROOT, run_dir, "best.pt") if not os.path.isabs(run_dir) else os.path.join(run_dir, "best.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 640))
    condition = ck_args.get("condition", "rgb_full")

    model = build_model(nc, ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ckpt_bn = _ckpt_bn_state(model, OBS_LAYERS)

    # 1. Source reference pool & disjoint held-out source subset
    all_src_ref = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_ref_split),
                         key=lambda r: r["image_id"])
    rng_s = np.random.default_rng(seed)
    perm_s = rng_s.permutation(len(all_src_ref))
    n_ref = min(n_src_ref, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])

    print(f"  Loading source ref ({len(src_ref_rows)} imgs) & held-out ({len(src_ho_rows)} imgs) from `{source_ref_split}` @ R={R}...", flush=True)
    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = _build_content_mask(src_ref_rows, R)
    _, gts_ref = ground_truth_for(src_ref_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)

    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ho = ds_ho.arr.to(torch.float32) / 255.0
    m_ho = _build_content_mask(src_ho_rows, R)
    _, gts_ho = ground_truth_for(src_ho_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)

    # Exact source moments, metrics, EMA offset audit, A (photometric), and LUMINANCE-MATCHED B (confounder)
    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, OBS_LAYERS, batch_size=batch_size)
    src_state = _stats_to_state(src_stats, OBS_LAYERS)
    W_fisher = _fisher_weights(src_stats, OBS_LAYERS, "fisher")
    W_euclid = _fisher_weights(src_stats, OBS_LAYERS, "euclidean")
    W_zscore = _fisher_weights(src_stats, OBS_LAYERS, "zscore")

    ema_offset_audit = {
        ln: round(float(np.linalg.norm(W_fisher[ln] * (src_state[ln] - ckpt_bn[ln][2]))), 4)
        for ln in OBS_LAYERS
    }
    print(f"  EMA offset ||s_src - s_ckpt||_F: {ema_offset_audit}", flush=True)

    print("  Computing photometric Jacobian A (5 axes) & LUMINANCE-MATCHED semantic confounder basis B...", flush=True)
    A_phys = _compute_photometric_jacobian(model, x_ref, m_ref, device, OBS_LAYERS, batch_size=batch_size)
    B_raw_phys, b_col_names, b_luma_audit = _compute_semantic_confounder_raw(
        model, x_ref, m_ref, src_ref_rows, gts_ref, classes, device, OBS_LAYERS, batch_size=batch_size
    )
    print(f"  B luminance-balance audit: n_contrasts={b_luma_audit['n_contrasts']}, max_|d_luma|={b_luma_audit['max_abs_luma_gap']:.5f}", flush=True)

    # --- H1: Split-half stability & OOS linearization ---
    half = len(src_ref_rows) // 2
    A_h1 = _compute_photometric_jacobian(model, x_ref[:half], m_ref[:half], device, OBS_LAYERS, batch_size=batch_size)
    A_h2 = _compute_photometric_jacobian(model, x_ref[half:], m_ref[half:], device, OBS_LAYERS, batch_size=batch_size)
    W_joint = _stack_layers(W_fisher, OBS_LAYERS)
    A_joint_w = W_joint[:, None] * _stack_layers(A_phys, OBS_LAYERS)
    QA_joint, svA_joint = _orthonormal_basis(A_joint_w, energy=0.999, max_rank=len(PHOTO_NAMES))
    QA_h1, _ = _orthonormal_basis(W_joint[:, None] * _stack_layers(A_h1, OBS_LAYERS), energy=0.999, max_rank=len(PHOTO_NAMES))
    QA_h2, _ = _orthonormal_basis(W_joint[:, None] * _stack_layers(A_h2, OBS_LAYERS), energy=0.999, max_rank=len(PHOTO_NAMES))
    h1_split_angles = _principal_angles_deg(QA_h1, QA_h2)

    ho_base_state = _stats_to_state(exact_stats_multi_layer_single_pass(model, x_ho, device, OBS_LAYERS, batch_size=batch_size), OBS_LAYERS)
    h1_oos = {}
    for tname, u_vec in [
        ("exp_055", [math.log(0.55), 0.0, 0.0, 0.0, 0.0]),
        ("exp_035", [math.log(0.35), 0.0, 0.0, 0.0, 0.0]),
        ("gamma_14", [0.0, 0.0, math.log(1.4), 0.0, 0.0]),
        ("exp060_wb020", [math.log(0.60), 0.0, 0.0, 0.20, -0.10]),
    ]:
        u_np = np.array(u_vec, dtype=np.float64)
        xt = _apply_photometric_u(x_ho, m_ho, u_np)
        st = _stats_to_state(exact_stats_multi_layer_single_pass(model, xt, device, OBS_LAYERS, batch_size=batch_size), OBS_LAYERS)
        d_true_w = W_joint * _stack_layers({ln: st[ln] - ho_base_state[ln] for ln in OBS_LAYERS}, OBS_LAYERS)
        d_lin_w = A_joint_w @ u_np
        cos_lin = float(np.dot(d_true_w, d_lin_w) / (np.linalg.norm(d_true_w) * np.linalg.norm(d_lin_w) + 1e-12))
        h1_oos[tname] = {
            "cos_linear": round(cos_lin, 4),
            "r2_linear_exact_u": round(float(1.0 - np.sum((d_true_w - d_lin_w) ** 2) / (np.sum(d_true_w ** 2) + 1e-12)), 4),
            "r2_in_colA": round(_r2_onto_basis(QA_joint, d_true_w), 4),
        }

    # --- H2 & H3: Subspace geometry (per-layer, joint 5-axis, joint 3-axis) ---
    B_joint_w = W_joint[:, None] * _stack_layers(B_raw_phys, OBS_LAYERS)
    QB_joint, _ = _orthonormal_basis(B_joint_w, energy=0.90, max_rank=8)

    A3_phys = {ln: A_phys[ln][:, AX3] for ln in OBS_LAYERS}
    A3_joint_w = W_joint[:, None] * _stack_layers(A3_phys, OBS_LAYERS)
    QA3_joint, svA3_joint = _orthonormal_basis(A3_joint_w, energy=0.999, max_rank=3)

    geom_summary = {}
    layer_QB, layer_QA = {}, {}
    for scope in OBS_LAYERS + ["JOINT_0_1_2"]:
        if scope == "JOINT_0_1_2":
            Aw, QA, svA, QB = A_joint_w, QA_joint, svA_joint, QB_joint
        else:
            Aw = W_fisher[scope][:, None] * A_phys[scope]
            Bw = W_fisher[scope][:, None] * B_raw_phys[scope]
            QA, svA = _orthonormal_basis(Aw, energy=0.999, max_rank=len(PHOTO_NAMES))
            QB, _ = _orthonormal_basis(Bw, energy=0.90, max_rank=min(6, Aw.shape[0] // 5))
            layer_QA[scope], layer_QB[scope] = QA, QB
        angles = _principal_angles_deg(QA, QB)
        theta_min = min(angles) if angles else 90.0
        MA = Aw - QB @ (QB.T @ Aw) if QB.shape[1] > 0 else Aw
        sv_MA = np.linalg.svd(MA, compute_uv=False)
        geom_summary[scope] = {
            "dim": int(Aw.shape[0]),
            "rank_A": int(QA.shape[1]),
            "rank_B_90pct": int(QB.shape[1]),
            "sv_A": [round(float(x), 4) for x in svA],
            "eff_rank_A": round(_effective_rank(svA), 3),
            "sv_MA": [round(float(x), 4) for x in sv_MA],
            "cond_A": round(float(svA[0] / max(svA[-1], 1e-12)), 3),
            "cond_MA": round(float(sv_MA[0] / max(sv_MA[-1], 1e-12)), 3),
            "principal_angles_AB_deg": [round(x, 2) for x in angles],
            "theta_min_deg": round(theta_min, 2),
            "unreg_oblique_amp_1_over_sin": round(1.0 / max(math.sin(math.radians(theta_min)), 1e-6), 3),
        }
    angles_3ax = _principal_angles_deg(QA3_joint, QB_joint)
    MA3 = A3_joint_w - QB_joint @ (QB_joint.T @ A3_joint_w) if QB_joint.shape[1] > 0 else A3_joint_w
    sv_MA3 = np.linalg.svd(MA3, compute_uv=False)
    geom_summary["JOINT_3AX_EXP_WB"] = {
        "axes": [PHOTO_NAMES[i] for i in AX3],
        "cond_A": round(float(svA3_joint[0] / max(svA3_joint[-1], 1e-12)), 3),
        "cond_MA": round(float(sv_MA3[0] / max(sv_MA3[-1], 1e-12)), 3),
        "theta_min_deg": round(min(angles_3ax) if angles_3ax else 90.0, 2),
        "principal_angles_AB_deg": [round(x, 2) for x in angles_3ax],
    }

    # --- H3 / H4 / H5 / H7: Scale-invariant controlled confounded recovery on held-out x_ho ---
    ho_id_to_i = {r["image_id"]: i for i, r in enumerate(src_ho_rows)}
    ho_cnts = np.zeros(len(src_ho_rows), dtype=np.float64)
    for g in gts_ho:
        ii = ho_id_to_i.get(g["image_id"])
        if ii is not None:
            ho_cnts[ii] += 1.0
    ord_ho = np.argsort(ho_cnts)
    k_sub = min(n_tgt_calib, max(16, len(src_ho_rows) // 2))
    conf_subsets = [
        ("ho_dense_top", sorted(ord_ho[-k_sub:].tolist())),
        ("ho_sparse_bot", sorted(ord_ho[:k_sub].tolist())),
        ("ho_rand32", sorted(np.random.default_rng(seed + 77).choice(len(src_ho_rows), size=k_sub, replace=False).tolist())),
    ]
    u_truths = [
        np.array([-0.50, 0.0, 0.0, 0.15, 0.0], dtype=np.float64),
        np.array([-0.35, -0.15, 0.15, -0.10, 0.08], dtype=np.float64),
    ]
    rec_errors = collections.defaultdict(list)
    for _, idxs in conf_subsets:
        for u_tr in u_truths:
            xt = _apply_photometric_u(x_ho[idxs], m_ho[idxs], u_tr)
            st = _stats_to_state(exact_stats_multi_layer_single_pass(model, xt, device, OBS_LAYERS, batch_size=batch_size), OBS_LAYERS)
            d_phys = {ln: st[ln] - src_state[ln] for ln in OBS_LAYERS}
            for metric_name, W_map in [("fisher", W_fisher), ("euclidean", W_euclid), ("zscore", W_zscore)]:
                Wj = _stack_layers(W_map, OBS_LAYERS)
                Aj = Wj[:, None] * _stack_layers(A_phys, OBS_LAYERS)
                Bj = Wj[:, None] * _stack_layers(B_raw_phys, OBS_LAYERS)
                QBj, _ = _orthonormal_basis(Bj, energy=0.90, max_rank=8)
                dj = Wj * _stack_layers(d_phys, OBS_LAYERS)
                # Fair comparison at BOTH lam_rel=0 and identical scale-invariant lam_rel=0.05!
                for lr in (0.0, 0.05):
                    uh = _solve_inversion(Aj, QBj, dj, use_oblique=True, lam_rel=lr)
                    rec_errors[f"joint_{metric_name}_obl_lrel{int(lr*100):02d}"].append(float(np.linalg.norm(uh - u_tr)))
                if metric_name == "fisher":
                    for tag, use_obl, lr in [
                        ("joint_fisher_ols_lrel00", False, 0.0),
                        ("joint_fisher_ortho_lrel05", False, 0.05),
                        ("joint_fisher_obl_lrel01", True, 0.01),
                        ("joint_fisher_obl_lrel20", True, 0.20),
                    ]:
                        uh = _solve_inversion(Aj, QBj, dj, use_oblique=use_obl, lam_rel=lr)
                        rec_errors[tag].append(float(np.linalg.norm(uh - u_tr)))
                    # Fair single-layer vs joint comparison at IDENTICAL lam_rel=0.05 (and 0.0)
                    for ln in OBS_LAYERS:
                        Al = W_fisher[ln][:, None] * A_phys[ln]
                        dl = W_fisher[ln] * d_phys[ln]
                        uh_l = _solve_inversion(Al, layer_QB[ln], dl, use_oblique=True, lam_rel=0.05)
                        rec_errors[f"single_{ln}_fisher_obl_lrel05"].append(float(np.linalg.norm(uh_l - u_tr)))

    # NOTE: each `v` entry is the Euclidean (L2) norm ||u_hat - u_true|| of a single replicate,
    # so this is the MEAN L2 PARAMETER ERROR (and its SD), not root-mean-square error (RMSE).
    recovery_summary = {k: {"mean_l2_error": round(float(np.mean(v)), 4), "l2_error_sd": round(float(np.std(v, ddof=1)), 4)}
                        for k, v in rec_errors.items()}

    # --- Pre-cache source & ALL target evaluation views so COCO GT indexes are built ONCE per worker ---
    src_eval_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
                           key=lambda r: r["image_id"])
    print(f"  Caching source eval split `{source_eval_split}` ({len(src_eval_rows)} imgs)...", flush=True)
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}

    prepared_targets = []
    views_meta = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in target_specs:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None:
            sc_val = float(tspec["synthetic_scale"])
            g0 = S.letterbox_geometry(int(float(src_eval_rows[0]["width"])), int(float(src_eval_rows[0]["height"])), R)
            cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])
            x_tpool = apply_content_brightness_scale(ds_ho.arr, sc_val, cbox)
            tgt_eval_rows = src_eval_rows
            tgt_ds = ScaledContentViewDataset(src_eval_ds, sc_val, *cbox)
            tgt_eval_pack = {
                "loader": DataLoader(tgt_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": tgt_ds,
            }
            vkey = "src"  # exact same GT as id_test!
            t_id_map = src_id_map
        else:
            if tspec.get("calib_split") is not None:
                cal_rows_all = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["calib_split"])
                cal_rows_pool = _sample_deterministic(cal_rows_all, min(256, len(cal_rows_all)), seed)
                tgt_eval_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["eval_split"]),
                                       key=lambda r: r["image_id"])
            else:
                full_t = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["eval_split"])
                cal_rows_pool, tgt_eval_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=seed, calib_frac=0.5)
                cal_rows_pool = _sample_deterministic(cal_rows_pool, min(256, len(cal_rows_pool)), seed)
                tgt_eval_rows = sorted(tgt_eval_rows, key=lambda r: r["image_id"])
            ds_tpool = CachedTensorViewDataset(cal_rows_pool, ds_root, condition, R, brightness_scale=1.0, workers=8)
            x_tpool = ds_tpool.arr.to(torch.float32) / 255.0
            t_imgs, t_gts = ground_truth_for(tgt_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            t_ds = CachedTensorViewDataset(tgt_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_eval_pack = {
                "loader": DataLoader(t_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": t_ds,
            }
            vkey = f"tgt_{tname}"
            views_meta[vkey] = (t_imgs, t_gts)
            t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
        prepared_targets.append((tspec, x_tpool, tgt_eval_rows, tgt_eval_pack, vkey, t_id_map))

    # --- Launch ONE worker pool with pre-indexed COCO GT for all views ---
    target_results = {}
    with ProcessPoolExecutor(
        max_workers=max(1, coco_workers),
        initializer=_init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        _restore_bn(model, ckpt_bn)
        dt_src_base = _predict_dets_compact(model, src_eval_pack, src_id_map, R, nc, device)
        _, src_base_ap = coco_pool.submit(_eval_compact_worker, ("src_base", "src", dt_src_base)).result()
        print(f"  Source `{source_eval_split}` baseline primary AP = {src_base_ap['primary_ap']:.2f}%", flush=True)

        for tspec, x_tpool, tgt_eval_rows, tgt_eval_pack, vkey, t_id_map in prepared_targets:
            tname = tspec["name"]
            print(f"\n  --- Target Domain: `{tname}` ---", flush=True)
            # IMPORTANT: restore frozen checkpoint BN buffers before estimating target calibration
            # statistics (prevents previous target's last intervention from leaking into this target).
            _restore_bn(model, ckpt_bn)
            n_pool = x_tpool.shape[0]
            k_cal = min(n_tgt_calib, n_pool)
            main_idx = sorted(np.random.default_rng(seed + 13).choice(n_pool, size=k_cal, replace=False).tolist())
            x_tcal = x_tpool[main_idx]
            tgt_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, OBS_LAYERS, batch_size=batch_size)
            tgt_state = _stats_to_state(tgt_stats, OBS_LAYERS)
            d_pool_phys = {ln: tgt_state[ln] - src_state[ln] for ln in OBS_LAYERS}
            d_ckpt_phys = {ln: tgt_state[ln] - ckpt_bn[ln][2] for ln in OBS_LAYERS}
            d_joint_w = W_joint * _stack_layers(d_pool_phys, OBS_LAYERS)

            # H2: Variance decomposition with LUMINANCE-MATCHED B
            Q_AB, _ = _orthonormal_basis(np.concatenate([QA_joint, QB_joint], axis=1), energy=0.9999,
                                         max_rank=QA_joint.shape[1] + QB_joint.shape[1])
            r2_A = _r2_onto_basis(QA_joint, d_joint_w)
            r2_B = _r2_onto_basis(QB_joint, d_joint_w)
            r2_AB = _r2_onto_basis(Q_AB, d_joint_w)

            # H5: LOLO cross-layer consistency (scale-invariant lam_rel=0.05)
            lolo = {}
            for hold_ln in OBS_LAYERS:
                obs_other = [ln for ln in OBS_LAYERS if ln != hold_ln]
                Wo = _stack_layers(W_fisher, obs_other)
                Ao = Wo[:, None] * _stack_layers(A_phys, obs_other)
                Bo = Wo[:, None] * _stack_layers(B_raw_phys, obs_other)
                QBo, _ = _orthonormal_basis(Bo, energy=0.90, max_rank=6)
                do = Wo * _stack_layers(d_pool_phys, obs_other)
                u_other = _solve_inversion(Ao, QBo, do, use_oblique=True, lam_rel=0.05)
                pred_w = W_fisher[hold_ln] * (A_phys[hold_ln] @ u_other)
                obs_w = W_fisher[hold_ln] * d_pool_phys[hold_ln]
                cos_h = float(np.dot(pred_w, obs_w) / (np.linalg.norm(pred_w) * np.linalg.norm(obs_w) + 1e-12))
                rel_res = float(np.linalg.norm(obs_w - pred_w) / (np.linalg.norm(obs_w) + 1e-12))
                lolo[hold_ln] = {"cos_pred_vs_obs": round(cos_h, 4), "rel_residual": round(rel_res, 4)}

            # Cross-subset inversion stability (5 draws of N=32)
            u_draws = []
            for draw_i in range(5):
                di_idx = sorted(np.random.default_rng(seed + 100 + draw_i).choice(n_pool, size=k_cal, replace=False).tolist())
                st_i = _stats_to_state(exact_stats_multi_layer_single_pass(model, x_tpool[di_idx], device, OBS_LAYERS, batch_size=batch_size), OBS_LAYERS)
                dw_i = W_joint * _stack_layers({ln: st_i[ln] - src_state[ln] for ln in OBS_LAYERS}, OBS_LAYERS)
                u_draws.append(_solve_inversion(A_joint_w, QB_joint, dw_i, use_oblique=True, lam_rel=0.05))
            u_draws = np.stack(u_draws, axis=0)

            # Joint inversion estimates (scale-invariant relative ridge)
            u_ortho = _solve_inversion(A_joint_w, QB_joint, d_joint_w, use_oblique=False, lam_rel=0.05)
            u_obl_005 = _solve_inversion(A_joint_w, QB_joint, d_joint_w, use_oblique=True, lam_rel=0.05)
            u_obl_020 = _solve_inversion(A_joint_w, QB_joint, d_joint_w, use_oblique=True, lam_rel=0.20)
            u_3ax_obl = _solve_inversion(A3_joint_w, QB_joint, d_joint_w, use_oblique=True, lam_rel=0.05)

            print(f"    R^2(d): A={r2_A:.3f} | B(luma-matched)={r2_B:.3f} | [A,B]={r2_AB:.3f} | residual={1.0-r2_AB:.3f}", flush=True)
            print(f"    LOLO cos: " + " | ".join(f"{ln}={lolo[ln]['cos_pred_vs_obs']:+.3f}(res={lolo[ln]['rel_residual']:.2f})" for ln in OBS_LAYERS), flush=True)
            print(f"    u_obl_lrel05: " + ", ".join(f"{PHOTO_NAMES[k]}={u_obl_005[k]:+.3f}" for k in range(len(PHOTO_NAMES))), flush=True)
            print(f"    u_3ax_obl: exp={u_3ax_obl[0]:+.3f}, wb_rb={u_3ax_obl[1]:+.3f}, wb_gm={u_3ax_obl[2]:+.3f}", flush=True)

            t_dispatch = time.time()
            futs = {}
            def _submit(ek, pack, vk, imap):
                arr = _predict_dets_compact(model, pack, imap, R, nc, device)
                futs[ek] = coco_pool.submit(_eval_compact_worker, (ek, vk, arr))

            _restore_bn(model, ckpt_bn)
            _submit("base__tgt", tgt_eval_pack, vkey, t_id_map)

            meta_by_layer = {}
            for act_ln in ["model.1.bn", "model.2.cv1.bn"]:
                W_l = W_fisher[act_ln]
                d_std_l = d_ckpt_phys[act_ln]
                d_pool_l = d_pool_phys[act_ln]
                norm_std = float(np.linalg.norm(W_l * d_std_l))
                norm_pool = float(np.linalg.norm(W_l * d_pool_l))

                delta_ortho = A_phys[act_ln] @ u_ortho
                delta_obl_005 = A_phys[act_ln] @ u_obl_005
                delta_obl_020 = A_phys[act_ln] @ u_obl_020
                delta_3ax_obl = A3_phys[act_ln] @ u_3ax_obl

                # Trust-region norm cap <= ||d_std||_F
                cap5 = min(1.0, norm_std / max(float(np.linalg.norm(W_l * delta_obl_005)), 1e-12))
                delta_obl_capped = cap5 * delta_obl_005
                norm_obl_cap = float(np.linalg.norm(W_l * delta_obl_capped))

                cap3 = min(1.0, norm_std / max(float(np.linalg.norm(W_l * delta_3ax_obl)), 1e-12))
                delta_3ax_capped = cap3 * delta_3ax_obl
                norm_3ax_cap = float(np.linalg.norm(W_l * delta_3ax_capped))

                # Exact matched-norm scalar controls along BOTH d_ckpt AND d_pool (eliminates EMA asymmetry!)
                alpha_eq_obl = float(norm_obl_cap / max(norm_std, 1e-12))
                delta_matched_scalar = alpha_eq_obl * d_std_l
                alpha_eq_3ax = float(norm_3ax_cap / max(norm_std, 1e-12))
                delta_matched_scalar_3ax = alpha_eq_3ax * d_std_l
                alpha_eq_3ax_pool = float(norm_3ax_cap / max(norm_pool, 1e-12))
                delta_matched_pool_3ax = min(1.0, alpha_eq_3ax_pool) * d_pool_l

                # Orthogonal complement control: (I - P_A) d_pool_l
                QA_l = layer_QA[act_ln]
                d_pool_w = W_l * d_pool_l
                d_orth_comp_w = d_pool_w - QA_l @ (QA_l.T @ d_pool_w)
                delta_orth_comp = d_orth_comp_w / W_l

                iv_deltas = [
                    ("std_bn_a100", d_std_l),
                    ("std_interp_a050_logvar", 0.50 * d_std_l),
                    ("prbn_ortho_lrel05", delta_ortho),
                    ("prbn_v2_obl_lrel05", delta_obl_005),
                    ("prbn_v2_obl_capped", delta_obl_capped),
                    ("prbn_v2_obl_lrel20", delta_obl_020),
                    ("prbn_v2_3axis_obl", delta_3ax_capped),
                    ("ctrl_matched_norm_scalar", delta_matched_scalar),
                    ("ctrl_matched_scalar_3ax", delta_matched_scalar_3ax),
                    ("ctrl_matched_pool_3ax", delta_matched_pool_3ax),
                    ("ctrl_orth_complement", delta_orth_comp),
                ]
                fnorms = {}
                for iv_name, d_vec in iv_deltas:
                    fnorms[iv_name] = round(float(np.linalg.norm(W_l * d_vec)), 4)
                    _apply_state_delta(model, ckpt_bn, {act_ln: d_vec})
                    _submit(f"{act_ln}__{iv_name}__tgt", tgt_eval_pack, vkey, t_id_map)
                    _submit(f"{act_ln}__{iv_name}__src", src_eval_pack, "src", src_id_map)

                # Random same-rank (rank=5) subspace control (3 draws, exact matched Fisher norm to prbn_v2_obl_capped)
                rng_r = np.random.default_rng(seed + 999 + (1 if act_ln == "model.1.bn" else 2))
                for r_i in range(3):
                    G_r = rng_r.standard_normal((W_l.shape[0], len(PHOTO_NAMES)))
                    Q_r, _ = np.linalg.qr(G_r)
                    proj_r = Q_r @ (Q_r.T @ d_pool_w)
                    nr = float(np.linalg.norm(proj_r))
                    if nr > 1e-12:
                        proj_r = proj_r * (norm_obl_cap / nr)
                    d_r = proj_r / W_l
                    _apply_state_delta(model, ckpt_bn, {act_ln: d_r})
                    _submit(f"{act_ln}__rand{r_i}__tgt", tgt_eval_pack, vkey, t_id_map)
                    _submit(f"{act_ln}__rand{r_i}__src", src_eval_pack, "src", src_id_map)

                meta_by_layer[act_ln] = {
                    "alpha_eq_obl": round(alpha_eq_obl, 4),
                    "alpha_eq_3ax": round(alpha_eq_3ax, 4),
                    "norm_obl_cap": round(norm_obl_cap, 4),
                    "fnorms": fnorms,
                    "iv_names": [x[0] for x in iv_deltas],
                }

            # Multi-layer decoupled test (m1 + m2)
            for mname, d_dict in [
                ("std_bn_m1_m2", {"model.1.bn": d_ckpt_phys["model.1.bn"], "model.2.cv1.bn": d_ckpt_phys["model.2.cv1.bn"]}),
                ("prbn_v2_3ax_m1_m2", {"model.1.bn": A3_phys["model.1.bn"] @ u_3ax_obl, "model.2.cv1.bn": A3_phys["model.2.cv1.bn"] @ u_3ax_obl}),
            ]:
                _apply_state_delta(model, ckpt_bn, d_dict)
                _submit(f"multi__{mname}__tgt", tgt_eval_pack, vkey, t_id_map)
                _submit(f"multi__{mname}__src", src_eval_pack, "src", src_id_map)

            t_gpu_done = time.time() - t_dispatch
            ev_map = {}
            for ek, fu in futs.items():
                _, val = fu.result()
                ev_map[ek] = val
            print(f"    Dispatched & evaluated {len(futs)} jobs (GPU+submit={t_gpu_done:.1f}s, total={time.time()-t_dispatch:.1f}s)!", flush=True)

            tgt_base_ap = ev_map["base__tgt"]
            print(f"    Target `{tname}` baseline primary AP = {tgt_base_ap['primary_ap']:.2f}%", flush=True)

            layer_evals = {}
            for act_ln in ["model.1.bn", "model.2.cv1.bn"]:
                ml = meta_by_layer[act_ln]
                iv_res = {
                    "baseline": {"target": tgt_base_ap, "source": src_base_ap, "fisher_norm": 0.0},
                    "meta_alpha_eq_obl": ml["alpha_eq_obl"],
                    "meta_alpha_eq_3ax": ml["alpha_eq_3ax"],
                }
                for iv_name in ml["iv_names"]:
                    t_ap = ev_map[f"{act_ln}__{iv_name}__tgt"]
                    s_ap = ev_map[f"{act_ln}__{iv_name}__src"]
                    iv_res[iv_name] = {
                        "target": t_ap, "source": s_ap,
                        "d_tgt_pp": round(t_ap["primary_ap"] - tgt_base_ap["primary_ap"], 3),
                        "d_src_pp": round(s_ap["primary_ap"] - src_base_ap["primary_ap"], 3),
                        "fisher_norm": ml["fnorms"][iv_name],
                    }
                rand_t = [ev_map[f"{act_ln}__rand{i}__tgt"]["primary_ap"] for i in range(3)]
                rand_s = [ev_map[f"{act_ln}__rand{i}__src"]["primary_ap"] for i in range(3)]
                iv_res["ctrl_random_subspace_3draw"] = {
                    "target_primary_mean": round(float(np.mean(rand_t)), 4),
                    "target_primary_sd": round(float(np.std(rand_t, ddof=1)), 4),
                    "source_primary_mean": round(float(np.mean(rand_s)), 4),
                    "d_tgt_pp": round(float(np.mean(rand_t)) - tgt_base_ap["primary_ap"], 3),
                    "d_src_pp": round(float(np.mean(rand_s)) - src_base_ap["primary_ap"], 3),
                    "fisher_norm": ml["norm_obl_cap"],
                }
                print(f"    [Actuator {act_ln} | a_obl={ml['alpha_eq_obl']:.3f}, a_3ax={ml['alpha_eq_3ax']:.3f}]", flush=True)
                for nm in ml["iv_names"] + ["ctrl_random_subspace_3draw"]:
                    r = iv_res[nm]
                    print(f"      {nm:28s}: d_tgt={r['d_tgt_pp']:+6.2f}pp | d_src={r['d_src_pp']:+6.2f}pp | ||ds||_F={r['fisher_norm']:.3f}", flush=True)
                layer_evals[act_ln] = iv_res

            multi_evals = {}
            for mname in ["std_bn_m1_m2", "prbn_v2_3ax_m1_m2"]:
                t_ap = ev_map[f"multi__{mname}__tgt"]
                s_ap = ev_map[f"multi__{mname}__src"]
                multi_evals[mname] = {
                    "target": t_ap, "source": s_ap,
                    "d_tgt_pp": round(t_ap["primary_ap"] - tgt_base_ap["primary_ap"], 3),
                    "d_src_pp": round(s_ap["primary_ap"] - src_base_ap["primary_ap"], 3),
                }
            print(f"    [Multi-layer m1+m2] std={multi_evals['std_bn_m1_m2']['d_tgt_pp']:+.2f}/{multi_evals['std_bn_m1_m2']['d_src_pp']:+.2f} | prbn_v2_3ax={multi_evals['prbn_v2_3ax_m1_m2']['d_tgt_pp']:+.2f}/{multi_evals['prbn_v2_3ax_m1_m2']['d_src_pp']:+.2f}", flush=True)

            target_results[tname] = {
                "n_calib": int(k_cal),
                "n_eval": int(len(tgt_eval_rows)),
                "drift_r2_decomposition": {
                    "r2_A": round(r2_A, 4),
                    "r2_B_luma_matched": round(r2_B, 4),
                    "r2_AB": round(r2_AB, 4),
                    "r2_residual": round(max(0.0, 1.0 - r2_AB), 4),
                    "drift_fisher_norm": round(float(np.linalg.norm(d_joint_w)), 4),
                },
                "h5_lolo_consistency": lolo,
                "u_hat_ortho_lrel05": {PHOTO_NAMES[k]: round(float(u_ortho[k]), 4) for k in range(len(PHOTO_NAMES))},
                "u_hat_obl_lrel05": {PHOTO_NAMES[k]: round(float(u_obl_005[k]), 4) for k in range(len(PHOTO_NAMES))},
                "u_hat_obl_lrel20": {PHOTO_NAMES[k]: round(float(u_obl_020[k]), 4) for k in range(len(PHOTO_NAMES))},
                "u_hat_3ax_obl_lrel05": {PHOTO_NAMES[AX3[k]]: round(float(u_3ax_obl[k]), 4) for k in range(3)},
                "u_hat_subset_sd_5draws": {PHOTO_NAMES[k]: round(float(u_draws[:, k].std(ddof=1)), 4) for k in range(len(PHOTO_NAMES))},
                "actuator_evals": layer_evals,
                "multilayer_evals": multi_evals,
            }

    _restore_bn(model, ckpt_bn)
    del src_eval_pack, prepared_targets, ds_ref, ds_ho, x_ref, x_ho
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "domain_tag": domain_tag,
        "dataset": dataset_name,
        "run_dir": run_dir,
        "R": R,
        "n_src_ref": len(src_ref_rows),
        "n_src_ho": len(src_ho_rows),
        "n_tgt_calib": n_tgt_calib,
        "ema_offset_fisher_norm": ema_offset_audit,
        "b_luminance_balance_audit": b_luma_audit,
        "confounder_columns": b_col_names,
        "h1_split_half_angles_deg": [round(x, 2) for x in h1_split_angles],
        "h1_oos_linearization": h1_oos,
        "h2_h3_subspace_geometry": geom_summary,
        "h4_h5_h7_controlled_recovery": recovery_summary,
        "source_eval_split": source_eval_split,
        "source_baseline": src_base_ap,
        "targets": target_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="antmoving,tirod,bdd100k_none,bdd100k_bright",
                    help="comma-separated subset of {antmoving,tirod,bdd100k_none,bdd100k_bright}")
    ap.add_argument("--n_src_ref", type=int, default=192)
    ap.add_argument("--n_tgt_calib", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--coco_workers", type=int, default=10)
    ap.add_argument("--out", default="runs/prbn_v2_gate0/gate0_results.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PR-BN v2 Gate 0 (v2: luma-matched B + scale-invariant ridge + compact IPC) on {device} | domains={args.domains}", flush=True)

    SPECS = {
        "antmoving": dict(
            run_dir="runs/p2_pretrained/rgb_full_s42",
            dataset_name="antmoving",
            source_ref_split="val",
            source_eval_split="id_test",
            target_specs=[{"name": "venue_exploratory", "eval_split": "venue_exploratory"}],
        ),
        "tirod": dict(
            run_dir="runs/p2_tirod_sanity_v3/pre640_ep20",
            dataset_name="tirod",
            source_ref_split="val",
            source_eval_split="id_test",
            target_specs=[
                {"name": "venue_high", "eval_split": "venue_high"},
                {"name": "venue_low", "eval_split": "venue_low"},
            ],
        ),
        "bdd100k_none": dict(
            run_dir="runs/p2_bdd100k_r640/pre640_none_s42",
            dataset_name="bdd100k",
            source_ref_split="calib_day",
            source_eval_split="id_test",
            target_specs=[
                {"name": "id_test_synth_dark_055", "synthetic_scale": 0.55},
                {"name": "venue_night", "calib_split": "calib_night", "eval_split": "venue_night"},
            ],
        ),
        "bdd100k_bright": dict(
            run_dir="runs/p2_bdd100k_r640/pre640_brightness_s42",
            dataset_name="bdd100k",
            source_ref_split="calib_day",
            source_eval_split="id_test",
            target_specs=[
                {"name": "id_test_synth_dark_055", "synthetic_scale": 0.55},
                {"name": "venue_night", "calib_split": "calib_night", "eval_split": "venue_night"},
            ],
        ),
    }

    selected = [d.strip() for d in args.domains.split(",") if d.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "version": "gate0_v2_luma_matched_B_scale_invariant_ridge",
        "seed": args.seed,
        "n_src_ref": args.n_src_ref,
        "n_tgt_calib": args.n_tgt_calib,
        "domains": {},
    }
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out, encoding="utf-8"))
            if isinstance(old.get("domains"), dict):
                payload["domains"].update(old["domains"])
        except Exception:
            pass

    t_all = time.time()
    for dtag in selected:
        sp = SPECS[dtag]
        res = run_domain_gate0(
            dtag, sp["run_dir"], sp["dataset_name"], sp["target_specs"],
            sp["source_ref_split"], sp["source_eval_split"],
            n_src_ref=args.n_src_ref, n_tgt_calib=args.n_tgt_calib, seed=args.seed, device=device,
            coco_workers=args.coco_workers,
        )
        payload["domains"][dtag] = res
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, args.out)
        print(f"  [SAVED] {dtag} -> {args.out} (elapsed={res['elapsed_sec']}s)", flush=True)

    print(f"\nALL SELECTED GATE 0 (v2) DOMAINS DONE in {time.time()-t_all:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
