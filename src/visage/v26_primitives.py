# -*- coding: utf-8 -*-
"""VISAGE v2.6 Core Primitives (Audit-Hardened, Cross-Architecture).

Directly addresses Sections 5, 7, 8, and 9 of the 2026-12-29 audit:
  1. Dynamic TorchVision Multi-Scale Context Manager + True Backbone Resolution Probe (Sec 7.1).
  2. Native High-Resolution Re-Letterbox (960/1280) & 2x2 Overlapping Tile Inference (Dir B).
  3. Unlabeled Self-Consistency Toxic-Teacher Gating + Shrinkage-Covariance GLSE Weights (Dir C).
  4. True Dual-Channel Class-Agnostic Geometric Clustering + 4-Regime Partial Supervision (Dir A).
"""
from __future__ import annotations

import contextlib
import math
import os
from typing import Any, Iterator

import cv2
import numpy as np
import torch
import torch.nn as nn

from . import sampling as S
from .cross_family import infer_dets_list_adapter

TV_FAMILIES = ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t", "retinanet_r50_v2", "fcos_r50")
YOLO_FAMILIES = ("yolo11n", "yolov8n", "yolo11m")


# =============================================================================
# 1. Dynamic TorchVision Scale Override + True Backbone Resolution Probe (Sec 7.1)
# =============================================================================

@contextlib.contextmanager
def dynamic_tv_scale(model: nn.Module, family: str, target_size: int) -> Iterator[None]:
    """Temporarily update TorchVision GeneralizedRCNNTransform min_size/max_size so multi-scale
    inputs are NOT silently down-resized back to training imgsz before entering the backbone."""
    if family in TV_FAMILIES and hasattr(model, "transform"):
        prev_min = model.transform.min_size
        prev_max = model.transform.max_size
        model.transform.min_size = (int(target_size),)
        model.transform.max_size = int(target_size)
        try:
            yield
        finally:
            model.transform.min_size = prev_min
            model.transform.max_size = prev_max
    else:
        yield


def _first_backbone_conv(model: nn.Module, family: str) -> tuple[str, nn.Module]:
    if family in TV_FAMILIES:
        if hasattr(model, "backbone") and hasattr(model.backbone, "body") and hasattr(model.backbone.body, "conv1"):
            return "backbone.body.conv1", model.backbone.body.conv1
    if family in YOLO_FAMILIES:
        if hasattr(model, "model") and len(model.model) > 0 and hasattr(model.model[0], "conv"):
            return "model.0.conv", model.model[0].conv
    if family == "rtdetr_l":
        if hasattr(model, "model") and len(model.model) > 0 and hasattr(model.model[0], "stem1"):
            return "model.0.stem1.conv", model.model[0].stem1.conv
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            return name, mod
    raise RuntimeError(f"No Conv2d found in family={family}")


@torch.no_grad()
def probe_backbone_input_shape(
    model: nn.Module,
    family: str,
    nc: int,
    x_sample: torch.Tensor,
    device: torch.device,
    use_dynamic_scale: bool = False,
) -> dict[str, Any]:
    """Hook the first backbone Conv2d and verify the EXACT (H, W) tensor entering the backbone."""
    R_in = int(x_sample.shape[-1])
    layer_name, layer_mod = _first_backbone_conv(model, family)
    captured: list[tuple[int, int]] = []

    def _hook(_mod, inputs):
        if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].ndim == 4:
            captured.append((int(inputs[0].shape[-2]), int(inputs[0].shape[-1])))

    h = layer_mod.register_forward_pre_hook(_hook)
    try:
        ctx = dynamic_tv_scale(model, family, R_in) if use_dynamic_scale else contextlib.nullcontext()
        with ctx:
            infer_dets_list_adapter(
                model, family, x_sample[:1], R=R_in, nc=nc, device=device,
                conf=0.05, iou=0.7, max_det=10, batch_size=1,
            )
    finally:
        h.remove()
    bb_hw = captured[0] if captured else (0, 0)
    return {
        "family": family,
        "input_hw": [int(x_sample.shape[-2]), int(x_sample.shape[-1])],
        "dynamic_scale": bool(use_dynamic_scale),
        "hook_layer": layer_name,
        "backbone_input_hw": [int(bb_hw[0]), int(bb_hw[1])],
        "true_scale_preserved": (int(bb_hw[0]) == int(x_sample.shape[-2]) and int(bb_hw[1]) == int(x_sample.shape[-1])),
    }


# =============================================================================
# 2. Native High-Res Re-Letterbox & 2x2 Overlapping Tile Teacher Inference (Dir B)
# =============================================================================

def _map_hi_boxes_to_base(
    arr_hi: np.ndarray,
    W: int,
    H: int,
    R_hi: int,
    R_base: int,
    hflip: bool = False,
) -> np.ndarray:
    """Exact geometric inverse: R_hi letterbox -> original (W, H) -> optional unflip -> R_base letterbox."""
    if arr_hi.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float64)
    a = arr_hi.astype(np.float64).copy()
    g_hi = S.letterbox_geometry(W, H, R_hi)
    g_base = S.letterbox_geometry(W, H, R_base)
    # R_hi -> orig
    a[:, [0, 2]] = (a[:, [0, 2]] - float(g_hi["pad_left"])) / float(g_hi["scale"])
    a[:, [1, 3]] = (a[:, [1, 3]] - float(g_hi["pad_top"])) / float(g_hi["scale"])
    a[:, [0, 2]] = np.clip(a[:, [0, 2]], 0.0, float(W))
    a[:, [1, 3]] = np.clip(a[:, [1, 3]], 0.0, float(H))
    if hflip:
        x1_old = a[:, 0].copy()
        x2_old = a[:, 2].copy()
        a[:, 0] = float(W) - x2_old
        a[:, 2] = float(W) - x1_old
    # orig -> R_base
    a[:, [0, 2]] = a[:, [0, 2]] * float(g_base["scale"]) + float(g_base["pad_left"])
    a[:, [1, 3]] = a[:, [1, 3]] * float(g_base["scale"]) + float(g_base["pad_top"])
    a[:, [0, 2]] = np.clip(a[:, [0, 2]], 0.0, float(R_base))
    a[:, [1, 3]] = np.clip(a[:, [1, 3]], 0.0, float(R_base))
    valid = (a[:, 2] > a[:, 0] + 0.5) & (a[:, 3] > a[:, 1] + 0.5)
    return a[valid]


def _load_bgr_or_fallback(row: dict[str, Any], ds_root: str) -> np.ndarray:
    p = os.path.join(ds_root, row["relative_image_path"])
    bgr = cv2.imread(p, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Native image not found: {p}")
    return bgr


@torch.no_grad()
def infer_native_multiscale(
    model: nn.Module,
    family: str,
    nc: int,
    R_base: int,
    rows: list[dict[str, Any]],
    ds_root: str,
    cond_id: str,
    R_hi: int,
    device: torch.device,
    use_dynamic_scale: bool = True,
    hflip: bool = False,
    eval_bs: int = 8,
    conf: float = 0.05,
    max_det: int = 150,
    bright_scale: float | None = None,
) -> dict[int, np.ndarray]:
    """Re-letterbox raw original images directly to R_hi (multiple of 32), run detector with
    optional dynamic TV transform override, and map predicted boxes exactly back to R_base."""
    R_hi = int(math.ceil(R_hi / 32.0) * 32)
    N = len(rows)
    out: dict[int, np.ndarray] = {}
    ctx = dynamic_tv_scale(model, family, R_hi) if use_dynamic_scale else contextlib.nullcontext()
    with ctx:
        for s in range(0, N, eval_bs):
            sub_rows = rows[s:s + eval_bs]
            tensors = []
            whs = []
            for r in sub_rows:
                bgr = _load_bgr_or_fallback(r, ds_root)
                H, W = bgr.shape[:2]
                whs.append((W, H))
                if hflip:
                    bgr = np.ascontiguousarray(bgr[:, ::-1, :])
                t = S.sample_condition(bgr, cond_id, R_hi)
                tt = torch.from_numpy(np.ascontiguousarray(t / np.float32(255.0)))
                if bright_scale is not None and abs(bright_scale - 1.0) > 1e-4:
                    g = S.letterbox_geometry(W, H, R_hi)
                    y0, y1 = int(g["pad_top"]), int(g["pad_top"] + g["new_h"])
                    x0, x1 = int(g["pad_left"]), int(g["pad_left"] + g["new_w"])
                    tt[:, y0:y1, x0:x1] = (tt[:, y0:y1, x0:x1] * float(bright_scale)).clamp(0.0, 1.0)
                tensors.append(tt)
            xb_hi = torch.stack(tensors, dim=0)
            dl = infer_dets_list_adapter(
                model, family, xb_hi, R=R_hi, nc=nc, device=device,
                conf=conf, iou=0.7, max_det=max_det, batch_size=len(sub_rows),
            )
            for bi, (arr_hi, (W, H)) in enumerate(zip(dl, whs)):
                out[s + bi + 1] = _map_hi_boxes_to_base(arr_hi, W, H, R_hi, R_base, hflip=hflip)
    return out


def _nms_classwise_np(arr: np.ndarray, iou_thr: float = 0.55, max_det: int = 180) -> np.ndarray:
    if arr.shape[0] <= 1:
        return arr
    keep_all = []
    for cls_id in np.unique(arr[:, 5]):
        sel = np.where(arr[:, 5] == cls_id)[0]
        sub = arr[sel]
        order = np.argsort(-sub[:, 4])
        boxes = sub[order, :4]
        areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        suppressed = np.zeros(len(order), dtype=bool)
        for i in range(len(order)):
            if suppressed[i]:
                continue
            keep_all.append(sel[order[i]])
            if i + 1 >= len(order):
                break
            xx1 = np.maximum(boxes[i, 0], boxes[i + 1:, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[i + 1:, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[i + 1:, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[i + 1:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / np.maximum(areas[i] + areas[i + 1:] - inter, 1e-9)
            suppressed[i + 1:] |= (iou >= iou_thr)
    res = arr[keep_all]
    if res.shape[0] > max_det:
        res = res[np.argsort(-res[:, 4])[:max_det]]
    return res


@torch.no_grad()
def infer_native_tile_2x2(
    model: nn.Module,
    family: str,
    nc: int,
    R_base: int,
    rows: list[dict[str, Any]],
    ds_root: str,
    cond_id: str,
    device: torch.device,
    tile_frac: float = 0.58,
    eval_bs: int = 16,
    conf: float = 0.05,
    max_det: int = 150,
    bright_scale: float | None = None,
) -> dict[int, np.ndarray]:
    """2x2 overlapping native-resolution tiles rendered at R_base (~1.72x effective native resolution
    without changing backbone input resolution — works identically on all 5 detector families!)."""
    out: dict[int, np.ndarray] = {}
    # Process images in chunks of `eval_bs // 4` so each forward batch has <= eval_bs tiles
    img_chunk = max(1, eval_bs // 4)
    for s in range(0, len(rows), img_chunk):
        sub_rows = rows[s:s + img_chunk]
        tile_tensors: list[torch.Tensor] = []
        tile_meta: list[tuple[int, int, int, int, int, int, int]] = []  # (local_bi, x0, y0, cw, ch, W, H, tid)
        for bi, r in enumerate(sub_rows):
            bgr = _load_bgr_or_fallback(r, ds_root)
            H, W = bgr.shape[:2]
            cw = max(64, int(round(W * tile_frac)))
            ch = max(64, int(round(H * tile_frac)))
            coords = [
                (0, 0),
                (W - cw, 0),
                (0, H - ch),
                (W - cw, H - ch),
            ]
            for tid, (x0, y0) in enumerate(coords):
                crop = bgr[y0:y0 + ch, x0:x0 + cw]
                t = S.sample_condition(crop, cond_id, R_base)
                tt = torch.from_numpy(np.ascontiguousarray(t / np.float32(255.0)))
                if bright_scale is not None and abs(bright_scale - 1.0) > 1e-4:
                    g = S.letterbox_geometry(cw, ch, R_base)
                    gy0, gy1 = int(g["pad_top"]), int(g["pad_top"] + g["new_h"])
                    gx0, gx1 = int(g["pad_left"]), int(g["pad_left"] + g["new_w"])
                    tt[:, gy0:gy1, gx0:gx1] = (tt[:, gy0:gy1, gx0:gx1] * float(bright_scale)).clamp(0.0, 1.0)
                tile_tensors.append(tt)
                tile_meta.append((bi, x0, y0, cw, ch, W, H))
        xb_tiles = torch.stack(tile_tensors, dim=0)
        dl = infer_dets_list_adapter(
            model, family, xb_tiles, R=R_base, nc=nc, device=device,
            conf=conf, iou=0.7, max_det=max_det, batch_size=eval_bs,
        )
        per_bi: list[list[np.ndarray]] = [[] for _ in range(len(sub_rows))]
        for arr_t, (bi, x0, y0, cw, ch, W, H) in zip(dl, tile_meta):
            if arr_t.shape[0] == 0:
                continue
            a = arr_t.astype(np.float64).copy()
            g_crop = S.letterbox_geometry(cw, ch, R_base)
            g_base = S.letterbox_geometry(W, H, R_base)
            # Tile R_base -> crop coords
            cx1 = np.clip((a[:, 0] - float(g_crop["pad_left"])) / float(g_crop["scale"]), 0.0, float(cw))
            cy1 = np.clip((a[:, 1] - float(g_crop["pad_top"])) / float(g_crop["scale"]), 0.0, float(ch))
            cx2 = np.clip((a[:, 2] - float(g_crop["pad_left"])) / float(g_crop["scale"]), 0.0, float(cw))
            cy2 = np.clip((a[:, 3] - float(g_crop["pad_top"])) / float(g_crop["scale"]), 0.0, float(ch))
            # Drop sliver boxes truncated right on an interior tile seam (they are whole in the adjacent tile)
            bw_c = cx2 - cx1
            bh_c = cy2 - cy1
            on_inner_right = (x0 == 0) & (cx2 >= cw - 2.0) & (bw_c < 0.04 * W)
            on_inner_left = (x0 > 0) & (cx1 <= 2.0) & (bw_c < 0.04 * W)
            on_inner_bot = (y0 == 0) & (cy2 >= ch - 2.0) & (bh_c < 0.04 * H)
            on_inner_top = (y0 > 0) & (cy1 <= 2.0) & (bh_c < 0.04 * H)
            # Also skip huge boxes spanning > 80% of a tile (tile sees partial context; full-frame owns large objects)
            too_big = (bw_c > 0.80 * cw) | (bh_c > 0.80 * ch)
            keep_m = (~(on_inner_right | on_inner_left | on_inner_bot | on_inner_top | too_big)) & (bw_c > 2.0) & (bh_c > 2.0)
            if not np.any(keep_m):
                continue
            ox1 = cx1[keep_m] + float(x0)
            oy1 = cy1[keep_m] + float(y0)
            ox2 = cx2[keep_m] + float(x0)
            oy2 = cy2[keep_m] + float(y0)
            out_a = np.empty((int(keep_m.sum()), 6), dtype=np.float64)
            out_a[:, 0] = np.clip(ox1 * float(g_base["scale"]) + float(g_base["pad_left"]), 0.0, float(R_base))
            out_a[:, 1] = np.clip(oy1 * float(g_base["scale"]) + float(g_base["pad_top"]), 0.0, float(R_base))
            out_a[:, 2] = np.clip(ox2 * float(g_base["scale"]) + float(g_base["pad_left"]), 0.0, float(R_base))
            out_a[:, 3] = np.clip(oy2 * float(g_base["scale"]) + float(g_base["pad_top"]), 0.0, float(R_base))
            out_a[:, 4] = a[keep_m, 4]
            out_a[:, 5] = a[keep_m, 5]
            per_bi[bi].append(out_a)
        for bi in range(len(sub_rows)):
            if per_bi[bi]:
                merged = np.concatenate(per_bi[bi], axis=0)
                out[s + bi + 1] = _nms_classwise_np(merged, iou_thr=0.55, max_det=max_det)
            else:
                out[s + bi + 1] = np.zeros((0, 6), dtype=np.float64)
    return out


# =============================================================================
# 3. Unlabeled Self-Consistency Toxic-Teacher Gating & Shrinkage GLSE (Dir C)
# =============================================================================

def _iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def compute_self_consistency_teacher_weights(
    s_dts: dict[str, dict[int, np.ndarray]],
    iids: list[int],
    anchor_key: str = "keep",
    score_thr: float = 0.25,
    ret_floor: float = 0.65,
    cnt_hi: float = 2.8,
    cnt_lo: float = 0.45,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Unlabeled geometric-anchor gating: suppresses toxic/collapsed teacher states (e.g., Tent/BN
    collapse on BDD100K) that drop confident anchor detections or flood with false positives."""
    anc_dts = s_dts[anchor_key]
    weights: dict[str, float] = {}
    diag: dict[str, dict[str, float]] = {}

    n_anc_tot = 0
    for iid in iids:
        a = anc_dts.get(iid, np.zeros((0, 6)))
        n_anc_tot += int((a[:, 4] >= score_thr).sum()) if a.shape[0] > 0 else 0

    for st, dmap in s_dts.items():
        if st == anchor_key:
            weights[st] = 1.0
            diag[st] = {"ret_25": 1.0, "cnt_ratio": 1.0, "mean_iou": 1.0, "gate_w": 1.0}
            continue
        ret_hits = 0
        iou_vals = []
        n_st_tot = 0
        for iid in iids:
            a = anc_dts.get(iid, np.zeros((0, 6)))
            b = dmap.get(iid, np.zeros((0, 6)))
            a25 = a[a[:, 4] >= score_thr] if a.shape[0] > 0 else np.zeros((0, 6))
            b25 = b[b[:, 4] >= score_thr] if b.shape[0] > 0 else np.zeros((0, 6))
            n_st_tot += int(b25.shape[0])
            if a25.shape[0] == 0:
                continue
            if b.shape[0] == 0:
                continue
            b_lo = b[b[:, 4] >= 0.15]
            if b_lo.shape[0] == 0:
                continue
            im = _iou_mat(a25[:, :4], b_lo[:, :4])
            # Match regardless of class for spatial retention, and check same-class overlap
            best_iou = im.max(axis=1)
            ret_hits += int((best_iou >= 0.50).sum())
            hit_vals = best_iou[best_iou >= 0.50]
            if hit_vals.size > 0:
                iou_vals.extend(hit_vals.tolist())

        ret_25 = float(ret_hits) / float(max(n_anc_tot, 1)) if n_anc_tot > 0 else 1.0
        cnt_ratio = float(n_st_tot) / float(max(n_anc_tot, 1)) if n_anc_tot > 0 else 1.0
        mean_iou = float(np.mean(iou_vals)) if iou_vals else 0.0

        # Pure multi-scale / tile views may discover MORE small objects (higher cnt_ratio is healthy for them!)
        is_ms_or_tile = ("960" in st or "1280" in st or "tile" in st or "scale_" in st)
        eff_cnt_hi = 4.5 if is_ms_or_tile else cnt_hi

        if n_anc_tot > 0 and n_st_tot == 0:
            w = 0.0
        elif n_anc_tot < 10:
            # Extremely low-detection regime (e.g. severe TiROD fog/rain): do NOT suppress recovering teachers!
            w = 1.0 if cnt_ratio <= 8.0 else 0.35
        else:
            # Smooth penalty for anchor collapse or FP flood
            w_ret = 1.0 if ret_25 >= ret_floor else max(0.0, (ret_25 - 0.35) / max(ret_floor - 0.35, 1e-6))
            if cnt_ratio > eff_cnt_hi:
                w_cnt = max(0.05, eff_cnt_hi / cnt_ratio)
            elif cnt_ratio < cnt_lo:
                w_cnt = max(0.05, cnt_ratio / cnt_lo)
            else:
                w_cnt = 1.0
            w = float(np.clip(w_ret * w_cnt, 0.0, 1.0))
            if w < 0.18:
                w = 0.0  # Hard drop clearly toxic teacher
        weights[st] = round(w, 4)
        diag[st] = {
            "ret_25": round(ret_25, 4),
            "cnt_ratio": round(cnt_ratio, 4),
            "mean_iou": round(mean_iou, 4),
            "gate_w": round(w, 4),
        }
    return weights, diag


def compute_shrinkage_glse_weights(
    s_dts: dict[str, dict[int, np.ndarray]],
    iids: list[int],
    gate_weights: dict[str, float],
    shrink_lam: float = 0.35,
    iou_match: float = 0.50,
    min_score: float = 0.20,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """Direction C: Empirical disagreement-covariance GLSE weighting with diagonal shrinkage.

    Builds per-cluster localization residuals e_loc[m, k] = 1 - IoU(b_{m,k}, b_bar_m) and
    semantic residuals e_cls[m, k] = 1 - p(cls_bar_m) across active teachers, computes
    shrinkage covariance Sigma_lam = (1 - lam) * Sigma_hat + lam * diag(Sigma_hat),
    and solves w* = Sigma_lam^{-1} 1 / (1^T Sigma_lam^{-1} 1) projected to non-negative weights.
    """
    active = [k for k, gw in gate_weights.items() if gw > 0.0 and k in s_dts]
    K = len(active)
    if K == 0:
        return {}, {}, {"n_active": 0, "n_clusters": 0, "n_eff_loc": 0.0, "n_eff_loc_norm": 0.0}
    if K == 1:
        k0 = active[0]
        return {k0: 1.0}, {k0: 1.0}, {"n_active": 1, "n_clusters": 0, "n_eff_loc": 1.0, "n_eff_loc_norm": 1.0}

    loc_rows: list[np.ndarray] = []
    cls_rows: list[np.ndarray] = []

    for iid in iids:
        # Pool all boxes >= min_score across active states (class-agnostic!)
        pool = []
        for si, st in enumerate(active):
            a = s_dts[st].get(iid, np.zeros((0, 6)))
            if a.shape[0] == 0:
                continue
            sub = a[a[:, 4] >= min_score]
            for row in sub:
                pool.append((float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), int(row[5]), si))
        if len(pool) < 2:
            continue
        pool.sort(key=lambda t: -t[4])
        used = [False] * len(pool)
        for i in range(len(pool)):
            if used[i]:
                continue
            used[i] = True
            cl = [pool[i]]
            seen_s = {pool[i][6]}
            bx = np.array(pool[i][:4], dtype=np.float64)
            for j in range(i + 1, len(pool)):
                if used[j] or pool[j][6] in seen_s:
                    continue
                bx2 = np.array(pool[j][:4], dtype=np.float64)
                xx1, yy1 = max(bx[0], bx2[0]), max(bx[1], bx2[1])
                xx2, yy2 = min(bx[2], bx2[2]), min(bx[3], bx2[3])
                inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                a1 = max(0.0, bx[2] - bx[0]) * max(0.0, bx[3] - bx[1])
                a2 = max(0.0, bx2[2] - bx2[0]) * max(0.0, bx2[3] - bx2[1])
                if inter / max(a1 + a2 - inter, 1e-9) >= iou_match:
                    used[j] = True
                    seen_s.add(pool[j][6])
                    cl.append(pool[j])
            if len(cl) < max(2, K // 3):
                continue
            # Consensus box (score-weighted) and majority class
            ws = np.array([c[4] for c in cl], dtype=np.float64)
            ws /= max(ws.sum(), 1e-9)
            b_bar = sum(w * np.array(c[:4], dtype=np.float64) for w, c in zip(ws, cl))
            cls_votes: dict[int, float] = {}
            for w, c in zip(ws, cl):
                cls_votes[c[5]] = cls_votes.get(c[5], 0.0) + float(w)
            c_bar = max(cls_votes.items(), key=lambda kv: kv[1])[0]

            # Fill residual vectors (missing teacher gets moderate penalty 0.50 on loc, 0.50 on cls)
            e_loc = np.full((K,), 0.50, dtype=np.float64)
            e_cls = np.full((K,), 0.50, dtype=np.float64)
            for c in cl:
                si = c[6]
                cb = np.array(c[:4], dtype=np.float64)
                xx1, yy1 = max(b_bar[0], cb[0]), max(b_bar[1], cb[1])
                xx2, yy2 = min(b_bar[2], cb[2]), min(b_bar[3], cb[3])
                inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                a1 = max(0.0, b_bar[2] - b_bar[0]) * max(0.0, b_bar[3] - b_bar[1])
                a2 = max(0.0, cb[2] - cb[0]) * max(0.0, cb[3] - cb[1])
                iou_v = inter / max(a1 + a2 - inter, 1e-9)
                e_loc[si] = 1.0 - iou_v
                e_cls[si] = (1.0 - c[4]) if (c[5] == c_bar) else 1.0
            loc_rows.append(e_loc)
            cls_rows.append(e_cls)

    def _solve_glse(mat_rows: list[np.ndarray]) -> tuple[np.ndarray, float]:
        if len(mat_rows) < K + 4:
            w = np.array([gate_weights[k] for k in active], dtype=np.float64)
            w /= max(w.sum(), 1e-9)
            return w, float(K)
        E = np.stack(mat_rows, axis=0)  # (M, K)
        # Second-moment error matrix E^T E / M (captures BOTH variance/bias AND cross-teacher error correlation!)
        S_hat = (E.T @ E) / float(E.shape[0])
        diag_S = np.diag(np.maximum(np.diag(S_hat), 1e-4))
        S_shrunk = (1.0 - shrink_lam) * S_hat + shrink_lam * diag_S + 1e-4 * np.eye(K)
        ones = np.ones((K,), dtype=np.float64)
        try:
            w_raw = np.linalg.solve(S_shrunk, ones)
        except np.linalg.LinAlgError:
            w_raw = 1.0 / np.maximum(np.diag(S_shrunk), 1e-4)
        # Modulate by unlabeled gate_weights and project onto bounded positive simplex
        g_vec = np.array([gate_weights[k] for k in active], dtype=np.float64)
        w_pos = np.maximum(w_raw, 0.05 * np.max(np.abs(w_raw))) * g_vec
        w_norm = w_pos / max(w_pos.sum(), 1e-9)
        # Normalized correlation effective count: n_eff = (tr(R))^2 / ||R||_F^2
        sd = np.sqrt(np.maximum(np.diag(S_hat), 1e-9))
        R_corr = S_hat / np.outer(sd, sd)
        n_eff = float((K ** 2) / max(float(np.sum(R_corr ** 2)), 1e-9))
        return w_norm, n_eff

    w_loc_vec, n_eff_loc = _solve_glse(loc_rows)
    w_cls_vec, n_eff_cls = _solve_glse(cls_rows)
    # Rescale so average active weight = 1.0 (matches WBF scale)
    w_loc = {k: round(float(w_loc_vec[i] * K), 4) for i, k in enumerate(active)}
    w_cls = {k: round(float(w_cls_vec[i] * K), 4) for i, k in enumerate(active)}
    for k in gate_weights:
        w_loc.setdefault(k, 0.0)
        w_cls.setdefault(k, 0.0)
    meta = {
        "n_active": K,
        "n_clusters": len(loc_rows),
        "n_eff_loc": round(n_eff_loc, 3),
        "n_eff_loc_norm": round(n_eff_loc / max(K, 1), 3),
        "n_eff_cls": round(n_eff_cls, 3),
        "n_eff_cls_norm": round(n_eff_cls / max(K, 1), 3),
    }
    return w_loc, w_cls, meta


# =============================================================================
# 4. Direction A: True Dual-Channel Class-Agnostic Clustering + 4-Regime Split
# =============================================================================

def dual_channel_class_agnostic_cluster(
    s_dts: dict[str, dict[int, np.ndarray]],
    iids: list[int],
    w_loc_map: dict[str, float],
    w_cls_map: dict[str, float],
    fam_map: dict[str, str],
    iou_thr: float = 0.50,
    min_box_score: float = 0.12,
    geo_hi_thr: float = 0.48,
    sem_hi_thr: float = 0.65,
    min_hh_score: float = 0.24,
    min_hl_score: float = 0.20,
    max_per_img_mult: float = 2.5,
) -> dict[str, Any]:
    """TRUE Direction A Dual-Channel Pseudo-Label Generator.

    Unlike v2.5 (which clustered same-class first and threw away geometrically-reliable boxes
    whenever teachers disagreed on class), this clusters STRICTLY CLASS-AGNOSTICALLY by spatial IoU
    first, then independently evaluates:
      - Geometric Channel: r_geo = orthogonal-family spatial support * pairwise IoU tightness
      - Semantic Channel : r_sem = class-vote consensus fraction * weighted semantic score
    And outputs 4 disjoint per-image supervision regimes:
      - `hh`: HighGeo + HighSem -> full cls + box positive supervision  (K, 8)
      - `hl`: HighGeo + LowSem  -> LOC-ONLY supervision (cls IGNORED!)  (K, 8)
      - `lh`: LowGeo  + HighSem -> cautious cls-only / soft ignore      (K, 8)
      - `bg_ignore`: weak unmatched `keep` boxes -> background-ignore   (K, 4)
    """
    active = [k for k in s_dts.keys() if w_loc_map.get(k, 0.0) > 0.0]
    total_w_loc = sum(w_loc_map[k] for k in active)
    total_w_cls = sum(w_cls_map.get(k, w_loc_map[k]) for k in active)
    n_fams_tot = max(1, len({fam_map.get(k, k) for k in active}))

    hh_out: list[np.ndarray] = []
    hl_out: list[np.ndarray] = []
    lh_out: list[np.ndarray] = []
    bg_ign_out: list[np.ndarray] = []
    fused_all_dict: dict[int, np.ndarray] = {}  # (K, 6) for AP evaluation of fused dual-channel boxes

    n_hh = n_hl = n_lh = n_ll = n_bg_ign = 0

    for iid in iids:
        keep_arr = s_dts.get("keep", {}).get(iid, np.zeros((0, 6)))
        n_keep25 = int((keep_arr[:, 4] >= 0.25).sum()) if keep_arr.shape[0] > 0 else 0
        cap_img = max(12, int(round(max_per_img_mult * n_keep25 + 6)))

        # Pool all active teacher boxes >= min_box_score (CLASS-AGNOSTIC!)
        cands = []
        for st in active:
            arr = s_dts[st].get(iid, np.zeros((0, 6)))
            if arr.shape[0] == 0:
                continue
            sub = arr[arr[:, 4] >= min_box_score]
            wl = float(w_loc_map[st])
            wc = float(w_cls_map.get(st, wl))
            fm = fam_map.get(st, st)
            for row in sub:
                cands.append((
                    float(row[0]), float(row[1]), float(row[2]), float(row[3]),
                    float(row[4]), int(row[5]), st, fm, wl, wc,
                ))

        if not cands:
            hh_out.append(np.zeros((0, 8), dtype=np.float32))
            hl_out.append(np.zeros((0, 8), dtype=np.float32))
            lh_out.append(np.zeros((0, 8), dtype=np.float32))
            bg_ign_out.append(np.zeros((0, 4), dtype=np.float32))
            fused_all_dict[iid] = np.zeros((0, 6), dtype=np.float64)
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
                iou_v = inter / max(a1 + a2 - inter, 1e-9)
                if iou_v >= best_iou:
                    best_iou = iou_v
                    best_ci = ci
            if best_ci >= 0:
                cl = clusters[best_ci]
                cl["members"].append(c)
                cl["states"].add(c[6])
                w_old = cl["w_sum"]
                w_add = c[4] * c[8]
                cl["box"] = (cl["box"] * w_old + bx * w_add) / max(w_old + w_add, 1e-9)
                cl["w_sum"] = w_old + w_add
            else:
                clusters.append({
                    "members": [c],
                    "states": {c[6]},
                    "box": bx,
                    "w_sum": c[4] * c[8],
                })

        hh_rows, hl_rows, lh_rows, fused_rows = [], [], [], []
        for cl in clusters:
            mems = cl["members"]
            # --- Geometric Channel ---
            fams_hit = {m[7] for m in mems}
            w_loc_hit = sum(m[8] for m in mems)
            geo_support = float(w_loc_hit) / max(total_w_loc, 1e-9)
            fam_frac = float(len(fams_hit)) / float(n_fams_tot)
            # Pairwise IoU tightness to fused box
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
            r_geo = float(np.clip(0.55 * min(1.0, geo_support * 1.6) + 0.25 * min(1.0, fam_frac * 1.5) + 0.20 * iou_tight, 0.0, 1.0))

            # --- Semantic Channel ---
            cls_w: dict[int, float] = {}
            cls_sc_sum: dict[int, float] = {}
            w_cls_tot_cl = 0.0
            for m in mems:
                wv = m[4] * m[9]
                cls_w[m[5]] = cls_w.get(m[5], 0.0) + wv
                cls_sc_sum[m[5]] = cls_sc_sum.get(m[5], 0.0) + m[9]
                w_cls_tot_cl += wv
            top_cls, top_w = max(cls_w.items(), key=lambda kv: kv[1])
            sem_agree = float(top_w) / max(w_cls_tot_cl, 1e-9)
            # Calibrated fused score (rewards multi-teacher support without saturating singletons)
            fused_sc = float(top_w / max(total_w_cls, 1e-9))
            mean_top_sc = float(top_w / max(cls_sc_sum[top_cls], 1e-9))
            eff_sc = float(np.clip(0.55 * mean_top_sc * min(1.0, geo_support * 1.8) + 0.45 * fused_sc * 1.4, 0.0, 1.0))
            r_sem = float(np.clip(sem_agree * min(1.0, mean_top_sc / 0.45), 0.0, 1.0))

            # Save to fused_rows for AP diagnostic evaluation
            fused_rows.append([cb[0], cb[1], cb[2], cb[3], eff_sc, float(top_cls)])

            # 4-Regime Partition
            has_multi = (len(mems) >= 2)
            is_high_geo = has_multi and (r_geo >= geo_hi_thr) and (iou_tight >= 0.60)
            is_high_sem = (sem_agree >= sem_hi_thr) and (eff_sc >= min_hh_score)

            rec8 = [cb[0], cb[1], cb[2], cb[3], eff_sc, float(top_cls), r_sem, r_geo]
            if is_high_geo and is_high_sem:
                hh_rows.append(rec8)
            elif is_high_geo and (not is_high_sem) and (eff_sc >= min_hl_score or mean_top_sc >= 0.25):
                # High geometric agreement across >=2 views, but teachers disagreed on class or low cls conf!
                hl_rows.append(rec8)
            elif (not is_high_geo) and is_high_sem and (mean_top_sc >= 0.40):
                lh_rows.append(rec8)
            else:
                n_ll += 1

        # Cap per-image HH and HL to prevent dense FP floods
        hh_rows.sort(key=lambda r: -r[4])
        hl_rows.sort(key=lambda r: -r[7])
        lh_rows.sort(key=lambda r: -r[4])
        hh_rows = hh_rows[:cap_img]
        hl_rows = hl_rows[:max(8, cap_img // 2)]
        lh_rows = lh_rows[:max(8, cap_img // 2)]

        hh_arr = np.asarray(hh_rows, dtype=np.float32) if hh_rows else np.zeros((0, 8), dtype=np.float32)
        hl_arr = np.asarray(hl_rows, dtype=np.float32) if hl_rows else np.zeros((0, 8), dtype=np.float32)
        lh_arr = np.asarray(lh_rows, dtype=np.float32) if lh_rows else np.zeros((0, 8), dtype=np.float32)

        # Build explicit background-ignore boxes: LH boxes + weak unmatched `keep` boxes (>=0.20)
        ign_list = []
        if lh_arr.shape[0] > 0:
            ign_list.append(lh_arr[:, :4])
        if keep_arr.shape[0] > 0:
            k_sub = keep_arr[keep_arr[:, 4] >= 0.20]
            if k_sub.shape[0] > 0:
                if hh_arr.shape[0] > 0:
                    im_kh = _iou_mat(k_sub[:, :4], hh_arr[:, :4])
                    unmatched = im_kh.max(axis=1) < 0.45
                    k_sub = k_sub[unmatched]
                if k_sub.shape[0] > 0:
                    ign_list.append(k_sub[:, :4].astype(np.float32))
        ign_arr = np.concatenate(ign_list, axis=0) if ign_list else np.zeros((0, 4), dtype=np.float32)

        hh_out.append(hh_arr)
        hl_out.append(hl_arr)
        lh_out.append(lh_arr)
        bg_ign_out.append(ign_arr)
        n_hh += int(hh_arr.shape[0])
        n_hl += int(hl_arr.shape[0])
        n_lh += int(lh_arr.shape[0])
        n_bg_ign += int(ign_arr.shape[0])

        if fused_rows:
            fa = np.asarray(fused_rows, dtype=np.float64)
            fa = fa[np.argsort(-fa[:, 4])[:200]]
            fused_all_dict[iid] = fa
        else:
            fused_all_dict[iid] = np.zeros((0, 6), dtype=np.float64)

    return {
        "hh_per_img": hh_out,
        "hl_per_img": hl_out,
        "lh_per_img": lh_out,
        "bg_ignore_per_img": bg_ign_out,
        "fused_all_dict": fused_all_dict,
        "counts": {
            "n_hh": n_hh,
            "n_hl": n_hl,
            "n_lh": n_lh,
            "n_ll_rejected": n_ll,
            "n_bg_ignore": n_bg_ign,
        },
    }
