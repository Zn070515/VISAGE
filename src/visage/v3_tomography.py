# -*- coding: utf-8 -*-
"""VISAGE v3 Core Primitives: Interventional Detection Tomography & Active OED.

Implements:
  1. 36-intervention parametric bank across 6 orthogonal physical/internal axes,
     each annotated with an exact continuous coordinate vector `u in R^6`.
  2. Cross-family Pre-NMS Top-K dense candidate extractor (with full class prob
     vectors) + FPN multi-scale effective-rank & ROI-aligned feature extractor
     supporting YOLO11, Faster R-CNN, RetinaNet, FCOS, and RT-DETR-L.
  3. Unified candidate trajectory clustering, numerical directional Jacobians
     `J_u = d z(u) / d u`, second-order curvature, SVD response spectrum, and
     offline GT diagnostic attribution (TP / FP-bg / FP-cls / FP-loc / FN-rec).
  4. Hypothesis Test H1 (Identifiability AUROC: trajectory+Jacobian+spectrum vs
     single-pass confidence & WBF) and H2 (D-Optimal Experimental Design via
     greedy log-det(I(S) + lambda*I) maximization).
"""
from __future__ import annotations

import contextlib
import copy
import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from . import sampling as S
from .cross_family import infer_dets_list_adapter
from .v26_primitives import (
    TV_FAMILIES,
    YOLO_FAMILIES,
    _iou_mat,
    _load_bgr_or_fallback,
    _map_hi_boxes_to_base,
    dynamic_tv_scale,
    infer_native_tile_2x2,
)


# =============================================================================
# 1. 36-Intervention Parametric Bank (6 Orthogonal Axes)
# =============================================================================
# Continuous parameter vector u = [log_gamma, freq_band, color_shift, log_scale, noise_contrast, mixnorm_alpha]
@dataclass(frozen=True)
class InterventionSpec:
    name: str
    axis: str          # orig | photometric | frequency | color | scale | noise_contrast | internal
    kind: str          # transform tag
    param: float       # primary continuous scalar along its axis
    u_vec: tuple[float, float, float, float, float, float]


def build_36_interventions() -> list[InterventionSpec]:
    """Return the standardized 36-intervention parametric bank for E1 Tomography."""
    specs: list[InterventionSpec] = [
        # 0. Origin (1)
        InterventionSpec("orig", "orig", "orig", 0.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        # 1. Photometric / Exposure curve (8)
        InterventionSpec("gamma_045", "photometric", "gamma", 0.45, (math.log(0.45), 0.0, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("gamma_060", "photometric", "gamma", 0.60, (math.log(0.60), 0.0, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("gamma_075", "photometric", "gamma", 0.75, (math.log(0.75), 0.0, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("gamma_090", "photometric", "gamma", 0.90, (math.log(0.90), 0.0, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("gamma_115", "photometric", "gamma", 1.15, (math.log(1.15), 0.0, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("gamma_135", "photometric", "gamma", 1.35, (math.log(1.35), 0.0, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("gamma_160", "photometric", "gamma", 1.60, (math.log(1.60), 0.0, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("clahe_l", "photometric", "clahe", 2.0, (0.25, 0.25, 0.0, 0.0, 0.25, 0.0)),
        # 2. Frequency / Spatial Bandpass (6)
        InterventionSpec("lp_s07", "frequency", "gaussian_blur", 0.7, (0.0, -0.7, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("lp_s13", "frequency", "gaussian_blur", 1.3, (0.0, -1.3, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("hp_g04", "frequency", "unsharp", 0.4, (0.0, 0.4, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("hp_g09", "frequency", "unsharp", 0.9, (0.0, 0.9, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("hp_g15", "frequency", "unsharp", 1.5, (0.0, 1.5, 0.0, 0.0, 0.0, 0.0)),
        InterventionSpec("bilateral", "frequency", "bilateral", 0.5, (0.0, -0.35, 0.0, 0.0, 0.0, 0.0)),
        # 3. Color / Chromaticity / White-Balance (6)
        InterventionSpec("grayworld", "color", "grayworld", 1.0, (0.0, 0.0, 0.15, 0.0, 0.0, 0.0)),
        InterventionSpec("warm_p20", "color", "temp", 0.20, (0.0, 0.0, 0.20, 0.0, 0.0, 0.0)),
        InterventionSpec("cool_m20", "color", "temp", -0.20, (0.0, 0.0, -0.20, 0.0, 0.0, 0.0)),
        InterventionSpec("sat_050", "color", "sat", 0.50, (0.0, 0.0, -0.50, 0.0, 0.0, 0.0)),
        InterventionSpec("sat_140", "color", "sat", 1.40, (0.0, 0.0, 0.40, 0.0, 0.0, 0.0)),
        InterventionSpec("luma_only", "color", "luma", 0.0, (0.0, 0.0, -1.0, 0.0, 0.0, 0.0)),
        # 4. Resolution & Sampling Density (6)
        InterventionSpec("scale_075", "scale", "native_scale", 0.75, (0.0, 0.0, 0.0, math.log(0.75), 0.0, 0.0)),
        InterventionSpec("geom_hflip", "scale", "hflip", 1.0, (0.0, 0.0, 0.0, 0.05, 0.0, 0.0)),
        InterventionSpec("nat_768", "scale", "native_scale", 1.20, (0.0, 0.0, 0.0, math.log(1.20), 0.0, 0.0)),
        InterventionSpec("nat_960", "scale", "native_scale", 1.50, (0.0, 0.0, 0.0, math.log(1.50), 0.0, 0.0)),
        InterventionSpec("nat_1120", "scale", "native_scale", 1.75, (0.0, 0.0, 0.0, math.log(1.75), 0.0, 0.0)),
        InterventionSpec("tile_2x2", "scale", "tile_2x2", 1.72, (0.0, 0.0, 0.0, math.log(1.72), 0.0, 0.0)),
        # 5. Noise & Contrast (4)
        InterventionSpec("gauss_015", "noise_contrast", "gauss_noise", 0.015, (0.0, 0.0, 0.0, 0.0, -0.15, 0.0)),
        InterventionSpec("gauss_040", "noise_contrast", "gauss_noise", 0.040, (0.0, 0.0, 0.0, 0.0, -0.40, 0.0)),
        InterventionSpec("contrast_075", "noise_contrast", "contrast", 0.75, (0.0, 0.0, 0.0, 0.0, -0.25, 0.0)),
        InterventionSpec("contrast_130", "noise_contrast", "contrast", 1.30, (0.0, 0.0, 0.0, 0.0, 0.30, 0.0)),
        # 6. Internal BN / Feature Intervention (5)
        InterventionSpec("mixnorm_a010", "internal", "mixnorm", 0.10, (0.0, 0.0, 0.0, 0.0, 0.0, 0.10)),
        InterventionSpec("mixnorm_a025", "internal", "mixnorm", 0.25, (0.0, 0.0, 0.0, 0.0, 0.0, 0.25)),
        InterventionSpec("mixnorm_a050", "internal", "mixnorm", 0.50, (0.0, 0.0, 0.0, 0.0, 0.0, 0.50)),
        InterventionSpec("mixnorm_a080", "internal", "mixnorm", 0.80, (0.0, 0.0, 0.0, 0.0, 0.0, 0.80)),
        InterventionSpec("bn_temp_115", "internal", "bn_temp", 1.15, (0.0, 0.0, 0.0, 0.0, 0.0, -0.15)),
    ]
    assert len(specs) == 36
    return specs


def apply_image_intervention_tensor(
    x_base: torch.Tensor,
    spec: InterventionSpec,
    seed: int = 42,
) -> torch.Tensor:
    """Apply pixel-space intervention directly on (N, 3, R, R) float32 [0, 1] tensor."""
    if spec.kind in ("orig", "mixnorm", "bn_temp"):
        return x_base
    if spec.kind == "hflip":
        return torch.flip(x_base, dims=[-1]).contiguous()
    if spec.kind == "gamma":
        return x_base.clamp(1e-6, 1.0).pow(float(spec.param)).clamp(0.0, 1.0)
    if spec.kind == "contrast":
        mean = x_base.mean(dim=(-2, -1), keepdim=True)
        return ((x_base - mean) * float(spec.param) + mean).clamp(0.0, 1.0)
    if spec.kind == "gauss_noise":
        g = torch.Generator(device=x_base.device)
        g.manual_seed(seed)
        noise = torch.randn(x_base.shape, generator=g, device=x_base.device, dtype=x_base.dtype)
        return (x_base + float(spec.param) * noise).clamp(0.0, 1.0)
    if spec.kind == "grayworld":
        ch_mean = x_base.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
        gray = ch_mean.mean(dim=1, keepdim=True)
        return (x_base * (gray / ch_mean)).clamp(0.0, 1.0)
    if spec.kind == "temp":
        dt = float(spec.param)
        gain = torch.tensor([1.0 + dt, 1.0, 1.0 - dt], device=x_base.device, dtype=x_base.dtype).view(1, 3, 1, 1)
        return (x_base * gain).clamp(0.0, 1.0)
    if spec.kind in ("sat", "luma"):
        luma = 0.299 * x_base[:, 0:1] + 0.587 * x_base[:, 1:2] + 0.114 * x_base[:, 2:3]
        s = 0.0 if spec.kind == "luma" else float(spec.param)
        return (luma + s * (x_base - luma)).clamp(0.0, 1.0)
    if spec.kind in ("gaussian_blur", "unsharp"):
        sigma = float(spec.param) if spec.kind == "gaussian_blur" else 1.0
        ks = int(2 * round(2.5 * sigma) + 1)
        ks = max(3, ks | 1)
        coords = torch.arange(ks, device=x_base.device, dtype=x_base.dtype) - (ks - 1) / 2.0
        k1d = torch.exp(-0.5 * (coords / max(sigma, 1e-3)) ** 2)
        k1d = k1d / k1d.sum()
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, ks, ks).repeat(3, 1, 1, 1)
        pad = ks // 2
        blurred = F.conv2d(F.pad(x_base, (pad, pad, pad, pad), mode="reflect"), k2d, groups=3)
        if spec.kind == "gaussian_blur":
            return blurred.clamp(0.0, 1.0)
        return (x_base + float(spec.param) * (x_base - blurred)).clamp(0.0, 1.0)
    if spec.kind in ("clahe", "bilateral"):
        out_list = []
        arr_np = (x_base.detach().cpu().numpy().transpose(0, 2, 3, 1) * 255.0).clip(0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=float(spec.param), tileGridSize=(8, 8)) if spec.kind == "clahe" else None
        for img in arr_np:
            if spec.kind == "clahe":
                lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                res = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            else:
                res = cv2.bilateralFilter(img, d=5, sigmaColor=35, sigmaSpace=35)
            out_list.append(torch.from_numpy(res.transpose(2, 0, 1).astype(np.float32) / 255.0))
        return torch.stack(out_list, dim=0).to(x_base.device)
    raise ValueError(f"Unsupported pixel intervention kind: {spec.kind}")


@contextlib.contextmanager
def apply_internal_bn_intervention(
    model: nn.Module,
    spec: InterventionSpec,
    x_calib: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
):
    """Context manager for internal BN interventions (MixNorm alpha or BN affine temperature)."""
    if spec.kind not in ("mixnorm", "bn_temp"):
        yield
        return

    bns = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    saved = {}
    for n, m in bns:
        saved[n] = (
            m.running_mean.detach().clone() if m.running_mean is not None else None,
            m.running_var.detach().clone() if m.running_var is not None else None,
            m.weight.detach().clone() if m.weight is not None else None,
        )
    try:
        if spec.kind == "bn_temp":
            scale = float(spec.param)
            with torch.no_grad():
                for _, m in bns:
                    if m.weight is not None:
                        m.weight.mul_(scale)
        elif spec.kind == "mixnorm":
            alpha = float(spec.param)
            # Accumulate exact target-domain feature mean/var per BN layer without mutating weights
            acc_sum: dict[str, torch.Tensor] = {}
            acc_sq: dict[str, torch.Tensor] = {}
            acc_cnt: dict[str, int] = {}
            hooks = []

            def _mk_hook(name: str):
                def _hk(_mod, inputs):
                    t = inputs[0].detach().float()
                    b, c, h, w = t.shape
                    n_pix = b * h * w
                    s1 = t.sum(dim=(0, 2, 3))
                    s2 = (t * t).sum(dim=(0, 2, 3))
                    if name not in acc_sum:
                        acc_sum[name] = s1
                        acc_sq[name] = s2
                        acc_cnt[name] = n_pix
                    else:
                        acc_sum[name] += s1
                        acc_sq[name] += s2
                        acc_cnt[name] += n_pix
                return _hk

            for n, m in bns:
                hooks.append(m.register_forward_pre_hook(_mk_hook(n)))
            model.eval()
            with torch.no_grad():
                for i in range(0, x_calib.shape[0], batch_size):
                    xb = x_calib[i:i + batch_size].to(device, non_blocking=True)
                    try:
                        model(xb)
                    except Exception:
                        pass
            for h in hooks:
                h.remove()
            with torch.no_grad():
                for n, m in bns:
                    if n in acc_sum and acc_cnt[n] > 0 and m.running_mean is not None:
                        tgt_m = (acc_sum[n] / float(acc_cnt[n])).to(m.running_mean.dtype)
                        tgt_v = (acc_sq[n] / float(acc_cnt[n]) - tgt_m.float() ** 2).clamp_min(1e-5).to(m.running_var.dtype)
                        m.running_mean.copy_((1.0 - alpha) * m.running_mean + alpha * tgt_m)
                        m.running_var.copy_((1.0 - alpha) * m.running_var + alpha * tgt_v)
        yield
    finally:
        with torch.no_grad():
            for n, m in bns:
                rm, rv, w = saved[n]
                if rm is not None and m.running_mean is not None:
                    m.running_mean.copy_(rm)
                if rv is not None and m.running_var is not None:
                    m.running_var.copy_(rv)
                if w is not None and m.weight is not None:
                    m.weight.copy_(w)


# =============================================================================
# 2. Pre-NMS Dense Candidate + FPN Effective-Rank / ROI-Feature Extractor
# =============================================================================

def effective_rank_2d(feat: torch.Tensor) -> float:
    """Compute Roy-Vetterli effective rank exp(H(sigma)) of (B, C, H, W) feature map."""
    with torch.no_grad():
        f = feat.detach().float()
        b, c, h, w = f.shape
        # Pool spatial tokens if huge so SVD stays <1ms on GPU
        if h * w > 256:
            f = F.adaptive_avg_pool2d(f, (16, 16))
        x = f.permute(0, 2, 3, 1).reshape(-1, c)  # (N_tok, C)
        x = x - x.mean(dim=0, keepdim=True)
        # Gram / covariance (C x C) for speed
        gram = (x.T @ x) / max(x.shape[0] - 1, 1)
        eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
        s = torch.sqrt(eigvals)
        s_sum = float(s.sum().item())
        if s_sum <= 1e-12:
            return 0.0
        p = (s / s_sum).clamp_min(1e-12)
        ent = -float((p * torch.log(p)).sum().item())
        return float(math.exp(ent))


def _fpn_hook_targets(model: nn.Module, family: str) -> list[tuple[str, nn.Module]]:
    """Return canonical multi-scale neck/FPN modules to probe across all 5 families."""
    targets: list[tuple[str, nn.Module]] = []
    if family in TV_FAMILIES and hasattr(model, "backbone"):
        targets.append(("fpn", model.backbone))
    elif family in YOLO_FAMILIES and hasattr(model, "model"):
        # Standard YOLO11/v8 Detect head receives P3, P4, P5 as inputs; hook Detect pre-input!
        targets.append(("detect_in", model.model[-1]))
    elif family == "rtdetr_l" and hasattr(model, "model"):
        targets.append(("decoder_in", model.model[-1]))
    return targets


@torch.no_grad()
def extract_fpn_spectra_and_roi_feats(
    model: nn.Module,
    family: str,
    x_tensor: torch.Tensor,
    R: int,
    roi_boxes_per_img: list[np.ndarray] | None,
    device: torch.device,
    batch_size: int = 8,
    roi_dim: int = 256,
) -> dict[str, Any]:
    """Capture FPN effective rank per scale + ROI-aligned fp16 features for unified candidate pool."""
    model.eval()
    hook_specs = _fpn_hook_targets(model, family)
    captured_maps: list[list[torch.Tensor]] = []

    def _collect_tensors(obj: Any) -> list[torch.Tensor]:
        out = []
        if isinstance(obj, torch.Tensor) and obj.ndim == 4:
            out.append(obj.detach())
        elif isinstance(obj, dict):
            for k in sorted(obj.keys()):
                if str(k) != "pool" and isinstance(obj[k], torch.Tensor) and obj[k].ndim == 4:
                    out.append(obj[k].detach())
        elif isinstance(obj, (list, tuple)):
            for it in obj:
                out.extend(_collect_tensors(it))
        return out

    erank_per_scale: dict[int, list[float]] = {}
    energy_per_scale: dict[int, list[float]] = {}
    roi_feats_all: list[np.ndarray] = []

    for s in range(0, x_tensor.shape[0], batch_size):
        xb = x_tensor[s:s + batch_size].to(device, non_blocking=True)
        captured_maps.clear()
        hooks = []

        for hname, hmod in hook_specs:
            if hname in ("detect_in", "decoder_in"):
                def _pre(_m, inp):
                    captured_maps.append(_collect_tensors(inp))
                hooks.append(hmod.register_forward_pre_hook(_pre))
            else:
                def _post(_m, _inp, out):
                    captured_maps.append(_collect_tensors(out))
                hooks.append(hmod.register_forward_hook(_post))

        try:
            use_bf16 = (device.type == "cuda") and (family not in YOLO_FAMILIES)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                model(xb)
        finally:
            for h in hooks:
                h.remove()

        fmaps = captured_maps[0] if captured_maps else []
        for si, fm in enumerate(fmaps[:4]):
            erank_per_scale.setdefault(si, []).append(effective_rank_2d(fm))
            energy_per_scale.setdefault(si, []).append(float(fm.detach().float().pow(2).mean().item()))

        if roi_boxes_per_img is not None:
            # Pick highest-resolution pyramid map (usually P3 / index 0) for ROI-Align
            if fmaps:
                f0 = fmaps[0].float()
                spatial_scale = float(f0.shape[-1]) / float(R)
                c_in = f0.shape[1]
                for bi in range(xb.shape[0]):
                    boxes_np = roi_boxes_per_img[s + bi]
                    if boxes_np.shape[0] == 0:
                        roi_feats_all.append(np.zeros((0, min(c_in, roi_dim)), dtype=np.float16))
                        continue
                    b_t = torch.from_numpy(boxes_np[:, :4].astype(np.float32)).to(device)
                    idx_t = torch.full((b_t.shape[0], 1), float(bi), device=device, dtype=torch.float32)
                    rois = torch.cat([idx_t, b_t], dim=1)
                    pooled = roi_align(f0, rois, output_size=(1, 1), spatial_scale=spatial_scale, aligned=True)
                    pooled = pooled.flatten(1)  # (K, C)
                    if pooled.shape[1] > roi_dim:
                        pooled = F.adaptive_avg_pool1d(pooled.unsqueeze(1), roi_dim).squeeze(1)
                    roi_feats_all.append(pooled.detach().cpu().numpy().astype(np.float16))
            else:
                for _ in range(xb.shape[0]):
                    roi_feats_all.append(np.zeros((0, roi_dim), dtype=np.float16))

    return {
        "fpn_erank_by_scale": {f"P{k}": round(float(np.mean(v)), 3) for k, v in erank_per_scale.items()},
        "fpn_energy_by_scale": {f"P{k}": round(float(np.mean(v)), 5) for k, v in energy_per_scale.items()},
        "roi_feats": roi_feats_all,
    }


@torch.no_grad()
def infer_prenms_candidates(
    model: nn.Module,
    family: str,
    x_tensor: torch.Tensor,
    R: int,
    nc: int,
    device: torch.device,
    top_k: int = 256,
    conf_min: float = 0.01,
    batch_size: int = 16,
    hflip_unmap: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Extract Pre-NMS / raw dense top-K candidates with FULL class probability vectors.

    Returns per-image dict:
      - `boxes`: (K, 4) float32 xyxy in [0, R]
      - `probs`: (K, nc) float16 full class probability vector
      - `max_prob`: (K,) float32
      - `cls_id`: (K,) int16
    """
    model.eval()
    results: list[dict[str, np.ndarray]] = []
    Rf = float(R)

    if family in YOLO_FAMILIES:
        for s in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[s:s + batch_size].to(device, non_blocking=True)
            out = model(xb)
            pred = out[0] if isinstance(out, (list, tuple)) else out  # (B, 4+nc, N_anc)
            if pred.ndim == 3 and pred.shape[1] == 4 + nc:
                pred = pred.transpose(1, 2)  # (B, N_anc, 4+nc)
            for bi in range(pred.shape[0]):
                p = pred[bi].detach().float()
                cls_p = p[:, 4:4 + nc]
                # Ultralytics inference output already has sigmoid applied to cls scores
                max_p, cid = cls_p.max(dim=1)
                mask = max_p >= conf_min
                if not mask.any():
                    results.append({
                        "boxes": np.zeros((0, 4), dtype=np.float32),
                        "probs": np.zeros((0, nc), dtype=np.float16),
                        "max_prob": np.zeros((0,), dtype=np.float32),
                        "cls_id": np.zeros((0,), dtype=np.int16),
                    })
                    continue
                idx = torch.where(mask)[0]
                mp_sub = max_p[idx]
                if mp_sub.numel() > top_k:
                    top_loc = torch.topk(mp_sub, k=top_k, largest=True).indices
                    idx = idx[top_loc]
                sub_b = p[idx, :4]
                cx, cy, bw, bh = sub_b[:, 0], sub_b[:, 1], sub_b[:, 2], sub_b[:, 3]
                x1 = (cx - 0.5 * bw).clamp(0.0, Rf)
                y1 = (cy - 0.5 * bh).clamp(0.0, Rf)
                x2 = (cx + 0.5 * bw).clamp(0.0, Rf)
                y2 = (cy + 0.5 * bh).clamp(0.0, Rf)
                if hflip_unmap:
                    x1, x2 = Rf - x2, Rf - x1
                boxes = torch.stack([x1, y1, x2, y2], dim=1).cpu().numpy().astype(np.float32)
                probs = cls_p[idx].clamp(0.0, 1.0).cpu().numpy().astype(np.float16)
                mp = max_p[idx].cpu().numpy().astype(np.float32)
                cl = cid[idx].cpu().numpy().astype(np.int16)
                results.append({"boxes": boxes, "probs": probs, "max_prob": mp, "cls_id": cl})
        return results

    if family == "rtdetr_l":
        use_bf16 = (device.type == "cuda")
        for s in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[s:s + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb)
            # out[1][0][-1]: (B, 300, 4) norm cxcywh; out[1][1][-1]: (B, 300, nc) raw logits
            dec_boxes = out[1][0][-1].detach().float()
            dec_probs = torch.sigmoid(out[1][1][-1].detach().float())
            for bi in range(dec_boxes.shape[0]):
                max_p, cid = dec_probs[bi].max(dim=1)
                mask = max_p >= conf_min
                if not mask.any():
                    results.append({
                        "boxes": np.zeros((0, 4), dtype=np.float32),
                        "probs": np.zeros((0, nc), dtype=np.float16),
                        "max_prob": np.zeros((0,), dtype=np.float32),
                        "cls_id": np.zeros((0,), dtype=np.int16),
                    })
                    continue
                idx = torch.where(mask)[0]
                if idx.numel() > top_k:
                    idx = idx[torch.topk(max_p[idx], k=top_k).indices]
                b = dec_boxes[bi, idx]
                cx, cy, bw, bh = b[:, 0] * Rf, b[:, 1] * Rf, b[:, 2] * Rf, b[:, 3] * Rf
                x1 = (cx - 0.5 * bw).clamp(0.0, Rf)
                y1 = (cy - 0.5 * bh).clamp(0.0, Rf)
                x2 = (cx + 0.5 * bw).clamp(0.0, Rf)
                y2 = (cy + 0.5 * bh).clamp(0.0, Rf)
                if hflip_unmap:
                    x1, x2 = Rf - x2, Rf - x1
                boxes = torch.stack([x1, y1, x2, y2], dim=1).cpu().numpy().astype(np.float32)
                probs = dec_probs[bi, idx].cpu().numpy().astype(np.float16)
                mp = max_p[idx].cpu().numpy().astype(np.float32)
                cl = cid[idx].cpu().numpy().astype(np.int16)
                results.append({"boxes": boxes, "probs": probs, "max_prob": mp, "cls_id": cl})
        return results

    # TorchVision families (Faster R-CNN, RetinaNet, FCOS): loose NMS (0.85) + low conf preserves dense candidates
    dl = infer_dets_list_adapter(
        model, family, x_tensor, R=R, nc=nc, device=device,
        conf=conf_min, iou=0.85, max_det=top_k, batch_size=batch_size,
    )
    for arr in dl:
        if arr.shape[0] == 0:
            results.append({
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "probs": np.zeros((0, nc), dtype=np.float16),
                "max_prob": np.zeros((0,), dtype=np.float32),
                "cls_id": np.zeros((0,), dtype=np.int16),
            })
            continue
        boxes = arr[:, :4].astype(np.float32).copy()
        if hflip_unmap:
            x1_old, x2_old = boxes[:, 0].copy(), boxes[:, 2].copy()
            boxes[:, 0] = np.clip(Rf - x2_old, 0.0, Rf)
            boxes[:, 2] = np.clip(Rf - x1_old, 0.0, Rf)
        mp = arr[:, 4].astype(np.float32)
        cl = np.rint(arr[:, 5]).astype(np.int16).clip(0, nc - 1)
        probs = np.zeros((arr.shape[0], nc), dtype=np.float16)
        probs[np.arange(arr.shape[0]), cl] = mp.astype(np.float16)
        results.append({"boxes": boxes, "probs": probs, "max_prob": mp, "cls_id": cl})
    return results


@torch.no_grad()
def run_intervention_inference(
    model: nn.Module,
    family: str,
    nc: int,
    R_base: int,
    x_base: torch.Tensor,
    rows: list[dict[str, Any]],
    ds_root: str,
    cond_id: str,
    spec: InterventionSpec,
    device: torch.device,
    top_k: int = 256,
    conf_min: float = 0.015,
    batch_size: int = 12,
) -> tuple[list[dict[str, np.ndarray]], list[np.ndarray]]:
    """Run one intervention from the 36-spec bank, returning both:
       1. Pre-NMS top-K dense candidates (`list[dict]`)
       2. Standard Post-NMS detections (`list[ndarray (K, 6)]`) in R_base coords.
    """
    if spec.kind == "native_scale":
        R_hi = int(math.ceil((R_base * float(spec.param)) / 32.0) * 32)
        prenms_out: list[dict[str, np.ndarray]] = []
        post_out: list[np.ndarray] = []
        with dynamic_tv_scale(model, family, R_hi):
            bs_hi = max(2, batch_size // 2) if R_hi > R_base else batch_size
            for s in range(0, len(rows), bs_hi):
                sub_rows = rows[s:s + bs_hi]
                tensors, whs = [], []
                for r in sub_rows:
                    bgr = _load_bgr_or_fallback(r, ds_root)
                    H, W = bgr.shape[:2]
                    whs.append((W, H))
                    t = S.sample_condition(bgr, cond_id, R_hi)
                    tensors.append(torch.from_numpy(np.ascontiguousarray(t / np.float32(255.0))))
                xb_hi = torch.stack(tensors, dim=0)
                dl_post = infer_dets_list_adapter(
                    model, family, xb_hi, R=R_hi, nc=nc, device=device,
                    conf=0.05, iou=0.7, max_det=150, batch_size=len(sub_rows),
                )
                pn_hi = infer_prenms_candidates(
                    model, family, xb_hi, R=R_hi, nc=nc, device=device,
                    top_k=top_k, conf_min=conf_min, batch_size=len(sub_rows),
                )
                for arr_p, pn_d, (W, H) in zip(dl_post, pn_hi, whs):
                    post_out.append(_map_hi_boxes_to_base(arr_p, W, H, R_hi, R_base, hflip=False).astype(np.float32))
                    if pn_d["boxes"].shape[0] == 0:
                        prenms_out.append(pn_d)
                    else:
                        tmp = np.concatenate([pn_d["boxes"], pn_d["max_prob"][:, None], pn_d["cls_id"][:, None]], axis=1)
                        # Map boxes preserving index correspondence
                        g_hi = S.letterbox_geometry(W, H, R_hi)
                        g_base = S.letterbox_geometry(W, H, R_base)
                        bx = pn_d["boxes"].astype(np.float64).copy()
                        bx[:, [0, 2]] = np.clip((bx[:, [0, 2]] - float(g_hi["pad_left"])) / float(g_hi["scale"]), 0.0, float(W))
                        bx[:, [1, 3]] = np.clip((bx[:, [1, 3]] - float(g_hi["pad_top"])) / float(g_hi["scale"]), 0.0, float(H))
                        bx[:, [0, 2]] = np.clip(bx[:, [0, 2]] * float(g_base["scale"]) + float(g_base["pad_left"]), 0.0, float(R_base))
                        bx[:, [1, 3]] = np.clip(bx[:, [1, 3]] * float(g_base["scale"]) + float(g_base["pad_top"]), 0.0, float(R_base))
                        prenms_out.append({
                            "boxes": bx.astype(np.float32),
                            "probs": pn_d["probs"],
                            "max_prob": pn_d["max_prob"],
                            "cls_id": pn_d["cls_id"],
                        })
        return prenms_out, post_out

    if spec.kind == "tile_2x2":
        tile_dict = infer_native_tile_2x2(
            model, family, nc, R_base, rows, ds_root, cond_id, device,
            tile_frac=0.58, eval_bs=max(8, batch_size), conf=0.05, max_det=180,
        )
        post_out = [tile_dict[i + 1].astype(np.float32) for i in range(len(rows))]
        prenms_out = []
        for arr in post_out:
            cl = np.rint(arr[:, 5]).astype(np.int16).clip(0, nc - 1) if arr.shape[0] > 0 else np.zeros((0,), dtype=np.int16)
            probs = np.zeros((arr.shape[0], nc), dtype=np.float16)
            if arr.shape[0] > 0:
                probs[np.arange(arr.shape[0]), cl] = arr[:, 4].astype(np.float16)
            prenms_out.append({
                "boxes": arr[:, :4].astype(np.float32) if arr.shape[0] > 0 else np.zeros((0, 4), dtype=np.float32),
                "probs": probs,
                "max_prob": arr[:, 4].astype(np.float32) if arr.shape[0] > 0 else np.zeros((0,), dtype=np.float32),
                "cls_id": cl,
            })
        return prenms_out, post_out

    # Pixel or Internal BN intervention at R_base
    x_mod = apply_image_intervention_tensor(x_base, spec)
    hflip_unmap = (spec.kind == "hflip")
    with apply_internal_bn_intervention(model, spec, x_mod, device, batch_size=batch_size):
        prenms_out = infer_prenms_candidates(
            model, family, x_mod, R=R_base, nc=nc, device=device,
            top_k=top_k, conf_min=conf_min, batch_size=batch_size, hflip_unmap=hflip_unmap,
        )
        dl_post = infer_dets_list_adapter(
            model, family, x_mod, R=R_base, nc=nc, device=device,
            conf=0.05, iou=0.7, max_det=150, batch_size=batch_size,
        )
        post_out = []
        Rf = float(R_base)
        for arr in dl_post:
            a = arr.astype(np.float32).copy()
            if hflip_unmap and a.shape[0] > 0:
                x1o, x2o = a[:, 0].copy(), a[:, 2].copy()
                a[:, 0] = np.clip(Rf - x2o, 0.0, Rf)
                a[:, 2] = np.clip(Rf - x1o, 0.0, Rf)
            post_out.append(a)
    return prenms_out, post_out


# =============================================================================
# 3. Trajectory Alignment, Directional Jacobians, Spectral Features & GT Attribution
# =============================================================================

def _roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with tie handling (zero sklearn dependency)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    s_sorted = y_score[order]
    y_sorted = y_true[order]
    # Average ranks for ties
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_s = y_true[order]
    tp_cum = np.cumsum(y_s)
    prec = tp_cum / np.arange(1, len(y_s) + 1, dtype=np.float64)
    return float(prec[y_s == 1].sum() / n_pos)


def build_unified_trajectories_and_diagnostics(
    specs: list[InterventionSpec],
    post_by_spec: dict[str, list[np.ndarray]],
    prenms_by_spec: dict[str, list[dict[str, np.ndarray]]],
    gts_by_img_idx: list[list[tuple[int, list[float]]]],
    nc: int,
    R_base: int,
    iou_cluster: float = 0.50,
    min_score_pool: float = 0.12,
    max_cands_per_img: int = 120,
) -> dict[str, Any]:
    """Align candidates across all 36 interventions into unified spatial trajectories,
    compute directional Jacobians, curvature, SVD spectral features, and offline GT tags."""
    K = len(specs)
    spec_names = [sp.name for sp in specs]
    spec_axes = [sp.axis for sp in specs]
    u_mat = np.array([sp.u_vec for sp in specs], dtype=np.float32)  # (K, 6)

    # Ordered indices along continuous axes for finite-difference Jacobian & curvature
    axis_chains: dict[str, list[int]] = {
        "photometric": [spec_names.index(n) for n in ["gamma_045", "gamma_060", "gamma_075", "gamma_090", "orig", "gamma_115", "gamma_135", "gamma_160"]],
        "frequency": [spec_names.index(n) for n in ["lp_s13", "lp_s07", "orig", "hp_g04", "hp_g09", "hp_g15"]],
        "scale": [spec_names.index(n) for n in ["scale_075", "orig", "nat_768", "nat_960", "nat_1120"]],
        "noise_contrast": [spec_names.index(n) for n in ["contrast_075", "orig", "contrast_130"]],
        "internal": [spec_names.index(n) for n in ["orig", "mixnorm_a010", "mixnorm_a025", "mixnorm_a050", "mixnorm_a080"]],
    }
    axis_u_coord = {"photometric": 0, "frequency": 1, "scale": 3, "noise_contrast": 4, "internal": 5}

    n_imgs = len(gts_by_img_idx)
    all_boxes: list[np.ndarray] = []         # per-image (M_i, 4)
    all_score_traj: list[np.ndarray] = []    # per-image (M_i, K)
    all_cls_traj: list[np.ndarray] = []      # per-image (M_i, K) int16 (-1 if absent)
    all_box_iou_traj: list[np.ndarray] = []  # per-image (M_i, K) IoU with consensus box
    all_jac: list[np.ndarray] = []           # per-image (M_i, 5) directional Jacobian d s / d u_a
    all_curv: list[np.ndarray] = []          # per-image (M_i, 5) second-order curvature
    all_features: list[np.ndarray] = []      # per-image (M_i, 12) summary identifiability features
    all_gt_tags: list[np.ndarray] = []       # per-image (M_i,) int8: 0=FP_bg, 1=TP, 2=FP_cls, 3=FP_loc, 4=FN_recov
    all_gt_iou: list[np.ndarray] = []

    n_gt_total = 0
    n_gt_orig_hit = 0
    n_gt_any_hit = 0
    n_gt_recov = 0

    for img_i in range(n_imgs):
        # 1. Pool post-NMS detections across all 36 interventions to form unified candidate anchors
        pool = []
        for ki, sname in enumerate(spec_names):
            arr = post_by_spec[sname][img_i]
            if arr.shape[0] == 0:
                continue
            sub = arr[arr[:, 4] >= min_score_pool]
            for r in sub:
                pool.append((float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[5]), ki))
        pool.sort(key=lambda t: -t[4])

        clusters: list[dict[str, Any]] = []
        for r in pool:
            bx = np.array(r[:4], dtype=np.float64)
            best_ci, best_iou = -1, iou_cluster
            for ci, cl in enumerate(clusters):
                if r[6] in cl["seen"]:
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
                cl["seen"].add(r[6])
                w = r[4]
                cl["box"] = (cl["box"] * cl["w"] + bx * w) / max(cl["w"] + w, 1e-9)
                cl["w"] += w
                cl["max_sc"] = max(cl["max_sc"], w)
            else:
                if len(clusters) < max_cands_per_img * 2:
                    clusters.append({"box": bx, "w": r[4], "seen": {r[6]}, "max_sc": r[4]})

        # Sort clusters by total support weight and keep top `max_cands_per_img`
        clusters.sort(key=lambda c: -(c["w"] + 0.5 * c["max_sc"]))
        clusters = clusters[:max_cands_per_img]
        M = len(clusters)
        if M == 0:
            all_boxes.append(np.zeros((0, 4), dtype=np.float32))
            all_score_traj.append(np.zeros((0, K), dtype=np.float32))
            all_cls_traj.append(np.full((0, K), -1, dtype=np.int16))
            all_box_iou_traj.append(np.zeros((0, K), dtype=np.float32))
            all_jac.append(np.zeros((0, 5), dtype=np.float32))
            all_curv.append(np.zeros((0, 5), dtype=np.float32))
            all_features.append(np.zeros((0, 12), dtype=np.float32))
            all_gt_tags.append(np.zeros((0,), dtype=np.int8))
            all_gt_iou.append(np.zeros((0,), dtype=np.float32))
            n_gt_total += len(gts_by_img_idx[img_i])
            continue

        c_boxes = np.stack([c["box"] for c in clusters], axis=0).astype(np.float32)  # (M, 4)
        score_traj = np.zeros((M, K), dtype=np.float32)
        cls_traj = np.full((M, K), -1, dtype=np.int16)
        iou_traj = np.zeros((M, K), dtype=np.float32)

        # 2. Match every unified box against Pre-NMS dense candidates across all 36 interventions
        #    (gives smooth continuous response curves even below Post-NMS threshold!)
        for ki, sname in enumerate(spec_names):
            pn = prenms_by_spec[sname][img_i]
            if pn["boxes"].shape[0] == 0:
                continue
            imat = _iou_mat(c_boxes, pn["boxes"])  # (M, N_pn)
            for mi in range(M):
                hit = np.where(imat[mi] >= 0.45)[0]
                if hit.size == 0:
                    continue
                best_j = hit[int(np.argmax(pn["max_prob"][hit]))]
                score_traj[mi, ki] = float(pn["max_prob"][best_j])
                cls_traj[mi, ki] = int(pn["cls_id"][best_j])
                iou_traj[mi, ki] = float(imat[mi, best_j])

        # 3. Compute numerical directional Jacobians & curvature along the 5 continuous axes
        jac_mat = np.zeros((M, 5), dtype=np.float32)
        curv_mat = np.zeros((M, 5), dtype=np.float32)
        for ai, aname in enumerate(["photometric", "frequency", "scale", "noise_contrast", "internal"]):
            chain = axis_chains[aname]
            u_vals = u_mat[chain, axis_u_coord[aname]]
            s_vals = score_traj[:, chain]  # (M, L)
            # Central slope near origin + max positive derivative along axis
            du = np.diff(u_vals)
            du = np.where(np.abs(du) < 1e-4, 1e-4, du)
            ds_du = np.diff(s_vals, axis=1) / du[None, :]  # (M, L-1)
            jac_mat[:, ai] = np.mean(ds_du, axis=1)
            if ds_du.shape[1] >= 2:
                d2 = np.diff(ds_du, axis=1)
                curv_mat[:, ai] = np.mean(np.abs(d2), axis=1)

        # 4. Compute rich 12-dim per-candidate Identifiability Feature Vector:
        #   [0] orig_score        [1] wbf_mean_score     [2] max_score
        #   [3] frac_active_020   [4] n_axes_active      [5] mean_iou_tightness
        #   [6] cls_agreement     [7] traj_smoothness    [8] jac_norm
        #   [9] curv_mean         [10] peak_to_second_ratio  [11] scale_gain (nat960/tile - orig)
        feats = np.zeros((M, 12), dtype=np.float32)
        orig_sc = score_traj[:, 0]
        feats[:, 0] = orig_sc
        feats[:, 1] = score_traj.mean(axis=1)
        feats[:, 2] = score_traj.max(axis=1)
        active_mask = score_traj >= 0.20
        feats[:, 3] = active_mask.mean(axis=1)
        # Count distinct physical/internal axes where candidate is active (>=0.20)
        uniq_axes = ["photometric", "frequency", "color", "scale", "noise_contrast", "internal"]
        ax_hits = np.zeros((M, len(uniq_axes)), dtype=np.float32)
        for uai, ua in enumerate(uniq_axes):
            idxs = [k for k, a in enumerate(spec_axes) if a == ua]
            ax_hits[:, uai] = (score_traj[:, idxs].max(axis=1) >= 0.20).astype(np.float32)
        feats[:, 4] = ax_hits.sum(axis=1) / float(len(uniq_axes))
        # Mean IoU tightness over active interventions
        act_cnt = np.maximum(active_mask.sum(axis=1), 1)
        feats[:, 5] = (iou_traj * active_mask).sum(axis=1) / act_cnt
        # Class agreement among active interventions
        maj_cls = np.zeros(M, dtype=np.int16)
        for mi in range(M):
            valid_c = cls_traj[mi, active_mask[mi]]
            valid_c = valid_c[valid_c >= 0]
            if valid_c.size == 0:
                valid_c = cls_traj[mi, cls_traj[mi] >= 0]
            if valid_c.size > 0:
                vals, cnts = np.unique(valid_c, return_counts=True)
                best_k = int(np.argmax(cnts))
                maj_cls[mi] = int(vals[best_k])
                feats[mi, 6] = float(cnts[best_k]) / float(valid_c.size)
            else:
                maj_cls[mi] = -1
        # Trajectory smoothness along photometric + scale chains (1 - normalized TV)
        tv_p = np.abs(np.diff(score_traj[:, axis_chains["photometric"]], axis=1)).mean(axis=1)
        tv_s = np.abs(np.diff(score_traj[:, axis_chains["scale"]], axis=1)).mean(axis=1)
        feats[:, 7] = 1.0 - np.clip(0.5 * (tv_p + tv_s) * 2.5, 0.0, 1.0)
        feats[:, 8] = np.linalg.norm(jac_mat, axis=1)
        feats[:, 9] = curv_mat.mean(axis=1)
        # Response plateau vs narrow spike: ratio of 4th-highest score to 1st-highest score
        sorted_sc = np.sort(score_traj, axis=1)[:, ::-1]
        feats[:, 10] = sorted_sc[:, min(3, K - 1)] / np.maximum(sorted_sc[:, 0], 1e-4)
        idx_n960 = spec_names.index("nat_960")
        idx_tile = spec_names.index("tile_2x2")
        feats[:, 11] = np.maximum(score_traj[:, idx_n960], score_traj[:, idx_tile]) - orig_sc

        # 5. Strictly offline GT attribution (never used by any algorithm, diagnostic only!)
        gts = gts_by_img_idx[img_i]
        gt_tags = np.zeros(M, dtype=np.int8)   # 0 = FP_bg
        gt_iou = np.zeros(M, dtype=np.float32)
        n_gt_total += len(gts)
        if gts:
            gt_boxes = np.array([g[1] for g in gts], dtype=np.float32)
            gt_cls = np.array([g[0] for g in gts], dtype=np.int32)
            gmat = _iou_mat(c_boxes, gt_boxes)  # (M, G)
            best_g = gmat.argmax(axis=1)
            best_giou = gmat.max(axis=1)
            gt_iou = best_giou.astype(np.float32)
            for mi in range(M):
                gi = int(best_g[mi])
                iv = float(best_giou[mi])
                if iv >= 0.50:
                    if int(maj_cls[mi]) == int(gt_cls[gi]):
                        # Distinguish Orig TP (orig_sc >= 0.25) vs Recoverable FN (orig_sc < 0.25)
                        gt_tags[mi] = 1 if orig_sc[mi] >= 0.25 else 4
                    else:
                        gt_tags[mi] = 2  # FP_cls (right location, wrong class)
                elif iv >= 0.15:
                    gt_tags[mi] = 3      # FP_loc (poor localization)
                else:
                    gt_tags[mi] = 0      # FP_bg
            # GT-level coverage stats
            for gi in range(len(gts)):
                matched = (gmat[:, gi] >= 0.50) & (maj_cls == gt_cls[gi])
                if np.any(matched):
                    n_gt_any_hit += 1
                    if np.any(orig_sc[matched] >= 0.25):
                        n_gt_orig_hit += 1
                    else:
                        n_gt_recov += 1

        all_boxes.append(c_boxes)
        all_score_traj.append(score_traj)
        all_cls_traj.append(cls_traj)
        all_box_iou_traj.append(iou_traj)
        all_jac.append(jac_mat)
        all_curv.append(curv_mat)
        all_features.append(feats)
        all_gt_tags.append(gt_tags)
        all_gt_iou.append(gt_iou)

    # 6. Aggregate Hypothesis Test H1 (Identifiability AUROC) & H2 (Active OED)
    flat_feat = np.concatenate(all_features, axis=0) if all_features else np.zeros((0, 12), dtype=np.float32)
    flat_traj = np.concatenate(all_score_traj, axis=0) if all_score_traj else np.zeros((0, K), dtype=np.float32)
    flat_tags = np.concatenate(all_gt_tags, axis=0) if all_gt_tags else np.zeros((0,), dtype=np.int8)
    flat_jac = np.concatenate(all_jac, axis=0) if all_jac else np.zeros((0, 5), dtype=np.float32)

    # Construct an unsupervised, zero-GT IDSI Trajectory+Consistency score:
    # Combines multi-axis corroboration, plateau stability (not narrow spike), IoU tightness, class stability, and mean response
    idsi_unsup_score = (
        0.28 * flat_feat[:, 1]      # mean trajectory response
        + 0.22 * flat_feat[:, 4]    # cross-axis corroboration (distinct physical/internal axes)
        + 0.18 * flat_feat[:, 5]    # spatial IoU tightness
        + 0.14 * flat_feat[:, 6]    # class stability across interventions
        + 0.10 * flat_feat[:, 10]   # plateau-vs-spike ratio (4th / 1st)
        + 0.08 * flat_feat[:, 7]    # trajectory smoothness (low TV)
    ) if flat_feat.shape[0] > 0 else np.zeros((0,), dtype=np.float32)

    # H1a: All True Objects (TP + FN_recov: tags in {1, 4}) vs All FPs (tags in {0, 2, 3})
    y_all_tp = np.isin(flat_tags, [1, 4]).astype(np.int32)
    # H1b: THE CRITICAL IDENTIFIABILITY TEST — Candidates MISSED by orig (orig_sc < 0.25):
    #      Recoverable FN (tag == 4) vs Intervention-Induced FP (orig_sc < 0.25 & tag in {0, 2, 3})
    missed_mask = (flat_feat[:, 0] < 0.25) if flat_feat.shape[0] > 0 else np.zeros((0,), dtype=bool)
    y_fn_vs_fp = (flat_tags[missed_mask] == 4).astype(np.int32) if missed_mask.any() else np.zeros((0,), dtype=np.int32)

    h1_identifiability = {
        "n_total_candidates": int(flat_feat.shape[0]),
        "tag_counts": {
            "TP_orig": int((flat_tags == 1).sum()),
            "FN_recovered": int((flat_tags == 4).sum()),
            "FP_bg": int((flat_tags == 0).sum()),
            "FP_cls": int((flat_tags == 2).sum()),
            "FP_loc": int((flat_tags == 3).sum()),
        },
        "gt_coverage": {
            "n_gt": int(n_gt_total),
            "orig_recall_pct": round(100.0 * n_gt_orig_hit / max(n_gt_total, 1), 2),
            "oracle36_recall_pct": round(100.0 * n_gt_any_hit / max(n_gt_total, 1), 2),
            "recoverable_fn_gain_pp": round(100.0 * n_gt_recov / max(n_gt_total, 1), 2),
        },
        "all_tp_vs_fp_auroc": {
            "orig_conf": round(_roc_auc_score_np(y_all_tp, flat_feat[:, 0]), 4) if flat_feat.shape[0] else None,
            "wbf_mean": round(_roc_auc_score_np(y_all_tp, flat_feat[:, 1]), 4) if flat_feat.shape[0] else None,
            "max_score": round(_roc_auc_score_np(y_all_tp, flat_feat[:, 2]), 4) if flat_feat.shape[0] else None,
            "idsi_traj_unsup": round(_roc_auc_score_np(y_all_tp, idsi_unsup_score), 4) if flat_feat.shape[0] else None,
        },
        "fn_recov_vs_induced_fp_auroc": {
            "n_missed_cands": int(missed_mask.sum()),
            "n_fn_recov": int(y_fn_vs_fp.sum()),
            "orig_conf": round(_roc_auc_score_np(y_fn_vs_fp, flat_feat[missed_mask, 0]), 4) if missed_mask.any() else None,
            "wbf_mean": round(_roc_auc_score_np(y_fn_vs_fp, flat_feat[missed_mask, 1]), 4) if missed_mask.any() else None,
            "max_score": round(_roc_auc_score_np(y_fn_vs_fp, flat_feat[missed_mask, 2]), 4) if missed_mask.any() else None,
            "cross_axis_corrob": round(_roc_auc_score_np(y_fn_vs_fp, flat_feat[missed_mask, 4]), 4) if missed_mask.any() else None,
            "plateau_ratio": round(_roc_auc_score_np(y_fn_vs_fp, flat_feat[missed_mask, 10]), 4) if missed_mask.any() else None,
            "idsi_traj_unsup": round(_roc_auc_score_np(y_fn_vs_fp, idsi_unsup_score[missed_mask]), 4) if missed_mask.any() else None,
            "idsi_traj_ap": round(_average_precision_np(y_fn_vs_fp, idsi_unsup_score[missed_mask]), 4) if missed_mask.any() else None,
            "max_score_ap": round(_average_precision_np(y_fn_vs_fp, flat_feat[missed_mask, 2]), 4) if missed_mask.any() else None,
        },
    }

    # 7. Hypothesis Test H2: D-Optimal Experimental Design (OED) using Unsupervised Response Information Matrix
    #    Each intervention k has response-shift profile delta_k = score_traj[:, k] - score_traj[:, 0]
    #    Project delta matrix (K x M) onto its top-d principal response modes (d=12, 100% unsupervised!)
    #    to form per-intervention Jacobian vector g_k in R^d, then maximize logdet(sum_{k in S} g_k g_k^T + lam I)!
    h2_oed = run_unsupervised_oed_analysis(
        spec_names=spec_names,
        flat_traj=flat_traj,
        flat_tags=flat_tags,
        orig_sc=flat_feat[:, 0] if flat_feat.shape[0] else np.zeros((0,), dtype=np.float32),
        budgets=(2, 4, 6, 8, 12),
    )

    return {
        "h1_identifiability": h1_identifiability,
        "h2_oed": h2_oed,
        "tensors": {
            "spec_names": spec_names,
            "u_mat": u_mat,
            "boxes": all_boxes,
            "score_traj": all_score_traj,
            "cls_traj": all_cls_traj,
            "iou_traj": all_box_iou_traj,
            "jac": all_jac,
            "curv": all_curv,
            "features": all_features,
            "gt_tags": all_gt_tags,
            "gt_iou": all_gt_iou,
        },
    }


def run_unsupervised_oed_analysis(
    spec_names: list[str],
    flat_traj: np.ndarray,
    flat_tags: np.ndarray,
    orig_sc: np.ndarray,
    budgets: tuple[int, ...] = (2, 4, 6, 8, 12),
    d_proj: int = 12,
    lam: float = 0.05,
) -> dict[str, Any]:
    """Unsupervised D-Optimal Experimental Design over the 36-intervention bank.

    Always includes `orig` (index 0) as probe 0, then greedily selects K additional probes
    maximizing log-det(I(S) + lam*I) where I(S) = sum_{u in S} g_u g_u^T from the
    unsupervised intervention response-shift spectrum (ZERO GT used for selection!).
    Evaluates offline FN recovery coverage and FN-vs-FP AUROC vs random-K subsets.
    """
    K = len(spec_names)
    if flat_traj.shape[0] < 10:
        return {"selected_order": [], "budgets": {}}

    # Unsupervised response-shift matrix D: (K, M)
    D_shift = (flat_traj - flat_traj[:, 0:1]).T.astype(np.float64)  # (K, M)
    # Normalize per candidate to prevent high-count trivial patterns dominating
    col_norm = np.linalg.norm(D_shift, axis=0, keepdims=True) + 1e-6
    D_norm = D_shift / col_norm
    # SVD to get low-dim unsupervised observational Jacobian embeddings g_k in R^d
    U_svd, S_svd, _ = np.linalg.svd(D_norm, full_matrices=False)
    d = min(d_proj, U_svd.shape[1])
    G = U_svd[:, :d] * S_svd[:d][None, :]  # (K, d)

    # Greedy submodular D-optimal selection (always starts from orig=0)
    selected: list[int] = [0]
    info_mat = lam * np.eye(d, dtype=np.float64) + np.outer(G[0], G[0])
    max_b = max(budgets)
    while len(selected) <= max_b and len(selected) < K:
        sign0, ld0 = np.linalg.slogdet(info_mat)
        best_k, best_gain = -1, -1e18
        for k in range(1, K):
            if k in selected:
                continue
            cand = info_mat + np.outer(G[k], G[k])
            _, ld1 = np.linalg.slogdet(cand)
            gain = ld1 - ld0
            if gain > best_gain:
                best_gain = gain
                best_k = k
        if best_k < 0:
            break
        selected.append(best_k)
        info_mat = info_mat + np.outer(G[best_k], G[best_k])

    fn_mask = (flat_tags == 4)
    n_fn_oracle = int(fn_mask.sum())
    missed_mask = orig_sc < 0.25
    y_fn = (flat_tags[missed_mask] == 4).astype(np.int32)

    rng = np.random.default_rng(42)
    budget_res: dict[str, Any] = {}
    for b in budgets:
        sub_idx = selected[:min(b + 1, len(selected))]
        # A recoverable FN is recovered by subset S if max_{k in S} score_traj[:, k] >= 0.25
        rec_oed = int((flat_traj[fn_mask][:, sub_idx].max(axis=1) >= 0.25).sum()) if n_fn_oracle > 0 else 0
        oed_rec_pct = 100.0 * rec_oed / max(n_fn_oracle, 1)
        # Subset mean score AUROC on missed candidates
        oed_sc = flat_traj[missed_mask][:, sub_idx].mean(axis=1) if missed_mask.any() else np.zeros((0,))
        oed_auc = _roc_auc_score_np(y_fn, oed_sc) if missed_mask.any() else float("nan")

        # Compare against 50 random K-probe subsets (also including orig=0)
        rand_recs, rand_aucs = [], []
        for _ in range(50):
            r_idx = [0] + rng.choice(np.arange(1, K), size=min(b, K - 1), replace=False).tolist()
            rr = int((flat_traj[fn_mask][:, r_idx].max(axis=1) >= 0.25).sum()) if n_fn_oracle > 0 else 0
            rand_recs.append(100.0 * rr / max(n_fn_oracle, 1))
            if missed_mask.any():
                ra = _roc_auc_score_np(y_fn, flat_traj[missed_mask][:, r_idx].mean(axis=1))
                if not math.isnan(ra):
                    rand_aucs.append(ra)

        budget_res[f"K={b}"] = {
            "probes": [spec_names[k] for k in sub_idx[1:]],
            "oed_fn_recovery_pct": round(oed_rec_pct, 2),
            "rand_fn_recovery_pct": round(float(np.mean(rand_recs)), 2),
            "oed_minus_rand_rec_pp": round(oed_rec_pct - float(np.mean(rand_recs)), 2),
            "oed_fn_vs_fp_auroc": round(oed_auc, 4) if not math.isnan(oed_auc) else None,
            "rand_fn_vs_fp_auroc": round(float(np.mean(rand_aucs)), 4) if rand_aucs else None,
        }

    return {
        "selected_order": [spec_names[k] for k in selected[1:]],
        "budgets": budget_res,
    }
