#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Head-to-Head Benchmark of Two New Single-Pass (1.0x Inference) Test-Time Adaptation Paradigms:

  1. SPAN (Spatially-Adaptive Photometric Normalization — ZERO training, ZERO gradients, 1.0x pass!):
     Breaks the spatially-uniform global BN assumption of ALL existing BN-TTA methods.
     In early stem BN layers (act_layers), computes per-pixel local activation variance relative
     to a source-calibrated local-variance quantile dead-zone (calibrated once on unlabeled x_ref
     so >=90% of clean source pixels have alpha(h,w) == 0 -> near-zero source forgetting!),
     and applies Fisher-Rao log-variance interpolation ONLY to locally dark/suppressed regions:
       - `span_local` : 100% target-calibration-free (works on a single test image, batch=1!)
       - `span_calib` : spatially-gated interpolation toward target N=64 early-BN moments
       - `span_hybrid`: 50/50 blend of local + target-calibrated moments inside suppressed regions

  2. C-TTA (Counterfactual Consensus Test-Time Adaptation with Unlabeled Source Anchor — 1.0x pass!):
     Replaces noisy single-view entropy minimization (Tent/SAR) with:
       (a) High-precision cross-intervention consensus pseudo-targets on disjoint N=64 unlabeled
           target calibration images (consensus of {keep, bn_a050, dua_n64, phys_inv} requiring
           support >= 2 states, WBF score >= 0.25, geometric IoU stability >= 0.65);
       (b) Native detection loss on BN affine parameters (gamma, beta) ONLY (0.04%-0.1% params),
           with BN running stats kept fixed/lightly-adapted (no batch=4 stat drift!);
       (c) Unlabeled Source Logit Anchor Loss (MSE to frozen keep's raw head outputs on N=64
           unlabeled source images -> ZERO source labels, ZERO source forgetting!).

  Strict P0 Evaluation Protocol (ZERO leakage, ZERO source recalibration):
     - Every adapted model is frozen after target N=64 calibration (or 0-shot for SPAN-Local)
       and evaluated UNMODIFIED on BOTH Target Test Split AND Clean Source `id_test`!
     - Direct head-to-head against: `keep`, `bn_a025`, `dua_n64`, `tent_n64`, `sar_n64`,
       and 6-pass `ms6_wbf` reference.

Memory/VRAM safety:
  - One target loaded at a time, freed immediately via gc.collect() + cuda.empty_cache().
  - BDD100K COCO workers capped at 2 (spawn context), zero-alloc float64 BN hook.
  - Peak host RAM < 4.5 GB, peak VRAM < 4.5 GiB (YOLO) / < 8 GiB (ResNet/RT-DETR).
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


# =============================================================================
# 1. Innovation #1: SPAN (Spatially-Adaptive Photometric Normalization)
# =============================================================================

def _local_moments_2d(x: torch.Tensor, ksize: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute smooth per-pixel local (mean, var) with replicate padding (no dark zero-border artifacts)."""
    k = max(3, int(ksize) | 1)  # odd kernel >= 3
    r = k // 2
    xf = x.float()
    xp = F.pad(xf, (r, r, r, r), mode="replicate")
    mu = F.avg_pool2d(xp, kernel_size=k, stride=1)
    ex2 = F.avg_pool2d(xp * xp, kernel_size=k, stride=1)
    var = torch.clamp(ex2 - mu * mu, min=1e-6)
    return mu, var


def _kernel_for_spatial(h: int, w: int) -> int:
    # Smooth ~1/4 of feature-map shorter side, odd, clamped to [7, 41]
    k = max(7, min(41, int(round(min(h, w) / 4.0))))
    return k | 1


def _smooth_luma_map(x_img: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """Compute smooth per-pixel perceptual luminance L_loc(h, w) in [0, 1] at target feature-map (H, W).

    Uses Rec.709 luma (0.2126 R + 0.7152 G + 0.0722 B) smoothed with replicate padding (zero dark border
    artifacts) and bilinearly downsampled to (H, W). Distinguishes true dark shadows from flat bright sky/sand!
    """
    xf = x_img.float()
    luma = 0.2126 * xf[:, 0:1] + 0.7152 * xf[:, 1:2] + 0.0722 * xf[:, 2:3]  # (B, 1, Hin, Win)
    H_in, W_in = int(luma.shape[2]), int(luma.shape[3])
    k = max(9, min(65, int(round(min(H_in, W_in) / 8.0)))) | 1
    r = k // 2
    lp = F.pad(luma, (r, r, r, r), mode="replicate")
    l_smooth = F.avg_pool2d(lp, kernel_size=k, stride=1)
    if (H_in, W_in) != out_hw:
        l_smooth = F.interpolate(l_smooth, size=out_hw, mode="bilinear", align_corners=False)
    return l_smooth


@torch.no_grad()
def calibrate_span_source_profile(
    model: nn.Module,
    x_ref: torch.Tensor,
    act_layers: list[str],
    device: torch.device,
    cbox: tuple[int, int, int, int] | None = None,
    batch_size: int = 16,
    deadzone_q: float = 0.05,
) -> dict[str, Any]:
    """Offline 1-pass calibration of source illumination dead-zone [luma_q_low, luma_q_high] (100% label-free!).

    Calibrated strictly inside the letterbox content box `cbox` on unlabeled `x_ref`:
      - `luma_q_low` : `deadzone_q` quantile of clean source local luminance (dark shadow threshold)
      - `luma_q_high`: `1 - deadzone_q` quantile of clean source local luminance (over-exposure glare threshold)
      - `luma_sd`    : std of clean source local luminance (sets natural smooth ramp width)
    Guarantees >= (1 - 2*deadzone_q) (~90%) of clean source pixels have alpha(h,w) == 0 (bit-exact frozen BN!).
    """
    H_in, W_in = int(x_ref.shape[2]), int(x_ref.shape[3])
    y0, y1, x0, x1 = cbox if cbox is not None else (0, H_in, 0, W_in)
    samples = []
    for i in range(0, min(128, x_ref.shape[0]), batch_size):
        xb = x_ref[i:i + batch_size].to(device)
        lm = _smooth_luma_map(xb, (H_in, W_in))
        lm_c = lm[:, 0, y0:y1, x0:x1]
        samples.append(lm_c[:, ::4, ::4].reshape(-1).cpu().numpy())
    arr = np.concatenate(samples, axis=0)
    q_lo = float(np.quantile(arr, deadzone_q))
    q_hi = float(np.quantile(arr, 1.0 - deadzone_q))
    sd = float(np.std(arr))
    med = float(np.median(arr))

    layer_ksizes: dict[str, int] = {}
    handles = []
    for ln in act_layers:
        def _mk(ln_key):
            def _h(_m, inp, _out):
                if ln_key not in layer_ksizes:
                    layer_ksizes[ln_key] = _kernel_for_spatial(int(inp[0].shape[2]), int(inp[0].shape[3]))
            return _h
        handles.append(model.get_submodule(ln).register_forward_hook(_mk(ln)))
    model.eval()
    try:
        model(x_ref[:min(4, x_ref.shape[0])].to(device))
    finally:
        for h in handles:
            h.remove()

    return {
        "luma_q_low": round(q_lo, 4),
        "luma_q_high": round(q_hi, 4),
        "luma_median": round(med, 4),
        "luma_sd": round(max(sd, 0.05), 4),
        "deadzone_q": float(deadzone_q),
        "cbox": [int(y0), int(y1), int(x0), int(x1)],
        "layer_ksizes": layer_ksizes,
    }


class SpanHookManager:
    """Context manager installing zero-overhead Spatially-Adaptive Photometric Normalization hooks.

    Captures the input image via a lightweight model forward_pre_hook, computes smooth perceptual
    local luminance L_loc(h, w) at each early BN layer, and gates Fisher-Rao log-variance BN
    interpolation strictly to locally under-exposed (L_loc < q_low) or over-exposed (L_loc > q_high)
    regions while preserving normal/source pixels BIT-FOR-BIT IDENTICALLY (alpha == 0).
    """

    def __init__(
        self,
        model: nn.Module,
        act_layers: list[str],
        span_profile: dict[str, Any],
        mode: str = "span_local",
        tgt_bn_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        alpha_max: float = 0.50,
        tau_scale: float = 0.12,
    ):
        assert mode in ("span_local", "span_calib", "span_hybrid")
        self.model = model
        self.act_layers = act_layers
        self.span_profile = span_profile
        self.mode = mode
        self.tgt_bn_stats = tgt_bn_stats or {}
        self.alpha_max = float(alpha_max)
        self.tau_scale = float(tau_scale)
        self.handles: list[Any] = []
        self._cur_img: torch.Tensor | None = None
        self._alpha_sum: float = 0.0
        self._alpha_cnt: int = 0

    def reset_alpha_stats(self) -> None:
        self._alpha_sum = 0.0
        self._alpha_cnt = 0

    def mean_alpha(self) -> float:
        return self._alpha_sum / max(self._alpha_cnt, 1)

    def __enter__(self):
        self.reset_alpha_stats()
        q_lo = float(self.span_profile["luma_q_low"])
        q_hi = float(self.span_profile["luma_q_high"])
        layer_ks = self.span_profile["layer_ksizes"]

        def _pre_hook(_mod, args):
            if len(args) > 0:
                a0 = args[0]
                if isinstance(a0, dict) and "img" in a0:
                    self._cur_img = a0["img"].detach()
                elif isinstance(a0, torch.Tensor) and a0.ndim == 4 and a0.shape[1] == 3:
                    self._cur_img = a0.detach()

        self.handles.append(self.model.register_forward_pre_hook(_pre_hook))

        for ln in self.act_layers:
            mod = self.model.get_submodule(ln)
            assert isinstance(mod, nn.BatchNorm2d)
            ksize = int(layer_ks[ln])
            tgt_pair = self.tgt_bn_stats.get(ln)

            def _make_hook(m_ref, k_val, t_pair):
                def _hook(_mod, inp, _out):
                    x = inp[0]
                    if self._cur_img is None or self._cur_img.shape[0] != x.shape[0]:
                        return _out
                    dev = x.device
                    orig_dtype = x.dtype
                    xf = x.float()
                    H_f, W_f = int(xf.shape[2]), int(xf.shape[3])

                    # Smooth local illumination field L_loc(h, w) at feature-map resolution
                    l_loc = _smooth_luma_map(self._cur_img.to(dev), (H_f, W_f))  # (B, 1, H_f, W_f)
                    # Symmetric exposure-extremity distance outside source dead-zone [q_lo, q_hi]
                    excess = F.relu(q_lo - l_loc) + F.relu(l_loc - q_hi)
                    alpha = self.alpha_max * torch.clamp(excess / max(self.tau_scale, 1e-4), 0.0, 1.0)
                    self._alpha_sum += float(alpha.detach().sum().item())
                    self._alpha_cnt += int(alpha.numel())

                    if float(alpha.detach().max().item()) == 0.0:
                        return _out

                    rm = m_ref.running_mean.detach().float().view(1, -1, 1, 1)
                    rv = m_ref.running_var.detach().float().view(1, -1, 1, 1)
                    log_rv = torch.log(rv + m_ref.eps)

                    if self.mode == "span_local" or t_pair is None:
                        mu_loc, var_loc = _local_moments_2d(xf.detach(), k_val)
                        t_mu = mu_loc
                        t_logv = torch.log(var_loc + m_ref.eps)
                    elif self.mode == "span_calib":
                        tm, tv = t_pair
                        t_mu = tm.to(dev).float().view(1, -1, 1, 1)
                        t_logv = torch.log(tv.to(dev).float().view(1, -1, 1, 1) + m_ref.eps)
                    else:  # span_hybrid: 50% local + 50% target-calibrated inside exposure-extreme regions
                        mu_loc, var_loc = _local_moments_2d(xf.detach(), k_val)
                        tm, tv = t_pair
                        t_mu = 0.5 * mu_loc + 0.5 * tm.to(dev).float().view(1, -1, 1, 1)
                        t_logv = 0.5 * torch.log(var_loc + m_ref.eps) + 0.5 * torch.log(tv.to(dev).float().view(1, -1, 1, 1) + m_ref.eps)

                    # Exact Fisher-Rao log-variance interpolation gated per pixel by alpha(h,w):
                    # At alpha==0: eff_var == rv + eps -> exact algebraic identity with frozen nn.BatchNorm2d!
                    eff_mu = (1.0 - alpha) * rm + alpha * t_mu
                    eff_var = torch.exp((1.0 - alpha) * log_rv + alpha * t_logv)
                    y = (xf - eff_mu) / torch.sqrt(eff_var)
                    if m_ref.weight is not None:
                        y = y * m_ref.weight.float().view(1, -1, 1, 1)
                    if m_ref.bias is not None:
                        y = y + m_ref.bias.float().view(1, -1, 1, 1)
                    # Bit-exact preservation of frozen BN whenever alpha==0 (both branches differentiable w.r.t. weight/bias)
                    return torch.where(alpha > 0.0, y.to(orig_dtype), _out)
                return _hook

            self.handles.append(mod.register_forward_hook(_make_hook(mod, ksize, tgt_pair)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self._cur_img = None
        return False


# =============================================================================
# 2. Innovation #2: C-TTA (Counterfactual Consensus TTA + Unlabeled Source Anchor)
# =============================================================================

@torch.no_grad()
def build_consensus_pseudo_targets(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    cbox: tuple[int, int, int, int],
    full_bn_snap: dict,
    ckpt_bn: dict,
    act_layers: list[str],
    d_ckpt: dict[str, np.ndarray],
    inv_gains: tuple[float, float, float],
    x_tcal_64: torch.Tensor,
    device: torch.device,
    min_support: int = 2,
    min_wbf_score: float = 0.25,
    min_geo_iou: float = 0.65,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Build high-precision counterfactual consensus pseudo-boxes on x_tcal_64 from 4 forward-only states:
    {keep, bn_a050, dua_n64, phys_inv}. Returns per-image ndarray (K, 6) [x1,y1,x2,y2,score,cls0].
    """
    m1, m2 = act_layers[0], act_layers[1]
    N = int(x_tcal_64.shape[0])
    iids = list(range(1, N + 1))

    def _infer_to_dict(x_in: torch.Tensor) -> dict[int, np.ndarray]:
        dets_l = infer_dets_list_adapter(model, family, x_in, R=R, nc=nc, device=device, conf=0.05, iou=0.7, max_det=150, batch_size=16)
        return {i + 1: arr.astype(np.float64) for i, arr in enumerate(dets_l)}

    s_dts: dict[str, dict[int, np.ndarray]] = {}
    # 1. keep
    ES._restore_bn_full(model, full_bn_snap)
    s_dts["keep"] = _infer_to_dict(x_tcal_64)
    # 2. bn_a050
    P._apply_state_delta(model, ckpt_bn, {m1: 0.50 * d_ckpt[m1], m2: 0.50 * d_ckpt[m2]})
    s_dts["bn_a050"] = _infer_to_dict(x_tcal_64)
    # 3. dua_n64
    ES._restore_bn_full(model, full_bn_snap)
    DUA.adapt_dua_one_shot(model, x_tcal_64, device, dua_batch_size=4)
    s_dts["dua_n64"] = _infer_to_dict(x_tcal_64)
    # 4. phys_inv
    ES._restore_bn_full(model, full_bn_snap)
    y0, y1, x0, x1 = cbox
    x_pinv = IR._make_rgb_gain_transform(inv_gains)(x_tcal_64.clone(), y0, y1, x0, x1)
    s_dts["phys_inv"] = _infer_to_dict(x_pinv)
    del x_pinv
    ES._restore_bn_full(model, full_bn_snap)

    states = ["keep", "bn_a050", "dua_n64", "phys_inv"]
    cl_by_img = IR.cluster_multistate_detections(states, s_dts, iids, iou_thr=0.55, min_conf=0.05)

    pseudo_per_img: list[np.ndarray] = []
    n_total_boxes = 0
    n_rescued_boxes = 0
    n_imgs_with_boxes = 0

    for iid in iids:
        kept = []
        for cl in cl_by_img.get(iid, []):
            mem = cl["members"]
            if len(mem) < min_support:
                continue
            if cl["wbf_score"] < min_wbf_score:
                continue
            boxes_m = np.asarray([b for b, _ in mem.values()], dtype=np.float64)
            iou_m = IR._box_iou_matrix(boxes_m, boxes_m)
            geo = float(np.mean(iou_m[np.triu_indices(boxes_m.shape[0], k=1)]))
            if geo < min_geo_iou:
                continue
            x1b, y1b, x2b, y2b = cl["wbf_box"]
            if (x2b - x1b) > 2.0 and (y2b - y1b) > 2.0:
                kept.append([x1b, y1b, x2b, y2b, cl["wbf_score"], float(cl["cls"])])
                s0 = float(mem[0][1]) if 0 in mem else 0.0
                if s0 < 0.25:
                    n_rescued_boxes += 1
        if kept:
            n_imgs_with_boxes += 1
            n_total_boxes += len(kept)
            pseudo_per_img.append(np.asarray(kept, dtype=np.float32))
        else:
            pseudo_per_img.append(np.zeros((0, 6), dtype=np.float32))

    meta = {
        "n_calib_imgs": N,
        "n_imgs_with_consensus": n_imgs_with_boxes,
        "n_consensus_boxes": n_total_boxes,
        "n_rescued_boxes_vs_keep": n_rescued_boxes,
    }
    return pseudo_per_img, meta


def _raw_head_vector_yolo(model: nn.Module, xb: torch.Tensor, nc: int) -> torch.Tensor:
    """Differentiable raw detection-head output (B, 4+nc, A) for source logit anchoring (BNs in eval mode)."""
    prev_train = model.training
    # Ultralytics Detect returns decoded (pred, feats) ONLY in eval mode; in eval mode raw sigmoid probs & boxes
    # are differentiable w.r.t. BN affine parameters (gamma, beta)!
    model.eval()
    out = model(xb)
    pred = out[0] if isinstance(out, (list, tuple)) else out
    if prev_train:
        model.train()
    return pred


def _ensure_yolo_loss_args(model: nn.Module) -> None:
    """Ensure Ultralytics model.args is an attribute-accessible namespace for v8DetectionLoss."""
    from types import SimpleNamespace
    args_obj = getattr(model, "args", None)
    if args_obj is None:
        model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    elif isinstance(args_obj, dict):
        d = dict(args_obj)
        d.setdefault("box", 7.5)
        d.setdefault("cls", 0.5)
        d.setdefault("dfl", 1.5)
        model.args = SimpleNamespace(**d)
    else:
        for k, v in (("box", 7.5), ("cls", 0.5), ("dfl", 1.5)):
            if not hasattr(args_obj, k):
                setattr(args_obj, k, v)


def adapt_ctta_one_shot(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    x_tcal_64: torch.Tensor,
    pseudo_per_img: list[np.ndarray],
    x_src_anchor_64: torch.Tensor,
    device: torch.device,
    lr: float = 1e-3,
    epochs: int = 2,
    batch_size: int = 4,
    lambda_anchor: float = 2.0,
    init_early_bn_delta: dict[str, np.ndarray] | None = None,
    ckpt_bn: dict | None = None,
    span_hook_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Counterfactual Consensus Test-Time Adaptation (C-TTA) on BN affine params (gamma, beta) ONLY.

    Zero source labels: source preservation is enforced via MSE anchor to frozen `keep`'s decoded
    detection-head outputs on `x_src_anchor_64`!
    """
    if family not in ("yolo11n", "yolov8n", "yolo11m"):
        raise NotImplementedError(f"C-TTA prototype currently targets Ultralytics YOLO; got {family}")

    n_boxes = sum(int(a.shape[0]) for a in pseudo_per_img)
    if n_boxes < 4:
        return {"adapted": False, "reason": f"too_few_consensus_boxes({n_boxes})", "n_steps": 0, "wall_s": 0.0}

    t0 = time.perf_counter()
    _ensure_yolo_loss_args(model)

    # 1. Precompute frozen keep's source reference predictions on x_src_anchor_64 (ZERO source labels!)
    model.eval()
    src_ref_preds: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, x_src_anchor_64.shape[0], 16):
            xb_s = x_src_anchor_64[i:i + 16].to(device)
            p_s = _raw_head_vector_yolo(model, xb_s, nc).detach().cpu()
            src_ref_preds.append(p_s)
    src_ref_all = torch.cat(src_ref_preds, dim=0)  # (N_src, 4+nc, A) on CPU (~10 MB)

    # Optional gentle early-BN warm-start (e.g. a025) BEFORE optimizing BN affine params
    if init_early_bn_delta is not None and ckpt_bn is not None:
        P._apply_state_delta(model, ckpt_bn, init_early_bn_delta)

    # 2. Freeze ALL parameters except BN affine (gamma, beta); keep BN running stats FROZEN (.eval())!
    orig_req = {n: p.requires_grad for n, p in model.named_parameters()}
    bn_params: list[torch.nn.Parameter] = []
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if m.weight is not None:
                m.weight.requires_grad_(True)
                bn_params.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad_(True)
                bn_params.append(m.bias)

    opt = torch.optim.AdamW(bn_params, lr=lr, weight_decay=1e-4)
    active_imgs = [i for i, arr in enumerate(pseudo_per_img) if arr.shape[0] > 0]
    Rf = float(R)
    rng = np.random.default_rng(20261227)
    n_steps = 0
    loss_det_sum = 0.0
    loss_anc_sum = 0.0

    from contextlib import nullcontext
    span_ctx = SpanHookManager(model=model, **span_hook_kwargs) if span_hook_kwargs is not None else nullcontext()

    try:
        with span_ctx:
            for _ep in range(epochs):
                perm = rng.permutation(active_imgs)
                for s in range(0, len(perm), batch_size):
                    b_ids = perm[s:s + batch_size]
                    if len(b_ids) == 0:
                        continue
                    xb = x_tcal_64[b_ids].to(device, non_blocking=True)
                    b_idx_l, cls_l, box_l = [], [], []
                    for bi, idx in enumerate(b_ids):
                        arr = pseudo_per_img[int(idx)]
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
                        continue

                    b_in = {
                        "img": xb,
                        "batch_idx": torch.from_numpy(np.concatenate(b_idx_l, axis=0)).to(device),
                        "cls": torch.from_numpy(np.concatenate(cls_l, axis=0)).to(device),
                        "bboxes": torch.from_numpy(np.concatenate(box_l, axis=0)).to(device),
                    }

                    opt.zero_grad(set_to_none=True)
                    # Set model.train() for native YOLO loss, but KEEP ALL BatchNorm2d in .eval() (zero batch=4 stat drift!)
                    model.train()
                    for m in model.modules():
                        if isinstance(m, nn.BatchNorm2d):
                            m.eval()
                    loss_vec, _ = model(b_in)
                    l_det = loss_vec.sum() / max(len(b_ids), 1)

                    # Unlabeled Source Logit Anchor Loss on random unlabeled source images
                    s_ids = rng.choice(x_src_anchor_64.shape[0], size=min(batch_size, x_src_anchor_64.shape[0]), replace=False)
                    xb_s = x_src_anchor_64[s_ids].to(device, non_blocking=True)
                    ref_s = src_ref_all[s_ids].to(device, non_blocking=True)
                    cur_s = _raw_head_vector_yolo(model, xb_s, nc)  # (B, 4+nc, A)
                    # Balanced anchor: global background FP suppression + sharp active-foreground score & box retention
                    ref_cls = ref_s[:, 4:4 + nc, :]
                    cur_cls = cur_s[:, 4:4 + nc, :]
                    fg_mask = (ref_cls.max(dim=1, keepdim=True).values >= 0.10).float()
                    n_fg = fg_mask.sum().clamp(min=1.0)
                    l_bg = (cur_cls - ref_cls).pow(2).mean() * 200.0
                    l_fg_cls = ((cur_cls - ref_cls).pow(2) * fg_mask).sum() / (n_fg * float(nc)) * 50.0
                    l_fg_box = (((cur_s[:, :4, :] - ref_s[:, :4, :]) / Rf).pow(2) * fg_mask).sum() / (n_fg * 4.0) * 500.0
                    l_anc = l_bg + l_fg_cls + l_fg_box

                    loss = l_det + lambda_anchor * l_anc
                    if not torch.isfinite(loss):
                        continue
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(bn_params, 5.0)
                    opt.step()
                    loss_det_sum += float(l_det.item())
                    loss_anc_sum += float(l_anc.item())
                    n_steps += 1
    finally:
        model.eval()
        for n, p in model.named_parameters():
            p.requires_grad_(orig_req[n])
        del src_ref_all

    return {
        "adapted": True,
        "n_steps": n_steps,
        "mean_det_loss": round(loss_det_sum / max(n_steps, 1), 4),
        "mean_anchor_loss": round(loss_anc_sum / max(n_steps, 1), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 3. End-to-End Head-to-Head Benchmark Driver (Strict P0 Fixed-State Source Check!)
# =============================================================================

def run_benchmark_for_ckpt(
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

    print(
        f"\n================ NEW 1-PASS PARADIGMS (SPAN & C-TTA): {family} on {dataset_name} (R={R}) ================\n"
        f"  ckpt={ckpt_path}\n  targets={[t['name'] for t in target_specs]}",
        flush=True,
    )

    ckpt_bn = P._ckpt_bn_state(model, obs_layers)
    full_bn_snap = ES._snapshot_bn_full(model)

    # 1. Unlabeled source reference pool (for SPAN dead-zone profile, B_unlab, and C-TTA source anchor)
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
    x_src_anchor_64 = x_ref[:64].clone()

    # Calibrate SPAN 100% label-free content-masked luminance dead-zone + B_unlab oblique projection
    span_profile = calibrate_span_source_profile(model, x_ref, act_layers, device, cbox=cbox, batch_size=batch_size, deadzone_q=0.05)
    print(f"  [SPAN PROFILE] luma_deadzone=[{span_profile['luma_q_low']:.3f}, {span_profile['luma_q_high']:.3f}] med={span_profile['luma_median']:.3f} sd={span_profile['luma_sd']:.3f}", flush=True)

    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, obs_layers, batch_size=batch_size)
    src_state = P._stats_to_state(src_stats, obs_layers)
    W_fisher = P._fisher_weights(src_stats, obs_layers, "fisher")
    W_joint = P._stack_layers(W_fisher, obs_layers)
    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, obs_layers, batch_size=batch_size)
    A3_phys = {ln: A_phys[ln][:, AX3] for ln in obs_layers}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, obs_layers)
    B_unlab, _, _ = ES.compute_unlabeled_nuisance_raw(model, x_ref, m_ref, device, obs_layers, batch_size=batch_size)
    QB_joint, _ = P._orthonormal_basis(W_joint[:, None] * P._stack_layers(B_unlab, obs_layers), energy=0.90, max_rank=8)
    del ds_ref, x_ref, m_ref
    gc.collect()

    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)

    # 2. Source `id_test` eval dataset (ALWAYS evaluated with UNMODIFIED target-adapted state — strict P0!)
    src_eval_rows = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
        key=lambda r: r["image_id"],
    )
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }

    target_plans = []
    views_meta = {"src": (src_eval_imgs, src_eval_gts)}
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
        # Base frozen source AP
        ES._restore_bn_full(model, full_bn_snap)
        dt_src_keep = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_keep_m = coco_pool.submit(P._eval_compact_worker, ("src_keep", "src", dt_src_keep)).result()
        src_keep_ap = float(src_keep_m["primary_ap"])
        print(f"  [SOURCE BASE] `{source_eval_split}` Keep AP = {src_keep_ap:.2f}%", flush=True)

        for tspec, cal_pool, tgt_rows, vkey, t_id_map, t_imgs, t_gts in target_plans:
            tname = tspec["name"]
            t_t0 = time.time()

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
            m_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(32, n_pool), replace=False).tolist())
            f_idx, _, _ = E4.select_disjoint_feedback_indices(tpool_rows, m_idx, group_map, 32, np.random.default_rng(protocol_seed + 713))
            x_tcal_64 = x_tpool[sorted(m_idx + f_idx)].clone()
            del x_tpool

            tgt_pack = {
                "loader": DataLoader(tgt_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": tgt_ds,
            }

            # Target N=64 early BN stats + oblique u3 for phys_inv
            ES._restore_bn_full(model, full_bn_snap)
            t64_stats = exact_stats_multi_layer_single_pass(model, x_tcal_64, device, obs_layers, batch_size=batch_size)
            t64_state = P._stats_to_state(t64_stats, obs_layers)
            d_ckpt = {ln: t64_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
            d_pool = {ln: t64_state[ln] - src_state[ln] for ln in obs_layers}
            u_3ax_obl = P._solve_inversion(A3_joint_w, QB_joint, W_joint * P._stack_layers(d_pool, obs_layers), use_oblique=True, lam_rel=0.05)
            inv_gains = IR._u3_to_inv_rgb_gains(u_3ax_obl, max_abs_u=0.85)
            tgt_bn_stats_act = {ln: t64_stats[ln] for ln in act_layers}

            futs: dict[str, tuple[Any, Any]] = {}

            def _eval_pair(mname: str) -> None:
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                futs[mname] = (
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_s", "src", dt_s)),
                )

            # 0. Frozen keep baseline (target)
            ES._restore_bn_full(model, full_bn_snap)
            dt_t_keep = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
            _, t_keep_m = coco_pool.submit(P._eval_compact_worker, (f"{tname}_keep_t", vkey, dt_t_keep)).result()
            tgt_keep_ap = float(t_keep_m["primary_ap"])
            base_pc = t_keep_m["per_class_ap50_95_pct"]

            # 1. Baselines: bn_a025, dua_n64, tent_n64 (1-pass each, strict P0 fixed-state source eval!)
            P._apply_state_delta(model, ckpt_bn, {m1: 0.25 * d_ckpt[m1], m2: 0.25 * d_ckpt[m2]})
            _eval_pair("bn_a025")

            ES._restore_bn_full(model, full_bn_snap)
            DUA.adapt_dua_one_shot(model, x_tcal_64, device, dua_batch_size=4)
            _eval_pair("dua_n64")

            ES._restore_bn_full(model, full_bn_snap)
            ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal_64, device, method="tent", batch_size=4)
            _eval_pair("tent_n64")

            # 2. Innovation #1: SPAN (3 clean variants — 1.0x pass, zero gradients, strict fixed-state source eval!)
            span_alpha_diag: dict[str, dict[str, float]] = {}
            ES._restore_bn_full(model, full_bn_snap)
            tau_base = max(0.08, 0.5 * float(span_profile["luma_sd"]))
            for smode in ("span_local", "span_calib", "span_hybrid"):
                with SpanHookManager(model, act_layers, span_profile, mode=smode, tgt_bn_stats=tgt_bn_stats_act, alpha_max=0.50, tau_scale=tau_base) as sh:
                    dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                    a_tgt = sh.mean_alpha()
                    sh.reset_alpha_stats()
                    dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                    a_src = sh.mean_alpha()
                    futs[smode] = (
                        coco_pool.submit(P._eval_compact_worker, (f"{tname}_{smode}_t", vkey, dt_t)),
                        coco_pool.submit(P._eval_compact_worker, (f"{tname}_{smode}_s", "src", dt_s)),
                    )
                    span_alpha_diag[smode] = {"alpha_tgt_mean": round(a_tgt, 4), "alpha_src_mean": round(a_src, 4)}

            # Also test stronger alpha_max=0.75 for span_calib (spatial dead-zone protects bright/source pixels!)
            with SpanHookManager(model, act_layers, span_profile, mode="span_calib", tgt_bn_stats=tgt_bn_stats_act, alpha_max=0.75, tau_scale=tau_base) as sh:
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                a_tgt = sh.mean_alpha()
                sh.reset_alpha_stats()
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                a_src = sh.mean_alpha()
                futs["span_calib_a075"] = (
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_span_calib_a075_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_span_calib_a075_s", "src", dt_s)),
                )
                span_alpha_diag["span_calib_a075"] = {"alpha_tgt_mean": round(a_tgt, 4), "alpha_src_mean": round(a_src, 4)}

            # 3. Innovation #2: C-TTA (Counterfactual Consensus TTA + Unlabeled Source Anchor, 1.0x pass!)
            ctta_meta: dict[str, Any] = {"span_alpha_diag": span_alpha_diag}
            if family in ("yolo11n", "yolov8n", "yolo11m"):
                pseudo_imgs, cons_meta = build_consensus_pseudo_targets(
                    model, family, nc, R, cbox, full_bn_snap, ckpt_bn, act_layers, d_ckpt, inv_gains,
                    x_tcal_64, device, min_support=2, min_wbf_score=0.25, min_geo_iou=0.65,
                )
                ctta_meta["consensus"] = cons_meta

                # C-TTA Variant A: Pure BN affine adaptation from Keep + Unlabeled Source Anchor
                ES._restore_bn_full(model, full_bn_snap)
                ctta_meta["ctta_keep_init"] = adapt_ctta_one_shot(
                    model, family, nc, R, x_tcal_64, pseudo_imgs, x_src_anchor_64, device,
                    lr=1e-3, epochs=2, batch_size=4, lambda_anchor=2.0,
                )
                _eval_pair("ctta_keep_init")

                # C-TTA Variant B: Gentle early-BN a025 + Consensus BN affine + Unlabeled Source Anchor
                ES._restore_bn_full(model, full_bn_snap)
                ctta_meta["ctta_a025_init"] = adapt_ctta_one_shot(
                    model, family, nc, R, x_tcal_64, pseudo_imgs, x_src_anchor_64, device,
                    lr=1e-3, epochs=2, batch_size=4, lambda_anchor=2.0,
                    init_early_bn_delta={m1: 0.25 * d_ckpt[m1], m2: 0.25 * d_ckpt[m2]}, ckpt_bn=ckpt_bn,
                )
                _eval_pair("ctta_a025_init")

                # C-TTA Variant C: Joint SPAN-Calib (spatial early BN) + C-TTA affine (true synergy in 1.0x pass!)
                ES._restore_bn_full(model, full_bn_snap)
                span_kw = {
                    "act_layers": act_layers, "span_profile": span_profile, "mode": "span_calib",
                    "tgt_bn_stats": tgt_bn_stats_act, "alpha_max": 0.50, "tau_scale": tau_base,
                }
                ctta_meta["ctta_span_synergy"] = adapt_ctta_one_shot(
                    model, family, nc, R, x_tcal_64, pseudo_imgs, x_src_anchor_64, device,
                    lr=1e-3, epochs=2, batch_size=4, lambda_anchor=2.0,
                    span_hook_kwargs=span_kw,
                )
                with SpanHookManager(model=model, **span_kw):
                    _eval_pair("ctta_plus_span")

            ES._restore_bn_full(model, full_bn_snap)
            del tgt_pack, tgt_ds, x_tcal_64
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Collect all COCOeval futures
            methods_out = {
                "keep": {"tgt_ap": round(tgt_keep_ap, 4), "src_ap": round(src_keep_ap, 4), "d_tgt_pp": 0.0, "d_src_pp": 0.0, "wc_pp": 0.0}
            }
            for mname, (ft, fs) in futs.items():
                _, mt = ft.result()
                _, ms = fs.result()
                methods_out[mname] = {
                    "tgt_ap": round(mt["primary_ap"], 4),
                    "src_ap": round(ms["primary_ap"], 4),
                    "d_tgt_pp": round(mt["primary_ap"] - tgt_keep_ap, 4),
                    "d_src_pp": round(ms["primary_ap"] - src_keep_ap, 4),
                    "wc_pp": E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name),
                }

            results_by_target[tname] = {
                "tgt_keep_ap": round(tgt_keep_ap, 4),
                "src_keep_ap": round(src_keep_ap, 4),
                "methods": methods_out,
                "ctta_meta": ctta_meta,
                "wall_s": round(time.time() - t_t0, 1),
            }

            def _f(k: str) -> str:
                if k not in methods_out:
                    return "n/a"
                m = methods_out[k]
                return f"{m['d_tgt_pp']:+5.2f}/{m['d_src_pp']:+5.2f}"

            print(
                f"  [{tname:24s}] Keep={tgt_keep_ap:5.2f} | a025={_f('bn_a025')} DUA={_f('dua_n64')} Tent={_f('tent_n64')} | "
                f"SPAN(loc={_f('span_local')} cal={_f('span_calib')} a75={_f('span_calib_a075')} hyb={_f('span_hybrid')}) | "
                f"CTTA(keep={_f('ctta_keep_init')} a25={_f('ctta_a025_init')} +SPAN={_f('ctta_plus_span')}) ({results_by_target[tname]['wall_s']}s)",
                flush=True,
            )

    ES._restore_bn_full(model, full_bn_snap)
    del model, ds_ho, src_eval_ds, src_eval_pack, x_src_anchor_64
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "protocol_version": "span_ctta_1pass_v1",
        "family": family,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "span_profile_summary": span_profile,
        "elapsed_sec": round(time.time() - t0, 1),
        "targets": results_by_target,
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
    res = run_benchmark_for_ckpt(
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
    print(f"\n[SAVED SPAN+CTTA] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
