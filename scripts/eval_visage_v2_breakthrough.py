#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""VISAGE v2 Phase 2 Breakthrough Evaluator: Multi-Modal IROR + Parameter-Freedom C-TTA.

Systematically evaluates the four VISAGE v2 breakthroughs (all strictly unlabeled on target,
anchored on unlabeled source images to keep source loss <= 1 pp, and 1.0x single-pass deployable):
  1. 8-State Multi-Modal IROR Counterfactual Bank:
       - Original   : keep
       - Statistical: bn_a050, seq_adabn_a050, dua_n64
       - Physical   : phys_inv (inverse RGB gain), phys_sharp (local contrast / unsharp mask)
       - Geometric  : hflip_bn050 (horizontal flip under bn_a050, boxes unflipped)
       - Gradient   : grad_tent (1-epoch Tent entropy-minimized state)
     Computes 8D trajectory vectors r_i, cross-modal support (up to 5 modalities), geometric IoU
     stability, modal-diversity trajectory weights, and uncertain-region background masking.
  2. Relaxed Parameter Spaces (all 1.0x single-forward-pass at deployment):
       - `v1_bn_only_4s`        : 4-state baseline + BN affine only
       - `v2_bn_only_8s`        : 8-state IROR + BN affine only
       - `v2_bn_head_8s`        : 8-state IROR + BN affine + Detection Head
       - `v2_bn_neck_head_8s`   : 8-state IROR + BN affine + Neck & Detection Head
       - `v2_lora_merged_8s`    : 8-state IROR + BN affine + Mergeable Conv2d-LoRA (r=4, merged!)
  3. 2-Round Progressive IROR Consensus Distillation:
       - `v2_prog2r_lora_8s`    : Round-1 student (+ hflip) joins Round-2 consensus bank (LoRA merged)
       - `v2_prog2r_neckhead_8s`: Round-1 student (+ hflip) joins Round-2 consensus bank (BN+Neck+Head)
"""
from __future__ import annotations

import argparse
import copy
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
import torch.nn.utils.parametrize as P_PARAM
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
    batch_to_frcnn_inputs,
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
import eval_span_ctta as SC
import eval_ctta_v2_ablation as C2


# =============================================================================
# 1. Algebraically Mergeable Conv2d-LoRA Parametrization (0 extra deploy FLOPs)
# =============================================================================

class ConvLoRAParam(nn.Module):
    """Low-rank delta W' = W + (alpha/r) * (B @ A).view_as(W) via PyTorch parametrization."""

    def __init__(self, weight: torch.Tensor, rank: int = 4, alpha: float = 4.0):
        super().__init__()
        out_c = weight.shape[0]
        in_flat = int(weight.numel() // out_c)
        r = min(rank, out_c, in_flat)
        self.scale = float(alpha) / float(max(r, 1))
        self.shape = tuple(weight.shape)
        self.lora_A = nn.Parameter(torch.empty((r, in_flat), device=weight.device, dtype=weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_c, r), device=weight.device, dtype=weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, base_w: torch.Tensor) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A).view(self.shape)
        return base_w + self.scale * delta


def attach_conv_lora(model: nn.Module, rank: int = 4, alpha: float = 4.0, min_channels: int = 16) -> tuple[list[nn.Conv2d], list[nn.Parameter]]:
    """Attach zero-init LoRA to eligible Conv2d layers (groups==1, channels>=min_channels)."""
    patched: list[nn.Conv2d] = []
    lora_params: list[nn.Parameter] = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.groups == 1 and m.in_channels >= min_channels and m.out_channels >= min_channels:
            param = ConvLoRAParam(m.weight, rank=rank, alpha=alpha)
            P_PARAM.register_parametrization(m, "weight", param)
            patched.append(m)
            lora_params.extend([param.lora_A, param.lora_B])
    return patched, lora_params


def merge_and_detach_conv_lora(patched: list[nn.Conv2d]) -> None:
    """Algebraically merge W' = W + scale*(B@A) into m.weight and remove parametrization (1.0x deploy)."""
    for m in patched:
        if P_PARAM.is_parametrized(m, "weight"):
            P_PARAM.remove_parametrizations(m, "weight", leave_parametrized=True)


def _snapshot_full_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _restore_full_weights(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    model.load_state_dict(snap, strict=True)


# =============================================================================
# 2. Physical & Geometric Counterfactual Transforms
# =============================================================================

def _apply_unsharp_contrast(x_tcal: torch.Tensor, cbox: tuple[int, int, int, int], amount: float = 0.65) -> torch.Tensor:
    """Unsharp mask + mild gamma enhancement inside content box (recovers blurry/low-res edges)."""
    y0, y1, x0, x1 = cbox
    out = x_tcal.clone()
    roi = out[:, :, y0:y1, x0:x1]
    blur = F.avg_pool2d(roi, kernel_size=5, stride=1, padding=2)
    sharp = (roi + amount * (roi - blur)).clamp(0.0, 1.0)
    # Mild local contrast stretch per image
    mu = sharp.mean(dim=(2, 3), keepdim=True)
    sharp = (mu + 1.12 * (sharp - mu)).clamp(0.0, 1.0)
    out[:, :, y0:y1, x0:x1] = sharp
    return out


def _hflip_content_tensor(x_tcal: torch.Tensor, cbox: tuple[int, int, int, int]) -> torch.Tensor:
    y0, y1, x0, x1 = cbox
    out = x_tcal.clone()
    out[:, :, y0:y1, x0:x1] = torch.flip(out[:, :, y0:y1, x0:x1], dims=[3])
    return out


def _unflip_dets_dict(dts: dict[int, np.ndarray], cbox: tuple[int, int, int, int]) -> dict[int, np.ndarray]:
    _, _, x0, x1 = cbox
    x_sum = float(x0 + x1)
    out: dict[int, np.ndarray] = {}
    for iid, arr in dts.items():
        if arr.shape[0] == 0:
            out[iid] = arr
            continue
        a = arr.copy()
        nx1 = x_sum - arr[:, 2]
        nx2 = x_sum - arr[:, 0]
        a[:, 0] = np.minimum(nx1, nx2)
        a[:, 2] = np.maximum(nx1, nx2)
        out[iid] = a
    return out


# =============================================================================
# 3. 8-State Multi-Modal IROR Trajectory Consensus Builder
# =============================================================================

STATE_MODALITIES = {
    "keep": "orig",
    "bn_a050": "stat",
    "seq_a050": "stat",
    "dua_n64": "stat",
    "phys_inv": "phys",
    "phys_sharp": "phys",
    "hflip_bn": "geom",
    "grad_tent": "grad",
    "r1_student": "prog",
    "r1_hflip": "prog_geom",
}


@torch.no_grad()
def _infer_all(model: nn.Module, family: str, nc: int, R: int, x_in: torch.Tensor, device: torch.device, eval_bs: int) -> dict[int, np.ndarray]:
    dl = infer_dets_list_adapter(model, family, x_in, R=R, nc=nc, device=device, conf=0.05, iou=0.7, max_det=150, batch_size=eval_bs)
    return {i + 1: arr.astype(np.float64) for i, arr in enumerate(dl)}


def build_multimodal_iror_consensus(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    cbox: tuple[int, int, int, int],
    full_w_snap: dict[str, torch.Tensor],
    ckpt_bn: dict,
    act_layers: list[str],
    d_ckpt: dict[str, np.ndarray],
    inv_gains: tuple[float, float, float],
    x_tcal: torch.Tensor,
    device: torch.device,
    eval_bs: int = 32,
    extra_states: dict[str, dict[int, np.ndarray]] | None = None,
    cached_base_dts: dict[str, dict[int, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Run 8 orthogonal counterfactual interventions and fuse via cross-modal IROR trajectories."""
    t0 = time.perf_counter()
    m1, m2 = act_layers[0], act_layers[1]
    N = int(x_tcal.shape[0])
    iids = list(range(1, N + 1))

    if cached_base_dts is not None:
        s_dts = {k: v for k, v in cached_base_dts.items()}
    else:
        s_dts = {}
        # 1. Original (keep)
        _restore_full_weights(model, full_w_snap)
        s_dts["keep"] = _infer_all(model, family, nc, R, x_tcal, device, eval_bs)

        # 2. Early-BN a050 (statistical) + Geometric hflip under bn_a050
        P._apply_state_delta(model, ckpt_bn, {m1: 0.50 * d_ckpt[m1], m2: 0.50 * d_ckpt[m2]})
        s_dts["bn_a050"] = _infer_all(model, family, nc, R, x_tcal, device, eval_bs)
        x_hf = _hflip_content_tensor(x_tcal, cbox)
        s_dts["hflip_bn"] = _unflip_dets_dict(_infer_all(model, family, nc, R, x_hf, device, eval_bs), cbox)
        del x_hf

        # 3. Sequential/Online All-BN MixNorm a=0.50 (statistical depth-propagated)
        _restore_full_weights(model, full_w_snap)
        full_bn_snap = ES._snapshot_bn_full(model)
        ES.adapt_bn_sequential_online(model, full_bn_snap, x_tcal, alpha=0.50, device=device, batch_size=min(eval_bs, 32))
        s_dts["seq_a050"] = _infer_all(model, family, nc, R, x_tcal, device, eval_bs)

        # 4. Recursive DUA (statistical)
        _restore_full_weights(model, full_w_snap)
        DUA.adapt_dua_one_shot(model, x_tcal, device, dua_batch_size=4)
        s_dts["dua_n64"] = _infer_all(model, family, nc, R, x_tcal, device, eval_bs)

        # 5. Physical inverse RGB gain
        _restore_full_weights(model, full_w_snap)
        y0, y1, x0, x1 = cbox
        x_pinv = IR._make_rgb_gain_transform(inv_gains)(x_tcal.clone(), y0, y1, x0, x1)
        s_dts["phys_inv"] = _infer_all(model, family, nc, R, x_pinv, device, eval_bs)
        del x_pinv

        # 6. Physical unsharp / local contrast restoration
        x_sh = _apply_unsharp_contrast(x_tcal, cbox, amount=0.65)
        s_dts["phys_sharp"] = _infer_all(model, family, nc, R, x_sh, device, eval_bs)
        del x_sh

        # 7. Gradient counterfactual (1-epoch Tent)
        _restore_full_weights(model, full_w_snap)
        ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal, device, method="tent", batch_size=4)
        s_dts["grad_tent"] = _infer_all(model, family, nc, R, x_tcal, device, eval_bs)

        _restore_full_weights(model, full_w_snap)

    if extra_states:
        s_dts.update(extra_states)

    states = list(s_dts.keys())
    n_st = len(states)
    cl_by_img = IR.cluster_multistate_detections(states, s_dts, iids, iou_thr=0.55, min_conf=0.05)

    consensus_per_img: list[np.ndarray] = []
    uncertain_per_img: list[np.ndarray] = []
    n_cons = n_unc = n_rescued = 0

    for iid in iids:
        kept, unc = [], []
        for cl in cl_by_img.get(iid, []):
            mem = cl["members"]
            supp = len(mem)
            wbf_s = float(cl["wbf_score"])
            x1b, y1b, x2b, y2b = cl["wbf_box"]
            if (x2b - x1b) <= 2.0 or (y2b - y1b) <= 2.0:
                continue
            mods = {STATE_MODALITIES.get(states[si], "other") for si in mem.keys()}
            n_mod = len(mods)
            s_keep = float(mem[0][1]) if 0 in mem else 0.0
            if supp >= 2:
                boxes_m = np.asarray([b for b, _ in mem.values()], dtype=np.float64)
                iou_m = IR._box_iou_matrix(boxes_m, boxes_m)
                geo = float(np.mean(iou_m[np.triu_indices(boxes_m.shape[0], k=1)]))
            else:
                geo = 0.0

            # Cross-modal reliability gate: at least 2 distinct modalities & 3 states (or 2 states with high wbf)
            accept = (
                (n_mod >= 2 and supp >= 3 and wbf_s >= 0.20 and geo >= 0.60)
                or (n_mod >= 2 and supp >= 2 and wbf_s >= 0.30 and geo >= 0.68)
            )
            if accept:
                supp_frac = min((supp - 1.0) / max(n_st - 1.0, 1.0), 1.0)
                mod_frac = min((n_mod - 1.0) / 4.0, 1.0)
                w_i = float(np.clip(0.30 + 0.35 * mod_frac + 0.30 * supp_frac + 0.30 * geo + 0.25 * wbf_s, 0.30, 1.50))
                kept.append([x1b, y1b, x2b, y2b, wbf_s, float(cl["cls"]), w_i])
                if s_keep < 0.25:
                    n_rescued += 1
            else:
                max_s = max(float(sc) for _, sc in mem.values())
                if max_s >= 0.10 or (supp >= 2 and wbf_s >= 0.08):
                    unc.append([x1b, y1b, x2b, y2b])

        consensus_per_img.append(np.asarray(kept, dtype=np.float32) if kept else np.zeros((0, 7), dtype=np.float32))
        uncertain_per_img.append(np.asarray(unc, dtype=np.float32) if unc else np.zeros((0, 4), dtype=np.float32))
        n_cons += len(kept)
        n_unc += len(unc)

    return {
        "consensus": consensus_per_img,
        "uncertain": uncertain_per_img,
        "state_dts": s_dts,
        "meta": {
            "n_states": n_st,
            "states": states,
            "n_consensus_boxes": n_cons,
            "n_uncertain_boxes": n_unc,
            "n_rescued_vs_keep": n_rescued,
            "consensus_wall_s": round(time.perf_counter() - t0, 2),
        },
    }


# =============================================================================
# 4. Flexible Parameter-Scope C-TTA Adapter (BN / Head / Neck+Head / Mergeable LoRA)
# =============================================================================

def _select_param_groups(
    model: nn.Module,
    family: str,
    scope: str,
    lr_bn: float,
    lr_body: float,
    lora_rank: int = 4,
) -> tuple[list[dict[str, Any]], list[nn.Conv2d]]:
    """Configure trainable parameters by scope. Returns (optimizer param_groups, patched_lora_convs)."""
    for p in model.parameters():
        p.requires_grad_(False)

    bn_params: list[nn.Parameter] = []
    body_params: list[nn.Parameter] = []
    patched_lora: list[nn.Conv2d] = []

    # Always include BN affine (gamma, beta) with running stats frozen (.eval())
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if m.weight is not None:
                m.weight.requires_grad_(True)
                bn_params.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad_(True)
                bn_params.append(m.bias)
    bn_ids = {id(p) for p in bn_params}

    if scope == "bn_only":
        pass
    elif scope in ("bn_head", "bn_neck_head"):
        is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
        if is_yolo:
            n_layers = len(model.model)
            # YOLO11 / YOLOv8: last layer (index n-1) is Detect head; layers >= 10 are Neck+Head
            start_idx = (n_layers - 1) if scope == "bn_head" else min(10, n_layers - 1)
            for idx in range(start_idx, n_layers):
                for p in model.model[idx].parameters():
                    if id(p) not in bn_ids:
                        p.requires_grad_(True)
                        body_params.append(p)
        elif family == "rtdetr_l":
            # Last decoder/head block in Ultralytics RT-DETR
            n_layers = len(model.model)
            start_idx = (n_layers - 1) if scope == "bn_head" else max(0, n_layers - 6)
            for idx in range(start_idx, n_layers):
                for p in model.model[idx].parameters():
                    if id(p) not in bn_ids:
                        p.requires_grad_(True)
                        body_params.append(p)
        elif family == "fasterrcnn_r50_v2":
            mods = [model.roi_heads.box_predictor] if scope == "bn_head" else [model.backbone.fpn, model.rpn, model.roi_heads]
            for mod in mods:
                for p in mod.parameters():
                    if id(p) not in bn_ids:
                        p.requires_grad_(True)
                        body_params.append(p)
        elif family in ("retinanet_r50_v2", "fcos_r50"):
            mods = [model.head] if scope == "bn_head" else [model.backbone.fpn, model.head]
            for mod in mods:
                for p in mod.parameters():
                    if id(p) not in bn_ids:
                        p.requires_grad_(True)
                        body_params.append(p)
    elif scope == "lora_merged":
        patched_lora, lora_p = attach_conv_lora(model, rank=lora_rank, alpha=float(lora_rank))
        body_params.extend(lora_p)
    else:
        raise ValueError(f"Unknown scope: {scope}")

    groups = [{"params": bn_params, "lr": lr_bn, "weight_decay": 1e-4}]
    if body_params:
        groups.append({"params": body_params, "lr": lr_body, "weight_decay": 1e-4})
    return groups, patched_lora


def adapt_visage_v2(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    x_tcal: torch.Tensor,
    pseudo_per_img: list[np.ndarray],
    uncertain_per_img: list[np.ndarray] | None,
    x_src_anchor: torch.Tensor,
    device: torch.device,
    scope: str = "bn_only",
    lr_bn: float = 1e-3,
    lr_body: float = 2e-4,
    epochs: int = 3,
    batch_size: int = 4,
    lambda_anchor: float = 3.0,
    init_early_bn_delta: dict[str, np.ndarray] | None = None,
    ckpt_bn: dict | None = None,
    lora_rank: int = 4,
    use_traj_weights: bool = True,
    use_uncertain_mask: bool = True,
) -> dict[str, Any]:
    """Adapt detector under chosen parameter scope with IROR trajectory loss + source anchor."""
    n_boxes = sum(int(a.shape[0]) for a in pseudo_per_img)
    if n_boxes < 4:
        return {"adapted": False, "reason": f"too_few_boxes({n_boxes})", "deploy_passes": 1.0}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
    is_tv = family in ("fasterrcnn_r50_v2", "retinanet_r50_v2", "fcos_r50")
    if is_yolo:
        SC._ensure_yolo_loss_args(model)

    eff_lr_bn = lr_bn if is_yolo else min(lr_bn, 5e-4)
    eff_lr_body = lr_body if is_yolo else min(lr_body, 1e-4)
    use_bf16 = (not is_yolo) and (device.type == "cuda")

    # 1. Precompute frozen keep's unlabeled source anchor targets BEFORE modifying any weights
    src_ref_batches: list[list[torch.Tensor]] = []
    if lambda_anchor > 0.0:
        model.eval()
        with torch.no_grad():
            for i in range(0, x_src_anchor.shape[0], batch_size):
                xb_s = x_src_anchor[i:i + batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    refs = C2._extract_source_anchor_tensor(model, family, xb_s, nc)
                src_ref_batches.append([t.detach().float().cpu() for t in refs])

    # Optional early-BN warm start
    if init_early_bn_delta is not None and ckpt_bn is not None:
        P._apply_state_delta(model, ckpt_bn, init_early_bn_delta)

    # 2. Configure parameter scope (with mergeable LoRA if requested)
    param_groups, patched_lora = _select_param_groups(model, family, scope, eff_lr_bn, eff_lr_body, lora_rank=lora_rank)
    n_train_params = sum(p.numel() for g in param_groups for p in g["params"])
    opt = torch.optim.AdamW(param_groups)

    active_imgs = [i for i, arr in enumerate(pseudo_per_img) if arr.shape[0] > 0]
    total_steps = max(1, epochs * math.ceil(len(active_imgs) / max(batch_size, 1)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=eff_lr_body * 0.1)

    Rf = float(R)
    rng = np.random.default_rng(20261228)
    n_steps = 0
    loss_det_sum = loss_anc_sum = 0.0

    try:
        for _ep in range(epochs):
            perm = rng.permutation(active_imgs)
            for s in range(0, len(perm), batch_size):
                b_ids = perm[s:s + batch_size]
                if len(b_ids) == 0:
                    continue
                xb = x_tcal[b_ids].to(device, non_blocking=True)
                b_idx_l, cls_l, box_l, w_list, u_list = [], [], [], [], []
                for bi, idx in enumerate(b_ids):
                    arr = pseudo_per_img[int(idx)]
                    w_list.append(arr[:, 6].astype(np.float32) if arr.shape[0] else np.zeros((0,), dtype=np.float32))
                    u_list.append(uncertain_per_img[int(idx)] if uncertain_per_img is not None else np.zeros((0, 4), dtype=np.float32))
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
                model.train()
                for m in model.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if is_yolo:
                        l_det = C2._yolo_weighted_masked_loss(
                            model, xb, b_in, w_list, u_list,
                            use_traj_weights=use_traj_weights,
                            use_uncertain_mask=use_uncertain_mask,
                        )
                    elif family == "rtdetr_l":
                        loss_vec, _ = model(b_in)
                        l_det = loss_vec.sum() / max(xb.shape[0], 1)
                    elif is_tv:
                        imgs_l, targets_l = batch_to_frcnn_inputs(
                            {"img": xb.cpu(), "batch_idx": b_in["batch_idx"].cpu(), "cls": b_in["cls"].cpu(), "bboxes": b_in["bboxes"].cpu()},
                            R, device,
                        )
                        loss_dict = model(imgs_l, targets_l)
                        l_det = sum(v for v in loss_dict.values())
                        if use_traj_weights:
                            mean_w = float(np.mean([w.mean() for w in w_list if w.size > 0]))
                            l_det = l_det * mean_w
                    else:
                        raise ValueError(family)

                    if lambda_anchor > 0.0 and src_ref_batches:
                        sb_idx = n_steps % len(src_ref_batches)
                        xb_s = x_src_anchor[sb_idx * batch_size:(sb_idx + 1) * batch_size].to(device, non_blocking=True)
                        cur_s = C2._extract_source_anchor_tensor(model, family, xb_s, nc)
                        ref_s = [t.to(device, non_blocking=True) for t in src_ref_batches[sb_idx]]
                        l_anc = C2._source_anchor_loss(cur_s, ref_s, family, nc, R)
                    else:
                        l_anc = torch.zeros((), device=device)

                    loss = l_det + lambda_anchor * l_anc

                if torch.isfinite(loss):
                    loss.backward()
                    all_p = [p for g in param_groups for p in g["params"]]
                    torch.nn.utils.clip_grad_norm_(all_p, 3.0)
                    opt.step()
                    sched.step()
                    loss_det_sum += float(l_det.detach().item())
                    loss_anc_sum += float(l_anc.detach().item())
                    n_steps += 1
    finally:
        # Algebraically merge LoRA into Conv2d weights -> 100% vanilla 1.0x single-pass model!
        if patched_lora:
            merge_and_detach_conv_lora(patched_lora)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    else:
        peak_vram_mb = 0.0

    return {
        "adapted": n_steps > 0,
        "scope": scope,
        "n_train_params": int(n_train_params),
        "n_steps": n_steps,
        "mean_det_loss": round(loss_det_sum / max(n_steps, 1), 4),
        "mean_anchor_loss": round(loss_anc_sum / max(n_steps, 1), 4),
        "adapt_wall_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "deploy_passes": 1.0,
    }


# =============================================================================
# 5. Full Breakthrough Suite Runner
# =============================================================================

def run_visage_v2_breakthrough(
    ckpt_path: str,
    dataset_name: str,
    protocol_seed: int = 20261218,
    eval_batch_size: int = 32,
    coco_workers: int = 4,
    n_calib: int = 64,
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
    group_map = E4._load_group_map(ds_cfg["split_csv"])

    model, meta = load_trained_cross_family(ckpt_path, device, classes_hint=classes)
    family = str(meta["family"])
    spec = meta["spec"]
    obs_layers = list(spec["obs_layers"])
    act_layers = list(spec["act_layers"])
    m1, m2 = act_layers[0], act_layers[1]
    R = int(meta["imgsz"])
    condition = meta["args"].get("condition", "rgb_full")
    suite = ECF.DATASET_SUITES[dataset_name]

    print(f"\n================ VISAGE v2 PHASE-2 BREAKTHROUGH: {family} on {dataset_name} (R={R}, Ncal={n_calib}) ================", flush=True)
    full_w_snap = _snapshot_full_weights(model)
    full_bn_snap = ES._snapshot_bn_full(model)
    ckpt_bn = P._ckpt_bn_state(model, obs_layers)

    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_ref_split"]),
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
    x_src_anchor = x_ref[:64].clone()

    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    src_state = P._stats_to_state(src_stats, obs_layers)
    W_fisher = P._fisher_weights(src_stats, obs_layers, "fisher")
    W_joint = P._stack_layers(W_fisher, obs_layers)
    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    A3_phys = {ln: A_phys[ln][:, C2.AX3] for ln in obs_layers}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, obs_layers)
    B_unlab, _, _ = ES.compute_unlabeled_nuisance_raw(model, x_ref, m_ref, device, obs_layers, batch_size=min(eval_batch_size, 32))
    QB_joint, _ = P._orthonormal_basis(W_joint[:, None] * P._stack_layers(B_unlab, obs_layers), energy=0.90, max_rank=8)
    del ds_ref, x_ref, m_ref
    gc.collect()

    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    src_eval_rows = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=suite["source_eval_split"]),
        key=lambda r: r["image_id"],
    )
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}

    prepared = []
    views_meta: dict[str, tuple[list[dict], list[dict]]] = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in suite["target_specs"]:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None:
            x_tpool = apply_content_brightness_scale(ds_ho.arr, float(tspec["synthetic_scale"]), cbox)
            tpool_rows, tgt_rows = src_ho_rows, None
            t_imgs, t_gts, vkey, t_id_map = src_eval_imgs, src_eval_gts, "src", src_id_map
        elif tspec.get("stress_mode") is not None:
            x_tpool = E5.apply_compound_stress_u8(ds_ho.arr, cbox, tspec["stress_mode"], base_seed=20261225, workers=8)
            tpool_rows, tgt_rows = src_ho_rows, None
            t_imgs, t_gts, vkey, t_id_map = src_eval_imgs, src_eval_gts, "src", src_id_map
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
        if n_calib <= 64:
            main_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(32, n_pool), replace=False).tolist())
            fb_idx, _, _ = E4.select_disjoint_feedback_indices(tpool_rows, main_idx, group_map, 32, np.random.default_rng(protocol_seed + 713))
            idx_sel = sorted(main_idx + fb_idx)
        else:
            idx_sel = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=min(n_calib, n_pool), replace=False).tolist())
        x_tcal = x_tpool[idx_sel].clone()
        del x_tpool
        prepared.append((tspec, x_tcal, tgt_rows, t_imgs, t_gts, vkey, t_id_map))
    del ds_ho
    gc.collect()

    targets_out: dict[str, Any] = {}
    with ProcessPoolExecutor(
        max_workers=min(max(1, coco_workers), 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        _restore_full_weights(model, full_w_snap)
        dt_src_base = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_base_ap = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_src_base)).result()

        for tspec, x_tcal, tgt_rows, t_imgs, t_gts, vkey, t_id_map in prepared:
            tname = tspec["name"]
            if tspec.get("synthetic_scale") is not None:
                tgt_ds = ScaledContentViewDataset(src_eval_ds, float(tspec["synthetic_scale"]), *cbox)
            elif tspec.get("stress_mode") is not None:
                tgt_ds = E5.CompoundStressViewDataset(src_eval_ds, cbox, tspec["stress_mode"], base_seed=20261299, workers=8)
            else:
                tgt_ds = CachedTensorViewDataset(tgt_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_pack = {
                "loader": DataLoader(tgt_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": tgt_ds,
            }

            _restore_full_weights(model, full_w_snap)
            dt_tbase = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
            _, tgt_base_ap = coco_pool.submit(P._eval_compact_worker, ("tgt_base", vkey, dt_tbase)).result()
            base_pc = tgt_base_ap["per_class_ap50_95_pct"]

            t_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, obs_layers, batch_size=min(eval_batch_size, 32))
            t_state = P._stats_to_state(t_stats, obs_layers)
            d_pool = {ln: t_state[ln] - src_state[ln] for ln in obs_layers}
            d_ckpt = {ln: t_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
            d_jw = W_joint * P._stack_layers(d_pool, obs_layers)
            u3 = P._solve_inversion(A3_joint_w, QB_joint, d_jw, use_oblique=True, lam_rel=0.05)
            inv_gains = IR._u3_to_inv_rgb_gains(u3)
            a025_delta = {m1: 0.25 * d_ckpt[m1], m2: 0.25 * d_ckpt[m2]}

            # Build 4-state baseline consensus & 8-state multi-modal IROR consensus
            pl4 = C2.build_trajectory_pseudo_targets(
                model, family, nc, R, cbox, full_bn_snap, ckpt_bn, act_layers, d_ckpt, inv_gains,
                x_tcal, device, eval_bs=min(eval_batch_size, 32),
            )
            pl8 = build_multimodal_iror_consensus(
                model, family, nc, R, cbox, full_w_snap, ckpt_bn, act_layers, d_ckpt, inv_gains,
                x_tcal, device, eval_bs=min(eval_batch_size, 32),
            )
            pm = pl4["meta"]
            use_a025_auto = (
                pm["a025_ret_025"] >= 0.88
                and 0.90 <= pm["a025_det_ratio_025"] <= 2.50
                and pm["a025_mean_score_delta"] >= -0.02
            )
            safe_init_delta = a025_delta if use_a025_auto else None

            futs: dict[str, tuple[dict[str, Any], Any, Any]] = {}

            def _submit(mname: str, m_meta: dict[str, Any]):
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                futs[mname] = (
                    m_meta,
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_{mname}_s", "src", dt_s)),
                )

            # 1. Baseline 4-state BN-only
            _restore_full_weights(model, full_w_snap)
            am = adapt_visage_v2(
                model, family, nc, R, x_tcal, pl4["consensus"], pl4["uncertain"], x_src_anchor, device,
                scope="bn_only", lr_bn=1e-3, epochs=2, lambda_anchor=2.0,
                init_early_bn_delta=safe_init_delta, ckpt_bn=ckpt_bn, use_traj_weights=False, use_uncertain_mask=False,
            )
            _submit("v1_bn_only_4s", am)

            # 2. 8-state Multi-Modal IROR + BN-only
            _restore_full_weights(model, full_w_snap)
            am = adapt_visage_v2(
                model, family, nc, R, x_tcal, pl8["consensus"], pl8["uncertain"], x_src_anchor, device,
                scope="bn_only", lr_bn=1e-3, epochs=3, lambda_anchor=2.5,
                init_early_bn_delta=safe_init_delta, ckpt_bn=ckpt_bn,
            )
            _submit("v2_bn_only_8s", am)

            # 3. 8-state IROR + BN + Detection Head
            _restore_full_weights(model, full_w_snap)
            am = adapt_visage_v2(
                model, family, nc, R, x_tcal, pl8["consensus"], pl8["uncertain"], x_src_anchor, device,
                scope="bn_head", lr_bn=1e-3, lr_body=2.5e-4, epochs=4, lambda_anchor=3.0,
                init_early_bn_delta=safe_init_delta, ckpt_bn=ckpt_bn,
            )
            _submit("v2_bn_head_8s", am)

            # 4. 8-state IROR + BN + Neck + Head (also feed into Round-2 progressive!)
            _restore_full_weights(model, full_w_snap)
            am_nh = adapt_visage_v2(
                model, family, nc, R, x_tcal, pl8["consensus"], pl8["uncertain"], x_src_anchor, device,
                scope="bn_neck_head", lr_bn=1e-3, lr_body=1.5e-4, epochs=4, lambda_anchor=3.5,
                init_early_bn_delta=safe_init_delta, ckpt_bn=ckpt_bn,
            )
            _submit("v2_bn_neck_head_8s", am_nh)
            # Extract Round-1 student predictions (+ hflip) for Round-2 progressive consensus!
            r1_nh_dts = _infer_all(model, family, nc, R, x_tcal, device, min(eval_batch_size, 32))
            x_hf = _hflip_content_tensor(x_tcal, cbox)
            r1_nh_hf = _unflip_dets_dict(_infer_all(model, family, nc, R, x_hf, device, min(eval_batch_size, 32)), cbox)

            # 5. 8-state IROR + BN + Mergeable Conv2d-LoRA (r=4)
            _restore_full_weights(model, full_w_snap)
            am_lora = adapt_visage_v2(
                model, family, nc, R, x_tcal, pl8["consensus"], pl8["uncertain"], x_src_anchor, device,
                scope="lora_merged", lr_bn=1e-3, lr_body=2.5e-4, epochs=4, lambda_anchor=3.5,
                init_early_bn_delta=safe_init_delta, ckpt_bn=ckpt_bn, lora_rank=4,
            )
            _submit("v2_lora_merged_8s", am_lora)
            r1_lo_dts = _infer_all(model, family, nc, R, x_tcal, device, min(eval_batch_size, 32))
            r1_lo_hf = _unflip_dets_dict(_infer_all(model, family, nc, R, x_hf, device, min(eval_batch_size, 32)), cbox)
            del x_hf

            # 6. Round-2 Progressive Consensus + BN+Neck+Head (fresh from theta_0 + anchor to theta_0!)
            pl_r2_nh = build_multimodal_iror_consensus(
                model, family, nc, R, cbox, full_w_snap, ckpt_bn, act_layers, d_ckpt, inv_gains,
                x_tcal, device, eval_bs=min(eval_batch_size, 32),
                extra_states={"r1_student": r1_nh_dts, "r1_hflip": r1_nh_hf},
                cached_base_dts=pl8["state_dts"],
            )
            _restore_full_weights(model, full_w_snap)
            am_p_nh = adapt_visage_v2(
                model, family, nc, R, x_tcal, pl_r2_nh["consensus"], pl_r2_nh["uncertain"], x_src_anchor, device,
                scope="bn_neck_head", lr_bn=1e-3, lr_body=1.5e-4, epochs=5, lambda_anchor=4.0,
                init_early_bn_delta=safe_init_delta, ckpt_bn=ckpt_bn,
            )
            am_p_nh["r2_consensus_boxes"] = pl_r2_nh["meta"]["n_consensus_boxes"]
            _submit("v2_prog2r_neckhead_8s", am_p_nh)

            # 7. Round-2 Progressive Consensus + Mergeable Conv2d-LoRA (r=4)
            pl_r2_lo = build_multimodal_iror_consensus(
                model, family, nc, R, cbox, full_w_snap, ckpt_bn, act_layers, d_ckpt, inv_gains,
                x_tcal, device, eval_bs=min(eval_batch_size, 32),
                extra_states={"r1_student": r1_lo_dts, "r1_hflip": r1_lo_hf},
                cached_base_dts=pl8["state_dts"],
            )
            _restore_full_weights(model, full_w_snap)
            am_p_lo = adapt_visage_v2(
                model, family, nc, R, x_tcal, pl_r2_lo["consensus"], pl_r2_lo["uncertain"], x_src_anchor, device,
                scope="lora_merged", lr_bn=1e-3, lr_body=2.5e-4, epochs=5, lambda_anchor=4.0,
                init_early_bn_delta=safe_init_delta, ckpt_bn=ckpt_bn, lora_rank=4,
            )
            am_p_lo["r2_consensus_boxes"] = pl_r2_lo["meta"]["n_consensus_boxes"]
            _submit("v2_prog2r_lora_8s", am_p_lo)

            _restore_full_weights(model, full_w_snap)

            methods_res = {}
            parts = []
            for mname, (m_meta, ft, fs) in futs.items():
                _, mt = ft.result()
                _, ms = fs.result()
                dt_pp = round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4)
                ds_pp = round(ms["primary_ap"] - src_base_ap["primary_ap"], 4)
                wc_pp = E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name)
                methods_res[mname] = {
                    **m_meta, "d_tgt_pp": dt_pp, "d_src_pp": ds_pp, "worst_cls_delta_pp": wc_pp,
                    "target": mt, "source": ms,
                }
                parts.append(f"{mname}={dt_pp:+5.2f}/{ds_pp:+5.2f}")

            targets_out[tname] = {
                "target_base": tgt_base_ap,
                "source_base": src_base_ap,
                "iror4_meta": pl4["meta"],
                "iror8_meta": pl8["meta"],
                "methods": methods_res,
            }
            print(f"  [{tname:20s}] base={tgt_base_ap['primary_ap']:5.2f}% (4s={pl4['meta']['n_consensus_boxes']} 8s={pl8['meta']['n_consensus_boxes']}) | " + " | ".join(parts), flush=True)
            del tgt_pack, tgt_ds
            gc.collect()

    return {
        "protocol_version": "visage_v2_phase2_breakthrough_v1",
        "family": family,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "n_calib": n_calib,
        "elapsed_sec": round(time.time() - t0, 1),
        "targets": targets_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=list(ECF.DATASET_SUITES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--coco_workers", type=int, default=4)
    ap.add_argument("--n_calib", type=int, default=64)
    args = ap.parse_args()
    res = run_visage_v2_breakthrough(
        args.ckpt, args.dataset,
        eval_batch_size=args.eval_batch_size,
        coco_workers=args.coco_workers,
        n_calib=args.n_calib,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[SAVED VISAGE v2 PHASE-2] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
