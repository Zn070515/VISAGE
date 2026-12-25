# -*- coding: utf-8 -*-
"""Fast Gate 0 Falsification Probes (Exp 1-3) for B+C Cross-Disciplinary Ideas.

Strictly follows the prioritized 3-probe falsification plan (zero retraining, s42 first):

  Exp 1 — Fixed-Class Logit Compensation & Ranking Audit + Local Spatial/Scale CFAR Control:
    - Tests whether subtracting a per-class constant background logit shift (z' = z - gamma * db_k)
      actually changes COCO AP or merely reduces fixed-threshold detection counts while leaving
      intra-class ranking invariant.
    - Contrasts against spatially-varying 2D annular local-background conditioning (CA-CFAR-style
      ring reference per FPN level P3/P4/P5), which can genuinely alter intra-class ranking.

  Exp 2 — Foreground-Background Robust Statistics Ladder + GT Foreground Oracle:
    - Evaluates consistent source-target drift updates:
          s_new = s_ckpt + alpha * (s_hat_w(tgt) - s_hat_w(src))
      so source and target use the exact same spatial/robust estimator.
    - Ladder on model.1.bn (alpha in {0.5, 1.0}):
        1) global_std           (unweighted global moments; also reports raw d_ckpt reference)
        2) robust_trimmed       (5%-95% per-channel Winsorized/trimmed moments over content pixels)
        3) low_clutter_mask     (semantics-free inverse-gradient-clutter content mask)
        4) pred_soft_fg         (frozen detector's own max-class-score spatial map, soft floor 0.05)
        5) gt_fg_oracle         (supervised diagnostic oracle using GT boxes on calib pool ONLY)
    - Hard gate: if gt_fg_oracle fails to beat global_std meaningfully, stop foreground extraction.

  Exp 3 — A/B/N Channel-Wise Photometric Purity Weighting + TiROD Channel Variance Anatomy:
    - Reuses source Fisher-whitened photometric Jacobian A (3-axis & 5-axis), luminance-matched
      confounder matrix B, and finite-sample estimation noise E_N (8 source draws of N=32):
          w_c = E_{A,c} / (E_{A,c} + beta * E_{B,c} + lam * E_{N,c})
    - Compares channel-weighted BN update against:
        * exact Fisher-norm matched scalar control (same norm along uniform d_ckpt),
        * exact Fisher-norm matched INVERTED-weight control (1 - w_c),
      on single-layer model.1.bn and multi-layer model.1.bn + model.2.cv1.bn.
    - Audits channel-level correlation between target log-variance ratio and (E_A, E_B, E_N, w_c)
      to directly test whether TiROD variance explosion resides in confounder/non-photometric channels.
"""
from __future__ import annotations
import os, sys, gc, json, time, math, argparse, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
import torch
import torch.nn.functional as F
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
import prbn_gate0 as P

OBS_LAYERS = P.OBS_LAYERS  # ["model.0.bn", "model.1.bn", "model.2.cv1.bn"]
AX3 = P.AX3
VAR_EPS = P.VAR_EPS
PROTOCOL_VERSION = "bc_gate0_probes_v1"

DOMAINS_S42 = {
    "antmoving": dict(
        dataset_name="antmoving",
        run_dir="runs/p2_pretrained/rgb_full_s42",
        source_ref_split="val",
        source_eval_split="id_test",
        target_specs=[{"name": "venue_exploratory", "eval_split": "venue_exploratory"}],
    ),
    "tirod": dict(
        dataset_name="tirod",
        run_dir="runs/p2_tirod_sanity_v3/pre640_ep20",
        source_ref_split="val",
        source_eval_split="id_test",
        target_specs=[
            {"name": "venue_high", "eval_split": "venue_high"},
            {"name": "venue_low", "eval_split": "venue_low"},
        ],
    ),
    "bdd100k_none": dict(
        dataset_name="bdd100k",
        run_dir="runs/p2_bdd100k_r640/pre640_none_s42",
        source_ref_split="calib_day",
        source_eval_split="id_test",
        target_specs=[
            {"name": "id_test_synth_dark_055", "synthetic_scale": 0.55},
            {"name": "venue_night", "calib_split": "calib_night", "eval_split": "venue_night"},
        ],
    ),
    "bdd100k_bright": dict(
        dataset_name="bdd100k",
        run_dir="runs/p2_bdd100k_r640/pre640_brightness_s42",
        source_ref_split="calib_day",
        source_eval_split="id_test",
        target_specs=[
            {"name": "id_test_synth_dark_055", "synthetic_scale": 0.55},
            {"name": "venue_night", "calib_split": "calib_night", "eval_split": "venue_night"},
        ],
    ),
}


# =============================================================================
# Exp 1 helpers: Logit-space compensation & 2D local annular CFAR conditioning
# =============================================================================

def probs_to_logits(probs: torch.Tensor, min_eps: float = 1e-20, max_eps: float = 1e-6) -> torch.Tensor:
    """Asymmetric clamp: preserves deep-background probabilities (down to ~1e-20, z ~ -46)
    while avoiding log(0) near 1.0 in float32.
    """
    p = probs.clamp(min=min_eps, max=1.0 - max_eps)
    return torch.log(p) - torch.log1p(-p)


def _extract_pred_and_logits(out) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (pred_post_sigmoid, exact_pre_sigmoid_logits) from YOLO11n eval output.
    Reads exact pre-sigmoid logits from out[1]['scores'] when present (Ultralytics Detect),
    falling back to probs_to_logits(pred[:, 4:, :]) otherwise.
    """
    if isinstance(out, (list, tuple)):
        pred = out[0]
        if len(out) > 1 and isinstance(out[1], dict) and "scores" in out[1]:
            raw_z = out[1]["scores"]
            if raw_z.shape == pred[:, 4:, :].shape:
                return pred, raw_z
        return pred, probs_to_logits(pred[:, 4:, :])
    return out, probs_to_logits(out[:, 4:, :])


def apply_global_logit_shift(logits_or_probs: torch.Tensor, delta_b: torch.Tensor, gamma: float,
                             is_logits: bool = False) -> torch.Tensor:
    """Subtract a per-class constant gamma * delta_b[k] in logit space and return probabilities.
    logits_or_probs: (B, nc, A), delta_b: (nc,). Strictly monotone within each class!
    """
    z = logits_or_probs if is_logits else probs_to_logits(logits_or_probs)
    z_new = z - float(gamma) * delta_b.view(1, -1, 1).to(z.device, dtype=z.dtype)
    return torch.sigmoid(z_new)


def _annular_local_stats_2d(z_map: torch.Tensor, outer_k: int = 7, guard_k: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """2D CA-CFAR annular background mean & std around each cell (excluding guard_k x guard_k center).
    z_map: (B, C, H, W). Centers before squaring to prevent float32 variance cancellation.
    """
    assert outer_k > guard_k and outer_k % 2 == 1 and guard_k % 2 == 1
    pad_o = outer_k // 2
    pad_g = guard_k // 2
    area_o = float(outer_k * outer_k)
    area_g = float(guard_k * guard_k)
    area_ring = area_o - area_g

    z_shift = z_map.mean(dim=(2, 3), keepdim=True)
    zc = z_map - z_shift

    z_o = F.pad(zc, (pad_o, pad_o, pad_o, pad_o), mode="replicate")
    sum_o = F.avg_pool2d(z_o, kernel_size=outer_k, stride=1) * area_o
    sq_o = F.avg_pool2d(z_o * z_o, kernel_size=outer_k, stride=1) * area_o

    z_g = F.pad(zc, (pad_g, pad_g, pad_g, pad_g), mode="replicate")
    sum_g = F.avg_pool2d(z_g, kernel_size=guard_k, stride=1) * area_g
    sq_g = F.avg_pool2d(z_g * z_g, kernel_size=guard_k, stride=1) * area_g

    mu_c = (sum_o - sum_g) / area_ring
    var = torch.clamp((sq_o - sq_g) / area_ring - mu_c * mu_c, min=1e-6)
    return mu_c + z_shift, torch.sqrt(var)


def apply_local_cfar_fpn(logits_or_probs: torch.Tensor, R: int, mode: str = "sub",
                         gamma: float = 0.5, outer_k: int = 7, guard_k: int = 3,
                         is_logits: bool = False) -> torch.Tensor:
    """Spatially-varying per-FPN-level local background conditioning in logit space.
    logits_or_probs: (B, nc, A) where A = (R/8)^2 + (R/16)^2 + (R/32)^2.
      - mode == 'sub':  z' = z - gamma * (mu_local - mu_img_level)
                        (suppresses locally elevated clutter/glare regions while preserving level mean)
      - mode == 'norm': z' = mu_img_level + std_img_level * (z - mu_local) / (std_local + 0.25)
                        (full local z-score mapped back to per-image level scale)
    """
    B, nc, A = logits_or_probs.shape
    h3, h4, h5 = R // 8, R // 16, R // 32
    n3, n4, n5 = h3 * h3, h4 * h4, h5 * h5
    if n3 + n4 + n5 != A:
        raise ValueError(f"Anchor count mismatch: expected {n3 + n4 + n5} for R={R}, got {A}")

    z = logits_or_probs if is_logits else probs_to_logits(logits_or_probs)
    outs = []
    offset = 0
    for h_l, n_l in ((h3, n3), (h4, n4), (h5, n5)):
        z_l = z[:, :, offset:offset + n_l].view(B, nc, h_l, h_l)
        offset += n_l
        # Adapt kernel if level grid is tiny (e.g. P5 at R=160 is 5x5)
        ok = min(outer_k, h_l if h_l % 2 == 1 else max(3, h_l - 1))
        gk = min(guard_k, max(1, ok - 2))
        if ok <= gk:
            outs.append(z_l.reshape(B, nc, n_l))
            continue
        mu_loc, sd_loc = _annular_local_stats_2d(z_l, outer_k=ok, guard_k=gk)
        mu_lvl = z_l.mean(dim=(2, 3), keepdim=True)
        sd_lvl = z_l.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        if mode == "sub":
            z_new = z_l - float(gamma) * (mu_loc - mu_lvl)
        elif mode == "norm":
            z_new = mu_lvl + sd_lvl * ((z_l - mu_loc) / (sd_loc + 0.25))
        else:
            raise ValueError(f"Unknown local CFAR mode: {mode}")
        outs.append(z_new.reshape(B, nc, n_l))
    return torch.sigmoid(torch.cat(outs, dim=2))


@torch.no_grad()
def estimate_bg_logit_shift(model, ckpt_bn: dict, bn_delta: dict[str, np.ndarray],
                            x_tcal: torch.Tensor, device, batch_size: int = 32,
                            bg_prob_thresh: float = 0.05) -> tuple[torch.Tensor, dict]:
    """Estimate per-class median background logit shift delta_b_k = median(z_post - z_pre)
    over anchors with p_pre < bg_prob_thresh on unlabeled calibration images x_tcal,
    using exact pre-sigmoid logits from Detect head when available.
    """
    model.eval()
    try:
        P._restore_bn(model, ckpt_bn)
        pre_p_chunks, pre_z_chunks = [], []
        for i in range(0, x_tcal.shape[0], batch_size):
            out = model(x_tcal[i:i + batch_size].to(device))
            pred, raw_z = _extract_pred_and_logits(out)
            pre_p_chunks.append(pred[:, 4:, :].detach().cpu())
            pre_z_chunks.append(raw_z.detach().cpu())
        p_pre = torch.cat(pre_p_chunks, dim=0)
        z_pre = torch.cat(pre_z_chunks, dim=0)

        P._apply_state_delta(model, ckpt_bn, bn_delta)
        post_z_chunks = []
        for i in range(0, x_tcal.shape[0], batch_size):
            out = model(x_tcal[i:i + batch_size].to(device))
            _, raw_z = _extract_pred_and_logits(out)
            post_z_chunks.append(raw_z.detach().cpu())
        z_post = torch.cat(post_z_chunks, dim=0)
    finally:
        P._restore_bn(model, ckpt_bn)

    dz = z_post - z_pre  # (N, nc, A)
    nc = p_pre.shape[1]
    delta_b = torch.zeros(nc, dtype=torch.float32)
    bg_fracs = []
    for k in range(nc):
        mask = p_pre[:, k, :] < bg_prob_thresh
        bg_fracs.append(float(mask.float().mean().item()))
        vals = dz[:, k, :][mask] if int(mask.sum().item()) > 0 else dz[:, k, :].reshape(-1)
        delta_b[k] = float(torch.median(vals).item())
    audit = {
        "delta_b_per_cls": [round(float(v), 4) for v in delta_b.tolist()],
        "delta_b_mean": round(float(delta_b.mean().item()), 4),
        "bg_anchor_frac_mean": round(float(np.mean(bg_fracs)), 4),
    }
    return delta_b, audit


@torch.no_grad()
def predict_dets_with_score_transform(model, eval_pack: dict, img_id_to_1idx: dict[str, int],
                                      R: int, nc: int, device,
                                      score_fn=None,
                                      conf: float = 0.001, iou: float = 0.7, max_det: int = 300) -> tuple[np.ndarray, dict]:
    """Run model inference with an optional score_fn(raw_logits) -> probs_new BEFORE NMS,
    and return both compact COCO array (N_det, 7) and detection count telemetry (det@0.05, det@0.25).
    """
    from ultralytics.utils.nms import non_max_suppression
    loader = eval_pack["loader"]
    model.eval()
    chunks = []
    n_det_005 = 0
    n_det_025 = 0
    n_imgs = 0
    for batch in loader:
        im = batch["img"].to(device, non_blocking=True)
        out = model(im)
        pred, raw_z = _extract_pred_and_logits(out)
        if score_fn is not None:
            pred = pred.clone()
            pred[:, 4:, :] = score_fn(raw_z)
        dets = non_max_suppression(pred, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=nc)
        for img_id, det in zip(batch["image_id"], dets):
            n_imgs += 1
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
            sc = d[keep, 4]
            n_det_005 += int(np.sum(sc >= 0.05))
            n_det_025 += int(np.sum(sc >= 0.25))
            n_k = int(np.sum(keep))
            arr = np.empty((n_k, 7), dtype=np.float64)
            arr[:, 0] = float(img_id_to_1idx[img_id])
            arr[:, 1] = x1[keep]
            arr[:, 2] = y1[keep]
            arr[:, 3] = w[keep]
            arr[:, 4] = h[keep]
            arr[:, 5] = sc
            arr[:, 6] = d[keep, 5] + 1.0
            chunks.append(arr)
    dt_arr = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 7), dtype=np.float64)
    stats = {
        "n_det_total": int(dt_arr.shape[0]),
        "det_005_per_img": round(n_det_005 / max(n_imgs, 1), 3),
        "det_025_per_img": round(n_det_025 / max(n_imgs, 1), 3),
    }
    return dt_arr, stats


# =============================================================================
# Exp 2 helpers: Spatial / Robust / Foreground-Weighted BN Moment Estimators
# =============================================================================

def build_gt_fg_masks(rows: list[dict], gts: list[dict], content_mask: torch.Tensor, R: int) -> tuple[torch.Tensor, int]:
    """Binary (N, 1, R, R) float32 foreground mask from GT boxes (diagnostic oracle ONLY).
    Empty-GT images stay at 0.0 so they do NOT flood the foreground pool with pure background;
    falls back to content_mask ONLY if the entire pool has zero valid GT boxes.
    Returns (fg_mask, n_empty_gt_imgs).
    """
    N = len(rows)
    id_to_i = {r["image_id"]: i for i, r in enumerate(rows)}
    fg = torch.zeros((N, 1, R, R), dtype=torch.float32)
    has_box = np.zeros(N, dtype=bool)
    for g in gts:
        ii = id_to_i.get(g["image_id"])
        if ii is None:
            continue
        x1, y1, x2, y2 = g["bbox_xyxy"]
        ix1 = max(0, int(math.floor(x1)))
        iy1 = max(0, int(math.floor(y1)))
        ix2 = min(R, max(ix1 + 1, int(math.ceil(x2))))
        iy2 = min(R, max(iy1 + 1, int(math.ceil(y2))))
        if ix2 > ix1 and iy2 > iy1:
            fg[ii, 0, iy1:iy2, ix1:ix2] = 1.0
            has_box[ii] = True
    n_empty = int(np.sum(~has_box))
    if not np.any(has_box):
        fg = content_mask.to(torch.float32)
    return fg, n_empty


def build_low_clutter_masks(x_f32: torch.Tensor, content_mask: torch.Tensor) -> torch.Tensor:
    """Semantics-free spatial weight map (N, 1, R, R) inside unpadded content region that
    down-weights extreme high-frequency clutter/texture spikes and extreme specular highlights.
    Uses inverse normalized gradient energy + specular-highlight damping (zero labels).
    """
    luma = 0.299 * x_f32[:, 0:1] + 0.587 * x_f32[:, 1:2] + 0.114 * x_f32[:, 2:3]
    gx = torch.abs(F.pad(luma[:, :, :, 1:] - luma[:, :, :, :-1], (0, 1, 0, 0)))
    gy = torch.abs(F.pad(luma[:, :, 1:, :] - luma[:, :, :-1, :], (0, 0, 0, 1)))
    grad = gx + gy
    cm = content_mask.to(torch.float32)
    denom = cm.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    mean_g = (grad * cm).sum(dim=(2, 3), keepdim=True) / denom
    # Down-weight pixels with >2x average texture gradient and saturated specular pixels (>0.92 luma)
    w_tex = 1.0 / (1.0 + (grad / (mean_g + 1e-4)) ** 2)
    w_glare = torch.where(luma > 0.92, torch.full_like(luma, 0.1), torch.ones_like(luma))
    w = cm * w_tex * w_glare
    return w


@torch.no_grad()
def build_pred_soft_fg_masks(model, x_f32: torch.Tensor, content_mask: torch.Tensor,
                             R: int, device, batch_size: int = 32, floor: float = 0.05) -> torch.Tensor:
    """Build continuous soft foreground spatial weight map (N, 1, R, R) from the frozen
    detector's own raw anchor max-class probabilities (projected across P3/P4/P5 onto R x R).
    Strictly label-free and identical on source & target.
    """
    h3, h4, h5 = R // 8, R // 16, R // 32
    n3, n4, n5 = h3 * h3, h4 * h4, h5 * h5
    model.eval()
    maps = []
    for i in range(0, x_f32.shape[0], batch_size):
        xb = x_f32[i:i + batch_size].to(device)
        cm_b = content_mask[i:i + batch_size].to(torch.float32)
        out = model(xb)
        pred = out[0] if isinstance(out, (list, tuple)) else out
        max_p = pred[:, 4:, :].max(dim=1).values  # (b, A)
        if max_p.shape[1] != n3 + n4 + n5:
            raise ValueError(f"Anchor count mismatch: expected {n3 + n4 + n5} for R={R}, got {max_p.shape[1]}")
        p3 = F.interpolate(max_p[:, :n3].view(-1, 1, h3, h3), size=(R, R), mode="bilinear", align_corners=False)
        p4 = F.interpolate(max_p[:, n3:n3 + n4].view(-1, 1, h4, h4), size=(R, R), mode="bilinear", align_corners=False)
        p5 = F.interpolate(max_p[:, n3 + n4:n3 + n4 + n5].view(-1, 1, h5, h5), size=(R, R), mode="bilinear", align_corners=False)
        pmap = torch.maximum(torch.maximum(p3, p4), p5).cpu() * cm_b
        # Normalize per-image strictly within unpadded content region, then add soft floor
        pmax = pmap.amax(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        maps.append((floor + (1.0 - floor) * (pmap / pmax)) * cm_b)
    return torch.cat(maps, dim=0)


@torch.no_grad()
def weighted_or_trimmed_bn_stats(model, x_f32: torch.Tensor, device, layer_names: list[str],
                                 spatial_weights: torch.Tensor | None = None,
                                 trim_frac: float = 0.0,
                                 max_samples_per_img: int = 4096,
                                 batch_size: int = 32) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Compute exact spatially-weighted OR quantile-trimmed population BN input moments.
    - If spatial_weights (N, 1, R, R) is provided and trim_frac == 0:
        downsamples weights via area-pooling to each BN input's (H_l, W_l) and computes
        weighted mean & weighted variance in float64.
    - If trim_frac > 0 (e.g. 0.05 -> trim bottom 5% & top 5% per channel over pixels with
        downsampled weight > 0): draws a deterministic per-image random quota (up to
        max_samples_per_img) with zero spatial phase aliasing and equal per-image weight,
        then computes trimmed mean & trimmed variance in float64.
    """
    if trim_frac > 0.0:
        bufs = {ln: [] for ln in layer_names}
        handles = []
        img_offset = [0]

        def _make_trim_hook(ln, cur_w_ref):
            def hook(mod, inp, out):
                feat = inp[0].detach()  # (b, C, H, W)
                b, C, H, W = feat.shape
                wb = cur_w_ref[0]
                if wb is not None:
                    w_l = F.adaptive_avg_pool2d(wb.to(feat.device, dtype=feat.dtype), (H, W))[:, 0] > 0.0
                else:
                    w_l = None
                for j in range(b):
                    g_idx = img_offset[0] + j
                    fj = feat[j].reshape(C, -1)  # (C, H*W)
                    if w_l is not None:
                        m_j = w_l[j].reshape(-1)
                        valid_idx = torch.nonzero(m_j, as_tuple=False).squeeze(1)
                        n_v = int(valid_idx.numel())
                        if n_v == 0:
                            continue
                        if n_v > max_samples_per_img:
                            rng_j = np.random.default_rng(100003 + g_idx * 97)
                            sel = torch.from_numpy(rng_j.choice(n_v, size=max_samples_per_img, replace=False)).to(feat.device)
                            valid_idx = valid_idx[sel]
                        bufs[ln].append(fj[:, valid_idx].cpu())
                    else:
                        n_v = fj.shape[1]
                        if n_v > max_samples_per_img:
                            rng_j = np.random.default_rng(100003 + g_idx * 97)
                            sel = torch.from_numpy(rng_j.choice(n_v, size=max_samples_per_img, replace=False)).to(feat.device)
                            bufs[ln].append(fj[:, sel].cpu())
                        else:
                            bufs[ln].append(fj.cpu())
            return hook

        cur_w = [None]
        for ln in layer_names:
            handles.append(model.get_submodule(ln).register_forward_hook(_make_trim_hook(ln, cur_w)))
        model.eval()
        try:
            for i in range(0, x_f32.shape[0], batch_size):
                img_offset[0] = i
                cur_w[0] = None if spatial_weights is None else spatial_weights[i:i + batch_size]
                model(x_f32[i:i + batch_size].to(device))
        finally:
            for h in handles:
                h.remove()

        out = {}
        for ln in layer_names:
            if not bufs[ln]:
                raise ValueError(f"Empty valid pixel mask for trimmed BN stats on layer {ln}")
            all_v = torch.cat(bufs[ln], dim=1)  # (C, M)
            C, M = all_v.shape
            if M == 0:
                raise ValueError(f"Zero valid samples collected for trimmed BN stats on layer {ln}")
            lo_k = int(math.floor(trim_frac * M))
            hi_k = max(lo_k + 1, int(math.ceil((1.0 - trim_frac) * M)))
            means = np.zeros(C, dtype=np.float64)
            vars_ = np.zeros(C, dtype=np.float64)
            for c in range(C):
                arr = np.sort(all_v[c].numpy().astype(np.float64))
                sl = arr[lo_k:hi_k]
                means[c] = float(sl.mean())
                vars_[c] = max(float(sl.var()), 1e-12)
            out[ln] = (torch.from_numpy(means).float(), torch.from_numpy(vars_).float())
        return out

    # Weighted exact moments path
    states = {ln: {"wsum": None, "wx": None, "wx2": None} for ln in layer_names}
    cur_w = [None]
    handles = []

    def _make_w_hook(ln):
        st = states[ln]
        def hook(mod, inp, out):
            feat = inp[0].detach().double()  # (b, C, H, W)
            b, C, H, W = feat.shape
            wb = cur_w[0]
            if wb is None:
                w_l = torch.ones((b, 1, H, W), device=feat.device, dtype=torch.float64)
            else:
                w_l = F.adaptive_avg_pool2d(wb.to(feat.device, dtype=torch.float64), (H, W)).clamp(min=0.0)
            wsum = w_l.sum().cpu()
            wx = (feat * w_l).sum(dim=(0, 2, 3)).cpu()
            wx2 = (feat * feat * w_l).sum(dim=(0, 2, 3)).cpu()
            if st["wsum"] is None:
                st["wsum"], st["wx"], st["wx2"] = wsum, wx, wx2
            else:
                st["wsum"] += wsum
                st["wx"] += wx
                st["wx2"] += wx2
        return hook

    for ln in layer_names:
        handles.append(model.get_submodule(ln).register_forward_hook(_make_w_hook(ln)))
    model.eval()
    try:
        for i in range(0, x_f32.shape[0], batch_size):
            cur_w[0] = None if spatial_weights is None else spatial_weights[i:i + batch_size]
            model(x_f32[i:i + batch_size].to(device))
    finally:
        for h in handles:
            h.remove()

    out = {}
    for ln in layer_names:
        st = states[ln]
        ws = max(float(st["wsum"].item()), 1e-12)
        mean = st["wx"] / ws
        var = torch.clamp(st["wx2"] / ws - mean * mean, min=1e-12)
        out[ln] = (mean.float(), var.float())
    return out


# =============================================================================
# Exp 3 helpers: A/B/N Channel-Wise Purity Weighting & Variance Anatomy
# =============================================================================

def compute_channel_abn_energies(A_layer: np.ndarray, B_layer: np.ndarray,
                                 noise_diffs: np.ndarray, w_fisher: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-channel scale-normalized Fisher-whitened energies (E_A, E_B, E_N).
    A_layer: (2C, p), B_layer: (2C, q), noise_diffs: (2C, K), w_fisher: (2C,).
    Each energy vector has shape (C,) and mean value 1.0 (sum = C) so beta/lam are dimensionless.
    """
    D2 = A_layer.shape[0]
    assert D2 % 2 == 0
    C = D2 // 2
    Aw = w_fisher[:, None] * A_layer
    Bw = w_fisher[:, None] * B_layer if B_layer.size > 0 else np.zeros((D2, 0), dtype=np.float64)
    Nw = w_fisher[:, None] * noise_diffs

    def _chan_energy(M: np.ndarray) -> np.ndarray:
        if M.shape[1] == 0:
            return np.zeros(C, dtype=np.float64)
        e2c = np.mean(M ** 2, axis=1)  # (2C,)
        ec = e2c[:C] + e2c[C:]         # combine mu + log_var Fisher energy for channel c
        mean_e = float(np.mean(ec))
        if mean_e <= 1e-12:
            return np.zeros(C, dtype=np.float64)
        return ec / mean_e

    return {
        "E_A": _chan_energy(Aw),
        "E_B": _chan_energy(Bw),
        "E_N": _chan_energy(Nw),
    }


def channel_purity_weights(E_A: np.ndarray, E_B: np.ndarray, E_N: np.ndarray,
                           beta: float = 1.0, lam: float = 0.5) -> np.ndarray:
    denom = E_A + float(beta) * E_B + float(lam) * E_N + 1e-12
    return np.clip(E_A / denom, 0.0, 1.0)


def apply_channel_weights_to_delta(d_layer: np.ndarray, w_c: np.ndarray) -> np.ndarray:
    """Multiply both mu and log_var components of channel c by w_c[c]."""
    C = w_c.shape[0]
    assert d_layer.shape[0] == 2 * C
    w2 = np.concatenate([w_c, w_c], axis=0)
    return w2 * d_layer


def matched_norm_scalar_delta(d_target_by_layer: dict[str, np.ndarray],
                              d_ref_by_layer: dict[str, np.ndarray],
                              W_fisher: dict[str, np.ndarray],
                              layers: list[str]) -> tuple[dict[str, np.ndarray], float]:
    """Scale uniform direction d_ref_by_layer by a single global scalar alpha_eq
    so its joint Fisher-Rao norm exactly matches d_target_by_layer.
    Returns zeros and alpha_eq=0.0 if d_ref_by_layer has negligible norm.
    """
    n_tgt = math.sqrt(sum(float(np.sum((W_fisher[ln] * d_target_by_layer[ln]) ** 2)) for ln in layers))
    n_ref = math.sqrt(sum(float(np.sum((W_fisher[ln] * d_ref_by_layer[ln]) ** 2)) for ln in layers))
    if n_ref <= 1e-12 or n_tgt <= 1e-12:
        return {ln: np.zeros_like(d_ref_by_layer[ln]) for ln in layers}, 0.0
    alpha_eq = n_tgt / n_ref
    return {ln: alpha_eq * d_ref_by_layer[ln] for ln in layers}, float(alpha_eq)


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return 0.0
    xs = x - x.mean()
    ys = y - y.mean()
    denom = float(np.linalg.norm(xs) * np.linalg.norm(ys))
    return float(np.dot(xs, ys) / denom) if denom > 1e-12 else 0.0


# =============================================================================
# Main per-domain runner
# =============================================================================

def run_domain_probes(domain_tag: str, cfg: dict, exps: set[int],
                      n_src_ref: int, n_tgt_calib: int, seed: int,
                      device, batch_size: int = 32, coco_workers: int = 10) -> dict:
    t0 = time.time()
    dataset_name = cfg["dataset_name"]
    run_dir = cfg["run_dir"]
    source_ref_split = cfg["source_ref_split"]
    source_eval_split = cfg["source_eval_split"]
    target_specs = cfg["target_specs"]

    print(f"\n================ B+C GATE 0 PROBES (exps={sorted(exps)}): {domain_tag} ({dataset_name}) ================", flush=True)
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
    ckpt_bn = P._ckpt_bn_state(model, OBS_LAYERS)

    # 1. Source reference & held-out pools (exact same split as prbn_gate0.py)
    all_src_ref = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_ref_split),
                         key=lambda r: r["image_id"])
    rng_s = np.random.default_rng(seed)
    perm_s = rng_s.permutation(len(all_src_ref))
    n_ref = min(n_src_ref, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])

    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(src_ref_rows, R)
    _, gts_ref = ground_truth_for(src_ref_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)

    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    _, gts_ho = ground_truth_for(src_ho_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    m_ho = P._build_content_mask(src_ho_rows, R)

    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, OBS_LAYERS, batch_size=batch_size)
    src_state = P._stats_to_state(src_stats, OBS_LAYERS)
    W_fisher = P._fisher_weights(src_stats, OBS_LAYERS, "fisher")

    # Precompute Exp 2 source-side estimator states (on x_ref, once per domain)
    exp2_src_states = {}
    exp2_src_empty_gt = 0
    if 2 in exps:
        print("  [Exp 2] Precomputing source-side estimator states on x_ref...", flush=True)
        P._restore_bn(model, ckpt_bn)
        w_low_ref = build_low_clutter_masks(x_ref, m_ref)
        w_pred_ref = build_pred_soft_fg_masks(model, x_ref, m_ref, R, device, batch_size=batch_size)
        w_gt_ref, exp2_src_empty_gt = build_gt_fg_masks(src_ref_rows, gts_ref, m_ref, R)
        print(f"    [Exp 2 src] n_empty_gt_imgs={exp2_src_empty_gt}/{len(src_ref_rows)}, gt_fg_area_frac={float(w_gt_ref.mean()):.4f}", flush=True)
        exp2_src_states["global_std"] = src_state
        exp2_src_states["content_only"] = P._stats_to_state(
            weighted_or_trimmed_bn_stats(model, x_ref, device, ["model.1.bn"], spatial_weights=m_ref.float(), batch_size=batch_size),
            ["model.1.bn"],
        )
        exp2_src_states["robust_trimmed"] = P._stats_to_state(
            weighted_or_trimmed_bn_stats(model, x_ref, device, ["model.1.bn"], spatial_weights=m_ref.float(), trim_frac=0.05, batch_size=batch_size),
            ["model.1.bn"],
        )
        exp2_src_states["low_clutter_mask"] = P._stats_to_state(
            weighted_or_trimmed_bn_stats(model, x_ref, device, ["model.1.bn"], spatial_weights=w_low_ref, batch_size=batch_size),
            ["model.1.bn"],
        )
        exp2_src_states["pred_soft_fg"] = P._stats_to_state(
            weighted_or_trimmed_bn_stats(model, x_ref, device, ["model.1.bn"], spatial_weights=w_pred_ref, batch_size=batch_size),
            ["model.1.bn"],
        )
        exp2_src_states["gt_fg_oracle"] = P._stats_to_state(
            weighted_or_trimmed_bn_stats(model, x_ref, device, ["model.1.bn"], spatial_weights=w_gt_ref, batch_size=batch_size),
            ["model.1.bn"],
        )

    # Precompute Exp 3 source-side A, B, and finite-sample E_N
    exp3_energies = {}
    exp3_b_audit = None
    if 3 in exps:
        print("  [Exp 3] Computing photometric A, luminance-matched B, and finite-sample noise E_N...", flush=True)
        P._restore_bn(model, ckpt_bn)
        A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, OBS_LAYERS, batch_size=batch_size)
        B_raw_phys, _, exp3_b_audit = P._compute_semantic_confounder_raw(
            model, x_ref, m_ref, src_ref_rows, gts_ref, classes, device, OBS_LAYERS, batch_size=batch_size
        )
        rng_n = np.random.default_rng(seed + 909)
        noise_cols = {ln: [] for ln in OBS_LAYERS}
        k_n = min(n_tgt_calib, x_ref.shape[0])
        for _ in range(8):
            idx_n = sorted(rng_n.choice(x_ref.shape[0], size=k_n, replace=False).tolist())
            sn = P._stats_to_state(exact_stats_multi_layer_single_pass(model, x_ref[idx_n], device, OBS_LAYERS, batch_size=batch_size), OBS_LAYERS)
            for ln in OBS_LAYERS:
                noise_cols[ln].append(sn[ln] - src_state[ln])
        for ln in OBS_LAYERS:
            N_mat = np.stack(noise_cols[ln], axis=1)
            exp3_energies[ln] = {
                "3ax": compute_channel_abn_energies(A_phys[ln][:, AX3], B_raw_phys[ln], N_mat, W_fisher[ln]),
                "5ax": compute_channel_abn_energies(A_phys[ln], B_raw_phys[ln], N_mat, W_fisher[ln]),
            }

    # 2. Pre-cache source & target evaluation views
    src_eval_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
                           key=lambda r: r["image_id"])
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
            tpool_rows = src_ho_rows
            tpool_gts = gts_ho
            tpool_mask = m_ho
            tgt_ds = ScaledContentViewDataset(src_eval_ds, sc_val, *cbox)
            tgt_eval_pack = {
                "loader": DataLoader(tgt_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": tgt_ds,
            }
            vkey = "src"
            t_id_map = src_id_map
        else:
            if tspec.get("calib_split") is not None:
                cal_rows_all = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["calib_split"])
                cal_rows_pool = P._sample_deterministic(cal_rows_all, min(256, len(cal_rows_all)), seed)
                tgt_eval_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["eval_split"]),
                                       key=lambda r: r["image_id"])
            else:
                full_t = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["eval_split"])
                cal_rows_pool, tgt_eval_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=seed, calib_frac=0.5)
                cal_rows_pool = P._sample_deterministic(cal_rows_pool, min(256, len(cal_rows_pool)), seed)
                tgt_eval_rows = sorted(tgt_eval_rows, key=lambda r: r["image_id"])
            ds_tpool = CachedTensorViewDataset(cal_rows_pool, ds_root, condition, R, brightness_scale=1.0, workers=8)
            x_tpool = ds_tpool.arr.to(torch.float32) / 255.0
            tpool_rows = cal_rows_pool
            _, tpool_gts = ground_truth_for(cal_rows_pool, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            tpool_mask = P._build_content_mask(cal_rows_pool, R)

            t_imgs, t_gts = ground_truth_for(tgt_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            t_ds = CachedTensorViewDataset(tgt_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_eval_pack = {
                "loader": DataLoader(t_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": t_ds,
            }
            vkey = f"tgt_{tname}"
            views_meta[vkey] = (t_imgs, t_gts)
            t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
        prepared_targets.append((tspec, x_tpool, tpool_rows, tpool_gts, tpool_mask, tgt_eval_pack, vkey, t_id_map))

    target_results = {}
    with ProcessPoolExecutor(
        max_workers=max(1, coco_workers),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        P._restore_bn(model, ckpt_bn)
        dt_src_base, src_base_det_stats = predict_dets_with_score_transform(model, src_eval_pack, src_id_map, R, nc, device)
        _, src_base_ap = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_src_base)).result()
        print(f"  Source `{source_eval_split}` baseline primary AP = {src_base_ap['primary_ap']:.2f}%", flush=True)

        for tspec, x_tpool, tpool_rows, tpool_gts, tpool_mask, tgt_eval_pack, vkey, t_id_map in prepared_targets:
            tname = tspec["name"]
            print(f"\n  --- Target: `{tname}` ---", flush=True)
            # Always restore frozen checkpoint BN state before each target!
            P._restore_bn(model, ckpt_bn)

            n_pool = x_tpool.shape[0]
            k_cal = min(n_tgt_calib, n_pool)
            main_idx = sorted(np.random.default_rng(seed + 13).choice(n_pool, size=k_cal, replace=False).tolist())
            x_tcal = x_tpool[main_idx]
            cal_rows = [tpool_rows[i] for i in main_idx]
            cal_mask = tpool_mask[main_idx]
            cal_id_set = {r["image_id"] for r in cal_rows}
            cal_gts = [g for g in tpool_gts if g["image_id"] in cal_id_set]

            tgt_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, OBS_LAYERS, batch_size=batch_size)
            tgt_state = P._stats_to_state(tgt_stats, OBS_LAYERS)
            d_ckpt = {ln: tgt_state[ln] - ckpt_bn[ln][2] for ln in OBS_LAYERS}

            # Target baseline
            dt_tbase, tbase_det_stats = predict_dets_with_score_transform(model, tgt_eval_pack, t_id_map, R, nc, device)
            _, tgt_base_ap = coco_pool.submit(P._eval_compact_worker, ("tgt_base", vkey, dt_tbase)).result()
            print(f"    Target baseline primary AP = {tgt_base_ap['primary_ap']:.2f}% | det@0.05={tbase_det_stats['det_005_per_img']} det@0.25={tbase_det_stats['det_025_per_img']}", flush=True)

            t_out = {
                "target_base": tgt_base_ap,
                "target_base_det_stats": tbase_det_stats,
                "source_base": src_base_ap,
            }

            # =================================================================
            # EXP 1: Global Logit Debiasing & Local Annular CFAR Audit
            # =================================================================
            if 1 in exps:
                print("    [Exp 1] Running global logit debias & 2D local annular CFAR audit...", flush=True)
                delta_b, db_audit = estimate_bg_logit_shift(
                    model, ckpt_bn, {"model.1.bn": d_ckpt["model.1.bn"]}, x_tcal, device, batch_size=batch_size
                )
                e1_jobs = [
                    ("m1_std_bn", {"model.1.bn": d_ckpt["model.1.bn"]}, None),
                    ("m1_global_logit_g050", {"model.1.bn": d_ckpt["model.1.bn"]},
                     lambda z, db=delta_b: apply_global_logit_shift(z, db, gamma=0.5, is_logits=True)),
                    ("m1_global_logit_g100", {"model.1.bn": d_ckpt["model.1.bn"]},
                     lambda z, db=delta_b: apply_global_logit_shift(z, db, gamma=1.0, is_logits=True)),
                    ("m1_local_cfar_sub_g050", {"model.1.bn": d_ckpt["model.1.bn"]},
                     lambda z: apply_local_cfar_fpn(z, R, mode="sub", gamma=0.5, is_logits=True)),
                    ("m1_local_cfar_sub_g100", {"model.1.bn": d_ckpt["model.1.bn"]},
                     lambda z: apply_local_cfar_fpn(z, R, mode="sub", gamma=1.0, is_logits=True)),
                    ("m1_local_cfar_norm", {"model.1.bn": d_ckpt["model.1.bn"]},
                     lambda z: apply_local_cfar_fpn(z, R, mode="norm", is_logits=True)),
                    ("base_local_cfar_sub_g050", {},
                     lambda z: apply_local_cfar_fpn(z, R, mode="sub", gamma=0.5, is_logits=True)),
                ]
                futs = {}
                det_stats_map = {}
                for mname, bn_d, sfn in e1_jobs:
                    if bn_d:
                        P._apply_state_delta(model, ckpt_bn, bn_d)
                    else:
                        P._restore_bn(model, ckpt_bn)
                    dt_t, st_t = predict_dets_with_score_transform(model, tgt_eval_pack, t_id_map, R, nc, device, score_fn=sfn)
                    futs[(mname, "tgt")] = coco_pool.submit(P._eval_compact_worker, (f"{mname}:tgt", vkey, dt_t))
                    det_stats_map[mname] = st_t
                    # Evaluate source retention for key variants (avoid unnecessary duplicate base eval)
                    dt_s, _ = predict_dets_with_score_transform(model, src_eval_pack, src_id_map, R, nc, device, score_fn=sfn)
                    futs[(mname, "src")] = coco_pool.submit(P._eval_compact_worker, (f"{mname}:src", "src", dt_s))
                P._restore_bn(model, ckpt_bn)

                e1_res = {"bg_logit_audit": db_audit, "methods": {}}
                for mname, _, _ in e1_jobs:
                    _, mt = futs[(mname, "tgt")].result()
                    _, ms = futs[(mname, "src")].result()
                    dt_pp = round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4)
                    ds_pp = round(ms["primary_ap"] - src_base_ap["primary_ap"], 4)
                    e1_res["methods"][mname] = {
                        "target": mt, "source": ms,
                        "delta_target_pp": dt_pp, "delta_source_pp": ds_pp,
                        "det_stats": det_stats_map[mname],
                    }
                    print(f"      [E1] {mname:25s}: dtgt={dt_pp:+6.2f} dsrc={ds_pp:+6.2f} | det05={det_stats_map[mname]['det_005_per_img']:6.2f} det25={det_stats_map[mname]['det_025_per_img']:6.2f}", flush=True)
                t_out["exp1_logit_cfar"] = e1_res

            # =================================================================
            # EXP 2: Foreground-Background Robust Statistics Ladder + GT Oracle
            # =================================================================
            if 2 in exps:
                print("    [Exp 2] Running foreground/robust BN statistics ladder + GT oracle on model.1.bn...", flush=True)
                P._restore_bn(model, ckpt_bn)
                w_low_t = build_low_clutter_masks(x_tcal, cal_mask)
                w_pred_t = build_pred_soft_fg_masks(model, x_tcal, cal_mask, R, device, batch_size=batch_size)
                w_gt_t, tgt_empty_gt = build_gt_fg_masks(cal_rows, cal_gts, cal_mask, R)
                print(f"      [Exp 2 tgt] n_empty_gt_imgs={tgt_empty_gt}/{len(cal_rows)}, gt_fg_area_frac={float(w_gt_t.mean()):.4f}", flush=True)

                tgt_est_states = {
                    "global_std": tgt_state,
                    "content_only": P._stats_to_state(
                        weighted_or_trimmed_bn_stats(model, x_tcal, device, ["model.1.bn"], spatial_weights=cal_mask.float(), batch_size=batch_size),
                        ["model.1.bn"],
                    ),
                    "robust_trimmed": P._stats_to_state(
                        weighted_or_trimmed_bn_stats(model, x_tcal, device, ["model.1.bn"], spatial_weights=cal_mask.float(), trim_frac=0.05, batch_size=batch_size),
                        ["model.1.bn"],
                    ),
                    "low_clutter_mask": P._stats_to_state(
                        weighted_or_trimmed_bn_stats(model, x_tcal, device, ["model.1.bn"], spatial_weights=w_low_t, batch_size=batch_size),
                        ["model.1.bn"],
                    ),
                    "pred_soft_fg": P._stats_to_state(
                        weighted_or_trimmed_bn_stats(model, x_tcal, device, ["model.1.bn"], spatial_weights=w_pred_t, batch_size=batch_size),
                        ["model.1.bn"],
                    ),
                    "gt_fg_oracle": P._stats_to_state(
                        weighted_or_trimmed_bn_stats(model, x_tcal, device, ["model.1.bn"], spatial_weights=w_gt_t, batch_size=batch_size),
                        ["model.1.bn"],
                    ),
                }

                e2_jobs = []
                # Consistent source-target drift: s_new = s_ckpt + alpha * (s_hat_w(tgt) - s_hat_w(src))
                for est_name in ["global_std", "content_only", "robust_trimmed", "low_clutter_mask", "pred_soft_fg", "gt_fg_oracle"]:
                    drift_m1 = tgt_est_states[est_name]["model.1.bn"] - exp2_src_states[est_name]["model.1.bn"]
                    for alpha in (0.5, 1.0):
                        mname = f"{est_name}_a{int(round(alpha * 100)):03d}"
                        e2_jobs.append((mname, {"model.1.bn": alpha * drift_m1}, float(np.linalg.norm(W_fisher["model.1.bn"] * (alpha * drift_m1)))))
                # Also include raw d_ckpt = s_tgt - s_ckpt at a050 & a100 for exact reference
                for alpha in (0.5, 1.0):
                    e2_jobs.append((f"raw_dckpt_a{int(round(alpha * 100)):03d}", {"model.1.bn": alpha * d_ckpt["model.1.bn"]},
                                    float(np.linalg.norm(W_fisher["model.1.bn"] * (alpha * d_ckpt["model.1.bn"])))))

                futs = {}
                norms = {}
                for mname, bn_d, fn in e2_jobs:
                    P._apply_state_delta(model, ckpt_bn, bn_d)
                    dt_t, _ = predict_dets_with_score_transform(model, tgt_eval_pack, t_id_map, R, nc, device)
                    dt_s, _ = predict_dets_with_score_transform(model, src_eval_pack, src_id_map, R, nc, device)
                    futs[(mname, "tgt")] = coco_pool.submit(P._eval_compact_worker, (f"e2:{mname}:tgt", vkey, dt_t))
                    futs[(mname, "src")] = coco_pool.submit(P._eval_compact_worker, (f"e2:{mname}:src", "src", dt_s))
                    norms[mname] = round(fn, 4)
                P._restore_bn(model, ckpt_bn)

                e2_res = {
                    "src_n_empty_gt_imgs": exp2_src_empty_gt,
                    "tgt_n_empty_gt_imgs": tgt_empty_gt,
                    "gt_fg_area_frac_tgt_calib": round(float(w_gt_t.mean().item()), 4),
                    "methods": {},
                }
                for mname, _, _ in e2_jobs:
                    _, mt = futs[(mname, "tgt")].result()
                    _, ms = futs[(mname, "src")].result()
                    dt_pp = round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4)
                    ds_pp = round(ms["primary_ap"] - src_base_ap["primary_ap"], 4)
                    e2_res["methods"][mname] = {
                        "target": mt, "source": ms,
                        "delta_target_pp": dt_pp, "delta_source_pp": ds_pp,
                        "fisher_norm": norms[mname],
                    }
                    extra = ""
                    if dataset_name == "antmoving":
                        bw = mt["per_class_ap50_95_pct"].get("bear_white")
                        extra = f" | white={bw:.2f}%" if bw is not None else " | white=None"
                    elif dataset_name == "tirod":
                        bk = mt["per_class_ap50_95_pct"].get("bucket")
                        bl = mt["per_class_ap50_95_pct"].get("ball")
                        extra = f" | ball={bl} bucket={bk}"
                    print(f"      [E2] {mname:25s}: dtgt={dt_pp:+6.2f} dsrc={ds_pp:+6.2f} | ||d||_F={norms[mname]:5.2f}{extra}", flush=True)
                t_out["exp2_fg_robust_bn"] = e2_res

            # =================================================================
            # EXP 3: A/B/N Channel-Wise Purity Weighting & Variance Anatomy
            # =================================================================
            if 3 in exps:
                print("    [Exp 3] Running A/B/N channel-wise purity weighting & matched-norm controls...", flush=True)
                # 3a. Channel variance anatomy (correlate target signed log_var_ratio with E_A, E_B, E_N, w_c)
                anatomy = {}
                for ln in OBS_LAYERS:
                    C = ckpt_bn[ln][0].shape[0]
                    lvr_c = d_ckpt[ln][C:]  # log(var_tgt + eps) - log(var_ckpt + eps)
                    z_mu_c = np.abs(d_ckpt[ln][:C]) / np.sqrt(np.maximum(ckpt_bn[ln][1], 1e-6))
                    en3 = exp3_energies[ln]["3ax"]
                    w_bal = channel_purity_weights(en3["E_A"], en3["E_B"], en3["E_N"], beta=1.0, lam=0.5)
                    order_w = np.argsort(w_bal)
                    bot_half = order_w[:C // 2]
                    top_half = order_w[C // 2:]
                    anatomy[ln] = {
                        "lvr_mean": round(float(lvr_c.mean()), 4),
                        "lvr_mean_photo_top50": round(float(lvr_c[top_half].mean()), 4),
                        "lvr_mean_conf_bot50": round(float(lvr_c[bot_half].mean()), 4),
                        "corr_lvr_EA": round(_pearson_corr(lvr_c, en3["E_A"]), 4),
                        "corr_lvr_EB": round(_pearson_corr(lvr_c, en3["E_B"]), 4),
                        "corr_lvr_EN": round(_pearson_corr(lvr_c, en3["E_N"]), 4),
                        "corr_lvr_w": round(_pearson_corr(lvr_c, w_bal), 4),
                        "corr_abs_lvr_EB": round(_pearson_corr(np.abs(lvr_c), en3["E_B"]), 4),
                        "corr_zmu_EA": round(_pearson_corr(z_mu_c, en3["E_A"]), 4),
                        "w_mean": round(float(w_bal.mean()), 4),
                        "w_min": round(float(w_bal.min()), 4),
                        "w_max": round(float(w_bal.max()), 4),
                    }
                print(f"      [E3 anatomy m1] lvr_all={anatomy['model.1.bn']['lvr_mean']:+.3f} "
                      f"(photo_top50={anatomy['model.1.bn']['lvr_mean_photo_top50']:+.3f}, "
                      f"conf_bot50={anatomy['model.1.bn']['lvr_mean_conf_bot50']:+.3f}) | "
                      f"corr(lvr,EA)={anatomy['model.1.bn']['corr_lvr_EA']:+.3f}, "
                      f"corr(lvr,EB)={anatomy['model.1.bn']['corr_lvr_EB']:+.3f}", flush=True)

                e3_jobs = []
                for ax_tag in ("3ax",):
                    for cfg_name, beta, lam in [("b10_l05", 1.0, 0.5), ("b20_l05", 2.0, 0.5)]:
                        w_by_ln = {
                            ln: channel_purity_weights(
                                exp3_energies[ln][ax_tag]["E_A"],
                                exp3_energies[ln][ax_tag]["E_B"],
                                exp3_energies[ln][ax_tag]["E_N"],
                                beta=beta, lam=lam,
                            )
                            for ln in ("model.1.bn", "model.2.cv1.bn")
                        }
                        for scope_name, lns in [("m1", ["model.1.bn"]), ("m1_m2", ["model.1.bn", "model.2.cv1.bn"])]:
                            d_abn = {ln: apply_channel_weights_to_delta(d_ckpt[ln], w_by_ln[ln]) for ln in lns}
                            d_match, alpha_eq = matched_norm_scalar_delta(d_abn, d_ckpt, W_fisher, lns)
                            # Inverted-weight control (1 - w_c), matched to exact same Fisher norm!
                            d_inv_raw = {ln: apply_channel_weights_to_delta(d_ckpt[ln], 1.0 - w_by_ln[ln]) for ln in lns}
                            d_inv, alpha_inv = matched_norm_scalar_delta(d_abn, d_inv_raw, W_fisher, lns)
                            base_lbl = f"abn_{ax_tag}_{cfg_name}_{scope_name}"
                            e3_jobs.append((base_lbl, d_abn, alpha_eq))
                            e3_jobs.append((f"{base_lbl}_match_scalar", d_match, alpha_eq))
                            if cfg_name == "b10_l05":
                                e3_jobs.append((f"{base_lbl}_inv_ctrl", d_inv, alpha_inv))

                futs = {}
                alphas = {}
                for mname, bn_d, a_eq in e3_jobs:
                    P._apply_state_delta(model, ckpt_bn, bn_d)
                    dt_t, _ = predict_dets_with_score_transform(model, tgt_eval_pack, t_id_map, R, nc, device)
                    dt_s, _ = predict_dets_with_score_transform(model, src_eval_pack, src_id_map, R, nc, device)
                    futs[(mname, "tgt")] = coco_pool.submit(P._eval_compact_worker, (f"e3:{mname}:tgt", vkey, dt_t))
                    futs[(mname, "src")] = coco_pool.submit(P._eval_compact_worker, (f"e3:{mname}:src", "src", dt_s))
                    alphas[mname] = round(a_eq, 4)
                P._restore_bn(model, ckpt_bn)

                e3_res = {"b_luma_audit": exp3_b_audit, "channel_variance_anatomy": anatomy, "methods": {}}
                for mname, _, _ in e3_jobs:
                    _, mt = futs[(mname, "tgt")].result()
                    _, ms = futs[(mname, "src")].result()
                    dt_pp = round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4)
                    ds_pp = round(ms["primary_ap"] - src_base_ap["primary_ap"], 4)
                    e3_res["methods"][mname] = {
                        "target": mt, "source": ms,
                        "delta_target_pp": dt_pp, "delta_source_pp": ds_pp,
                        "alpha_eq_fisher": alphas[mname],
                    }
                    print(f"      [E3] {mname:34s}: dtgt={dt_pp:+6.2f} dsrc={ds_pp:+6.2f} | a_eq={alphas[mname]:.3f}", flush=True)
                t_out["exp3_channel_abn"] = e3_res

            target_results[tname] = t_out

    P._restore_bn(model, ckpt_bn)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "domain_tag": domain_tag,
        "dataset": dataset_name,
        "run_dir": run_dir,
        "imgsz": R,
        "exps": sorted(exps),
        "elapsed_sec": round(time.time() - t0, 1),
        "source_base": src_base_ap,
        "targets": target_results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", default="1,2,3", help="Comma-separated experiments to run: 1,2,3")
    ap.add_argument("--domains", default="antmoving,tirod,bdd100k_none,bdd100k_bright")
    ap.add_argument("--n_src_ref", type=int, default=192)
    ap.add_argument("--n_tgt_calib", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--coco_workers", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "bc_gate0_probes", "probes_s42_results.json"))
    args = ap.parse_args()

    exps = {int(x.strip()) for x in args.exps.split(",") if x.strip()}
    domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    # Load existing JSON if present to allow incremental exp/domain accumulation
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            master = json.load(f)
        for k, expected in [
            ("protocol_version", PROTOCOL_VERSION),
            ("seed", args.seed),
            ("n_src_ref", args.n_src_ref),
            ("n_tgt_calib", args.n_tgt_calib),
        ]:
            if master.get(k) != expected:
                raise ValueError(f"Resume mismatch on `{k}`: existing={master.get(k)!r} vs requested={expected!r}")
    else:
        master = {
            "protocol_version": PROTOCOL_VERSION,
            "seed": args.seed,
            "n_src_ref": args.n_src_ref,
            "n_tgt_calib": args.n_tgt_calib,
            "domains": {},
        }

    for dtag in domains:
        if dtag not in DOMAINS_S42:
            raise ValueError(f"Unknown domain: {dtag}")
        res = run_domain_probes(
            dtag, DOMAINS_S42[dtag], exps,
            n_src_ref=args.n_src_ref, n_tgt_calib=args.n_tgt_calib,
            seed=args.seed, device=device,
            batch_size=args.batch_size, coco_workers=args.coco_workers,
        )
        # Merge per-exp into existing domain record if already present
        if dtag in master["domains"]:
            prev = master["domains"][dtag]
            for tname, tdata in res["targets"].items():
                prev.setdefault("targets", {}).setdefault(tname, {}).update(tdata)
            prev["exps"] = sorted(set(prev.get("exps", [])) | exps)
            prev["elapsed_sec"] = round(float(prev.get("elapsed_sec", 0.0)) + float(res["elapsed_sec"]), 1)
        else:
            master["domains"][dtag] = res
        tmp_path = args.out + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(master, f, indent=2)
        os.replace(tmp_path, args.out)
        print(f"  [saved incremental JSON -> {args.out}]", flush=True)


if __name__ == "__main__":
    main()
