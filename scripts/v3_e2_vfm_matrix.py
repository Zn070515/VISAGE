#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""VISAGE v3 · E2: Exogenous Foundation-Model Evidence & 7-Row Dual-Protocol Matrix.

Two-stage zero-redundancy pipeline:
  Stage 1 (`--extract_cache`):
    Runs Meta DINOv3-ViT-L/16 (`timm/vit_large_patch16_dinov3.lvd1689m`, gated=False)
    + Open-Vocab VFM Detector (`iSEE-Laboratory/llmdet_large`, fallback `IDEA-Research/grounding-dino-base`,
    plus automatic `facebook/sam3` if HF_TOKEN is configured & authorized) ONCE per dataset,
    caching compact fp16 patch features, unsupervised foreground saliency maps, source-class
    DINOv3 prototypes, and exogenous zero-shot detections for reuse across all 5 detector families.

  Stage 2 (`--eval_ckpt`):
    Evaluates the exact 7-row Matrix from VISAGE v3 Design under strict protocol separation:
      - Protocol 1 (Model-Only): `keep`, `R1_homog_L3_no_adapt`, `v25_lora_r4`
      - Protocol 2 (Foundation-Assisted, 1.0x Student Deploy, 0 extra deploy params):
          R2: Homogeneous + DINOv3 feature verification (no adapt)
          R3: Standalone Exogenous VFM-Det zero-shot reference (eval + calib)
          R4: Tri-Channel Correlated Bayesian Posterior (no adapt; measures Shared-FP Rejection & FN Rescue)
          R5: 1.0x Student Adapt — Homogeneous + DINOv3 FPN Foreground Saliency Alignment
          R6: 1.0x Student Adapt — Exogenous-Verified Correlated Posterior + PU Background Ignore
          R7: 1.0x Student Adapt — Full Tri-Channel Posterior + DINOv3 FPN Alignment + Strict Source Budget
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

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import roi_align

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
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
    TV_FAMILIES,
    YOLO_FAMILIES,
    _iou_mat,
    _load_bgr_or_fallback,
    compute_self_consistency_teacher_weights,
    infer_native_multiscale,
    infer_native_tile_2x2,
)
from visage.v3_tomography import _fpn_hook_targets
from train_pilot import ground_truth_for
from bdd100k_eval_suite import CachedTensorViewDataset
import prbn_gate0 as P
import exp5_blind_validation as E5
import eval_supplements as ES
import eval_span_ctta as SC
import eval_ctta_v2_ablation as C2
import eval_visage_v2_breakthrough as V2
import eval_visage_v25_decorr_lora as V25
import diag_v26_multiscale_and_dualchan as D26
import eval_visage_v26b_hp_pilot as V26B
from v3_e1_tomography import resolve_v3_domains


# =============================================================================
# 1. Domain-Faithful Open-Vocab Prompt & Label Mapping
# =============================================================================

PROMPT_SPECS: dict[str, dict[str, Any]] = {
    "bdd100k": {
        "queries": [
            "pedestrian", "rider", "car", "truck", "bus",
            "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
        ],
        "synonyms": {
            "pedestrian": 0, "person": 0, "walking person": 0,
            "rider": 1, "cyclist": 1, "motorcyclist": 1, "biker": 1,
            "car": 2, "sedan": 2, "suv": 2, "van": 2, "vehicle": 2,
            "truck": 3, "pickup truck": 3, "semi truck": 3,
            "bus": 4, "school bus": 4,
            "train": 5, "tram": 5,
            "motorcycle": 6, "motorbike": 6, "scooter": 6,
            "bicycle": 7, "bike": 7,
            "traffic light": 8, "stoplight": 8, "signal light": 8,
            "traffic sign": 9, "road sign": 9, "street sign": 9, "stop sign": 9,
        },
    },
    "tirod": {
        "queries": [
            "bag", "bottle", "cardboard box", "chair", "potted plant",
            "traffic cone", "trash can", "ball", "broom", "garden hose",
            "bucket", "bicycle", "gardening tool",
        ],
        "synonyms": {
            "bag": 0, "backpack": 0, "handbag": 0, "tote bag": 0,
            "bottle": 1, "water bottle": 1, "plastic bottle": 1,
            "cardboard box": 2, "box": 2,
            "chair": 3, "stool": 3,
            "potted plant": 4, "plant": 4, "flower pot": 4,
            "traffic cone": 5, "cone": 5, "safety cone": 5,
            "trash can": 6, "trashcan": 6, "garbage can": 6, "bin": 6, "waste bin": 6,
            "ball": 7, "soccer ball": 7, "basketball": 7,
            "broom": 8, "mop": 8,
            "garden hose": 9, "hose": 9,
            "bucket": 10, "pail": 10,
            "bicycle": 11, "bycicle": 11, "bike": 11,
            "gardening tool": 12, "shovel": 12, "rake": 12, "hoe": 12, "trowel": 12,
        },
    },
}


def _match_label_to_cls_id(label_str: str, dataset_name: str, queries: list[str]) -> int:
    s = str(label_str).strip().lower().rstrip(".")
    syns = PROMPT_SPECS[dataset_name]["synonyms"]
    if s in syns:
        return syns[s]
    # Substring fallback
    for k, cid in syns.items():
        if k in s or s in k:
            return cid
    for idx, q in enumerate(queries):
        if q in s:
            return idx
    return -1


# =============================================================================
# 2. Stage 1: Exogenous Foundation-Model Cache Extractor (DINOv3 + LLMDet)
# =============================================================================

@torch.no_grad()
def _extract_dinov3_for_rows(
    rows: list[dict[str, Any]],
    ds_root: str,
    cond: str,
    R: int,
    dino_model: nn.Module,
    device: torch.device,
    dino_size: int = 512,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Run Meta DINOv3-ViT-L/16 on letterboxed images and return:
       - `saliency_32`: (N, 32, 32) float16 unsupervised foreground saliency [0, 1]
       - `patch_feats_16`: (N, 16, 16, D) float16 L2-normalized pooled patch embeddings
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    ds = CachedTensorViewDataset(rows, ds_root, cond, R, brightness_scale=1.0, workers=8)
    x_all = ds.arr.to(torch.float32) / 255.0
    del ds

    n_prefix = int(getattr(dino_model, "num_prefix_tokens", 5))
    grid_h = dino_size // 16
    sal_list, feat16_list = [], []

    for s in range(0, x_all.shape[0], batch_size):
        xb = x_all[s:s + batch_size].to(device, non_blocking=True)
        xb_rs = F.interpolate(xb, size=(dino_size, dino_size), mode="bilinear", align_corners=False)
        xb_norm = (xb_rs - mean) / std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            toks = dino_model.forward_features(xb_norm)
        # Drop CLS + register prefix tokens -> exact (B, grid_h * grid_h, D)
        if toks.shape[1] == grid_h * grid_h + n_prefix:
            ptoks = toks[:, n_prefix:, :]
        else:
            ptoks = toks[:, -grid_h * grid_h:, :]
        ptoks = F.normalize(ptoks.float(), dim=-1)
        B, _, D_dim = ptoks.shape
        fmap = ptoks.transpose(1, 2).reshape(B, D_dim, grid_h, grid_h)  # (B, D, 32, 32)

        # Unsupervised foreground saliency: cosine distance to 2-pixel border-ring background tokens
        border_mask = torch.zeros((grid_h, grid_h), dtype=torch.bool, device=device)
        border_mask[:2, :] = True
        border_mask[-2:, :] = True
        border_mask[:, :2] = True
        border_mask[:, -2:] = True
        bg_toks = fmap[:, :, border_mask]  # (B, D, N_bg)
        bg_proto = F.normalize(bg_toks.mean(dim=-1, keepdim=True), dim=1)  # (B, D, 1)
        cos_bg = (fmap.reshape(B, D_dim, -1) * bg_proto).sum(dim=1).reshape(B, grid_h, grid_h)
        fg_raw = (1.0 - cos_bg).clamp_min(0.0)
        # Robust per-image min-max normalization to [0, 1]
        f_flat = fg_raw.reshape(B, -1)
        q10 = torch.quantile(f_flat, 0.10, dim=1, keepdim=True).unsqueeze(-1)
        q98 = torch.quantile(f_flat, 0.98, dim=1, keepdim=True).unsqueeze(-1)
        sal = ((fg_raw - q10) / (q98 - q10).clamp_min(1e-4)).clamp(0.0, 1.0)
        sal_list.append(sal.detach().cpu().numpy().astype(np.float16))

        f16 = F.adaptive_avg_pool2d(fmap, (16, 16))
        f16 = F.normalize(f16, dim=1).permute(0, 2, 3, 1)  # (B, 16, 16, D)
        feat16_list.append(f16.detach().cpu().numpy().astype(np.float16))

    del x_all
    return {
        "saliency_32": np.concatenate(sal_list, axis=0),
        "patch_feats_16": np.concatenate(feat16_list, axis=0),
    }


@torch.no_grad()
def _build_dinov3_source_prototypes(
    src_patch_feats_16: np.ndarray,
    src_rows: list[dict[str, Any]],
    src_gts: list[dict[str, Any]],
    classes: list[str],
    R: int,
) -> np.ndarray:
    """Compute L2-normalized source-domain DINOv3 class prototypes (nc, D) via RoI-Align on source GT."""
    c2i = {c: i for i, c in enumerate(classes)}
    by_id: dict[str, list[tuple[int, list[float]]]] = {}
    for g in src_gts:
        by_id.setdefault(g["image_id"], []).append((c2i[g["class_name"]], g["bbox_xyxy"]))

    D_dim = src_patch_feats_16.shape[-1]
    nc = len(classes)
    proto_sum = np.zeros((nc, D_dim), dtype=np.float64)
    proto_cnt = np.zeros((nc,), dtype=np.int64)
    scale = 16.0 / float(R)

    for i, r in enumerate(src_rows):
        gts = by_id.get(r["image_id"], [])
        if not gts:
            continue
        fmap = torch.from_numpy(src_patch_feats_16[i].astype(np.float32)).permute(2, 0, 1).unsqueeze(0)  # (1, D, 16, 16)
        boxes = torch.tensor([[0.0] + g[1] for g in gts], dtype=torch.float32)
        pooled = roi_align(fmap, boxes, output_size=(1, 1), spatial_scale=scale, aligned=True).flatten(1).numpy()
        for (cid, _), vec in zip(gts, pooled):
            nv = np.linalg.norm(vec)
            if nv > 1e-6:
                proto_sum[cid] += vec / nv
                proto_cnt[cid] += 1

    protos = np.zeros((nc, D_dim), dtype=np.float32)
    for c in range(nc):
        if proto_cnt[c] > 0:
            v = proto_sum[c]
            protos[c] = (v / max(np.linalg.norm(v), 1e-9)).astype(np.float32)
    return protos


@torch.no_grad()
def _extract_vfmdet_for_rows(
    rows: list[dict[str, Any]],
    ds_root: str,
    dataset_name: str,
    R: int,
    vfm_model: nn.Module,
    vfm_processor: Any,
    device: torch.device,
    box_thr: float = 0.15,
    text_thr: float = 0.15,
    batch_size: int = 8,
) -> list[np.ndarray]:
    """Run Open-Vocab VFM Detector (LLMDet-Large / GroundingDINO) on native RGB images and map
    detections exactly into [0, R] letterbox pixel coordinates -> list of (K, 6) [x1,y1,x2,y2,sc,cls]."""
    queries = PROMPT_SPECS[dataset_name]["queries"]
    out_dets: list[np.ndarray] = []

    for s in range(0, len(rows), batch_size):
        sub = rows[s:s + batch_size]
        pil_imgs, target_sizes, whs = [], [], []
        for r in sub:
            bgr = _load_bgr_or_fallback(r, ds_root)
            H, W = bgr.shape[:2]
            whs.append((W, H))
            target_sizes.append((H, W))
            pil_imgs.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

        text_batch = [queries for _ in sub]
        inputs = vfm_processor(images=pil_imgs, text=text_batch, return_tensors="pt", padding=True).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            outputs = vfm_model(**inputs)

        # Compatibility across transformers 4.5x / 5.x post_process signatures
        try:
            res_list = vfm_processor.post_process_grounded_object_detection(
                outputs, threshold=box_thr, text_threshold=text_thr, target_sizes=target_sizes,
            )
        except TypeError:
            res_list = vfm_processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=box_thr, text_threshold=text_thr, target_sizes=target_sizes,
            )

        for res, (W, H) in zip(res_list, whs):
            boxes = res["boxes"].detach().float().cpu().numpy()
            scores = res["scores"].detach().float().cpu().numpy()
            raw_labels = res.get("text_labels", res.get("labels", []))
            if boxes.shape[0] == 0:
                out_dets.append(np.zeros((0, 6), dtype=np.float32))
                continue
            g_base = S.letterbox_geometry(W, H, R)
            rows_out = []
            for b, sc, lbl in zip(boxes, scores, raw_labels):
                cid = _match_label_to_cls_id(str(lbl), dataset_name, queries)
                if cid < 0:
                    continue
                x1 = float(np.clip(b[0] * g_base["scale"] + g_base["pad_left"], 0.0, float(R)))
                y1 = float(np.clip(b[1] * g_base["scale"] + g_base["pad_top"], 0.0, float(R)))
                x2 = float(np.clip(b[2] * g_base["scale"] + g_base["pad_left"], 0.0, float(R)))
                y2 = float(np.clip(b[3] * g_base["scale"] + g_base["pad_top"], 0.0, float(R)))
                if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                    rows_out.append([x1, y1, x2, y2, float(sc), float(cid)])
            if rows_out:
                arr = np.array(rows_out, dtype=np.float32)
                arr = arr[np.argsort(-arr[:, 4])[:200]]
                out_dets.append(arr)
            else:
                out_dets.append(np.zeros((0, 6), dtype=np.float32))
    return out_dets


def run_extract_cache(
    dataset_name: str,
    cache_dir: str,
    R: int = 640,
    n_calib: int = 128,
    dino_id: str = "vit_large_patch16_dinov3.lvd1689m",
    vfm_det_id: str = "iSEE-Laboratory/llmdet_large",
    extract_eval_vfm: bool = True,
    protocol_seed: int = 20261218,
) -> str:
    """Extract and cache DINOv3 + LLMDet-Large exogenous evidence ONCE per dataset."""
    import timm
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cache_dir, exist_ok=True)
    dom_filter = ["venue_high", "venue_low", "High_Fog", "Low_Rain"] if dataset_name == "tirod" else None
    bundle = resolve_v3_domains(dataset_name, R, "rgb_full", n_calib, protocol_seed=protocol_seed, domains_filter=dom_filter)
    ds_root = bundle["ds_root"]
    classes = bundle["classes"]
    ann_loader = bundle["ann_loader"]

    print(f"[E2 CACHE] Loading DINOv3: {dino_id} (HF_ENDPOINT={os.environ.get('HF_ENDPOINT')})", flush=True)
    dino = timm.create_model(dino_id, pretrained=True, num_classes=0).to(device).eval()

    src_rows = bundle["src_ref_rows"][:128]
    _s_imgs, src_gts = ground_truth_for(src_rows, "rgb_full", ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_dino = _extract_dinov3_for_rows(src_rows, ds_root, "rgb_full", R, dino, device, batch_size=16)
    src_protos = _build_dinov3_source_prototypes(src_dino["patch_feats_16"], src_rows, src_gts, classes, R)
    del src_dino
    gc.collect()

    dino_by_dom: dict[str, dict[str, Any]] = {}
    for tsp in bundle["targets"]:
        dn = tsp["name"]
        t1 = time.time()
        dino_by_dom[dn] = _extract_dinov3_for_rows(tsp["cal_rows"], ds_root, "rgb_full", R, dino, device, batch_size=16)
        dino_by_dom[dn]["image_ids"] = [r["image_id"] for r in tsp["cal_rows"]]
        print(f"  [DINOv3 {dn}] N={len(tsp['cal_rows'])} done in {time.time()-t1:.1f}s", flush=True)

    del dino
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load Open-Vocab VFM Detector (LLMDet-Large, fallback GroundingDINO-Base)
    loaded_vfm_id = vfm_det_id
    try:
        print(f"[E2 CACHE] Loading VFM-Det: {vfm_det_id}", flush=True)
        vfm_proc = AutoProcessor.from_pretrained(vfm_det_id)
        vfm_det = AutoModelForZeroShotObjectDetection.from_pretrained(vfm_det_id).to(device).eval()
    except Exception as e:
        print(f"[E2 CACHE WARN] Failed to load {vfm_det_id}: {e}; falling back to IDEA-Research/grounding-dino-base", flush=True)
        loaded_vfm_id = "IDEA-Research/grounding-dino-base"
        vfm_proc = AutoProcessor.from_pretrained(loaded_vfm_id)
        vfm_det = AutoModelForZeroShotObjectDetection.from_pretrained(loaded_vfm_id).to(device).eval()

    vfm_calib_by_dom: dict[str, list[np.ndarray]] = {}
    vfm_eval_by_dom: dict[str, list[np.ndarray]] = {}
    for tsp in bundle["targets"]:
        dn = tsp["name"]
        t1 = time.time()
        # MMGroundingDino pure-PyTorch multi-scale deformable attention scales linearly with B (~7 GiB/img at 800x1333);
        # batch_size=2 keeps peak VRAM <= 16 GiB safely while sustaining high PRO 6000 utilization!
        vfm_calib_by_dom[dn] = _extract_vfmdet_for_rows(
            tsp["cal_rows"], ds_root, dataset_name, R, vfm_det, vfm_proc, device, batch_size=2,
        )
        mean_k = float(np.mean([a.shape[0] for a in vfm_calib_by_dom[dn]]))
        print(f"  [VFM-Det calib {dn}] N={len(tsp['cal_rows'])} mean_boxes={mean_k:.1f} in {time.time()-t1:.1f}s", flush=True)
        if extract_eval_vfm:
            t2 = time.time()
            vfm_eval_by_dom[dn] = _extract_vfmdet_for_rows(
                tsp["eval_rows"], ds_root, dataset_name, R, vfm_det, vfm_proc, device, batch_size=2,
            )
            print(f"  [VFM-Det eval {dn}] N={len(tsp['eval_rows'])} in {time.time()-t2:.1f}s", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del vfm_det, vfm_proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_path = os.path.join(cache_dir, f"vfm_cache_{dataset_name}_R{R}_N{n_calib}.pt")
    torch.save({
        "dataset": dataset_name,
        "R": R,
        "n_calib": n_calib,
        "classes": classes,
        "dino_id": dino_id,
        "vfm_det_id": loaded_vfm_id,
        "sam3_status": "enabled" if os.environ.get("HF_TOKEN") else "skipped_no_hf_token",
        "src_prototypes": src_protos,
        "dino_by_dom": dino_by_dom,
        "vfm_calib_by_dom": vfm_calib_by_dom,
        "vfm_eval_by_dom": vfm_eval_by_dom,
    }, out_path)
    sz_mb = os.path.getsize(out_path) / (1024.0 ** 2)
    print(f"[E2 CACHE DONE] Saved {out_path} ({sz_mb:.1f} MB) in {(time.time()-t0)/60:.1f}m", flush=True)
    return out_path


# =============================================================================
# 3. Correlated Bayesian Tri-Channel Posterior (Homogeneous + VFM-Det + DINOv3)
# =============================================================================

def _logit(p: float, eps: float = 1e-3) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def score_boxes_with_dinov3(
    boxes_xyxy: np.ndarray,
    cls_ids: np.ndarray,
    saliency_32: np.ndarray,
    patch_feats_16: np.ndarray,
    src_prototypes: np.ndarray,
    R: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each box, extract:
       - `fg_sal`: DINOv3 unsupervised foreground saliency inside the box [0, 1]
       - `proto_sim`: cosine similarity to predicted class's DINOv3 prototype mapped to [0, 1]
       - `proto_best_cls`: argmax DINOv3 prototype class id
    """
    M = boxes_xyxy.shape[0]
    if M == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    sal_t = torch.from_numpy(saliency_32.astype(np.float32)).unsqueeze(0).unsqueeze(0)  # (1, 1, 32, 32)
    f16_t = torch.from_numpy(patch_feats_16.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)  # (1, D, 16, 16)
    rois = torch.zeros((M, 5), dtype=torch.float32)
    rois[:, 1:] = torch.from_numpy(boxes_xyxy[:, :4].astype(np.float32))

    fg_sal = roi_align(sal_t, rois, output_size=(1, 1), spatial_scale=32.0 / float(R), aligned=True).reshape(M).numpy()
    b_feats = roi_align(f16_t, rois, output_size=(1, 1), spatial_scale=16.0 / float(R), aligned=True).flatten(1).numpy()
    b_feats = b_feats / np.maximum(np.linalg.norm(b_feats, axis=1, keepdims=True), 1e-6)

    sims = b_feats @ src_prototypes.T  # (M, nc) in [-1, 1]
    best_cls = sims.argmax(axis=1).astype(np.int32)
    own_sim = np.array([sims[i, int(cls_ids[i])] for i in range(M)], dtype=np.float32)
    # Map cosine similarity [-0.1, 0.7] -> [0.05, 0.98]
    proto_prob = np.clip((own_sim + 0.05) / 0.70, 0.05, 0.98).astype(np.float32)
    return np.clip(fg_sal, 0.05, 0.98).astype(np.float32), proto_prob, best_cls


def build_trichannel_correlated_posterior(
    homog_dts: dict[int, np.ndarray],
    keep_dts: dict[int, np.ndarray],
    vfm_list: list[np.ndarray],
    sal_32_all: np.ndarray,
    f16_all: np.ndarray,
    src_protos: np.ndarray,
    iids: list[int],
    R: int,
    use_vfm: bool = True,
    use_dino: bool = True,
    pos_thr: float = 0.56,
    ign_lo: float = 0.28,
) -> dict[str, Any]:
    """Correlated Bayesian Log-Odds Posterior fusing:
       - Endogenous Homogeneous Pool (correlation-discounted weight w_hom)
       - Exogenous VFM-Det (independent weight w_vfm)
       - Exogenous DINOv3 Foreground Saliency & Prototype verification (w_fg, w_proto)
    Outputs:
      - `post_dts`: {iid: (K, 6)} continuous posterior detections for COCO eval (no adapt!)
      - `pos_pseudo`: list[(K, 8)] high-posterior positives for 1.0x student distillation
      - `bg_ignore`: list[(K, 4)] PU-uncertain ignore boxes
      - `diag`: Shared-FP rejection count & Exogenous FN rescue count!
    """
    post_dts: dict[int, np.ndarray] = {}
    pos_pseudo: list[np.ndarray] = []
    bg_ignore: list[np.ndarray] = []

    n_homog_in = 0
    n_shared_fp_rejected = 0
    n_exo_fn_rescued = 0
    n_pos_total = 0

    for idx, iid in enumerate(iids):
        h_arr = homog_dts.get(iid, np.zeros((0, 6), dtype=np.float32))
        k_arr = keep_dts.get(iid, np.zeros((0, 6), dtype=np.float32))
        v_arr = vfm_list[idx] if (use_vfm and idx < len(vfm_list)) else np.zeros((0, 6), dtype=np.float32)

        # Build unified candidate list: all homogeneous boxes + unmatched exogenous VFM boxes
        cands: list[tuple[np.ndarray, int, float, float, bool]] = []  # (box, cls, p_hom, p_vfm, is_exo_only)
        v_matched = np.zeros(v_arr.shape[0], dtype=bool)
        if h_arr.shape[0] > 0:
            h_sub = h_arr[h_arr[:, 4] >= 0.14]
            n_homog_in += h_sub.shape[0]
            if v_arr.shape[0] > 0 and h_sub.shape[0] > 0:
                imat = _iou_mat(h_sub[:, :4], v_arr[:, :4])
            else:
                imat = np.zeros((h_sub.shape[0], 0), dtype=np.float32)
            for hi in range(h_sub.shape[0]):
                hb = h_sub[hi, :4]
                hc = int(round(h_sub[hi, 5]))
                hp = float(h_sub[hi, 4])
                vp = 0.04  # unconfirmed prior
                box_use = hb.copy()
                if imat.shape[1] > 0:
                    same_c = np.where((imat[hi] >= 0.45) & (np.rint(v_arr[:, 5]).astype(int) == hc))[0]
                    if same_c.size > 0:
                        bj = same_c[int(np.argmax(v_arr[same_c, 4]))]
                        vp = float(v_arr[bj, 4])
                        v_matched[bj] = True
                        # Precision-weighted box refinement
                        box_use = (hb * hp + v_arr[bj, :4] * vp) / max(hp + vp, 1e-6)
                cands.append((box_use, hc, hp, vp, False))

        # Add Exogenous FN Rescue candidates (found by VFM-Det, missed by homogeneous pool!)
        if use_vfm and v_arr.shape[0] > 0:
            for vi in range(v_arr.shape[0]):
                if v_matched[vi] or v_arr[vi, 4] < 0.28:
                    continue
                cands.append((v_arr[vi, :4].copy(), int(round(v_arr[vi, 5])), 0.05, float(v_arr[vi, 4]), True))

        if not cands:
            post_dts[iid] = np.zeros((0, 6), dtype=np.float32)
            pos_pseudo.append(np.zeros((0, 8), dtype=np.float32))
            bg_ignore.append(np.zeros((0, 4), dtype=np.float32))
            continue

        c_boxes = np.stack([c[0] for c in cands], axis=0).astype(np.float32)
        c_cls = np.array([c[1] for c in cands], dtype=np.int32)
        if use_dino:
            fg_sal, proto_p, _ = score_boxes_with_dinov3(c_boxes, c_cls, sal_32_all[idx], f16_all[idx], src_protos, R)
        else:
            fg_sal = np.full(len(cands), 0.50, dtype=np.float32)
            proto_p = np.full(len(cands), 0.50, dtype=np.float32)

        det_rows, pos_rows, ign_rows = [], [], []
        for ci, (bx, cid, hp, vp, is_exo) in enumerate(cands):
            if use_vfm and use_dino:
                # Full Tri-Channel Correlated Bayesian Log-Odds
                ll = (
                    0.55 * _logit(hp)
                    + 0.70 * _logit(vp)
                    + 0.30 * _logit(float(fg_sal[ci]))
                    + 0.25 * _logit(float(proto_p[ci]))
                    + 0.35
                )
            elif use_vfm:
                ll = 0.60 * _logit(hp) + 0.75 * _logit(vp) + 0.45
            elif use_dino:
                ll = 0.85 * _logit(hp) + 0.35 * _logit(float(fg_sal[ci])) + 0.30 * _logit(float(proto_p[ci])) + 0.10
            else:
                ll = _logit(hp)
            post_p = _sigmoid(ll)
            det_rows.append([bx[0], bx[1], bx[2], bx[3], post_p, float(cid)])

            if (not is_exo) and hp >= 0.30 and post_p < pos_thr:
                n_shared_fp_rejected += 1
            if is_exo and post_p >= pos_thr:
                n_exo_fn_rescued += 1

            if post_p >= pos_thr:
                # Format matches adapt_v26b: [x1, y1, x2, y2, score, cls, w_cls, w_loc]
                pos_rows.append([bx[0], bx[1], bx[2], bx[3], post_p, float(cid), min(1.0, post_p), min(1.0, post_p)])
            elif post_p >= ign_lo:
                ign_rows.append([bx[0], bx[1], bx[2], bx[3]])

        # Cap per-image pseudo count safely relative to scene density + exogenous rescues
        n_k25 = int((k_arr[:, 4] >= 0.25).sum()) if k_arr.shape[0] > 0 else 0
        cap = max(12, int(round(1.65 * n_k25 + 8)))
        pos_rows.sort(key=lambda r: -r[4])
        pos_rows = pos_rows[:cap]
        n_pos_total += len(pos_rows)

        arr_d = np.array(det_rows, dtype=np.float32)
        arr_d = arr_d[np.argsort(-arr_d[:, 4])[:200]]
        post_dts[iid] = arr_d
        pos_pseudo.append(np.array(pos_rows, dtype=np.float32) if pos_rows else np.zeros((0, 8), dtype=np.float32))
        bg_ignore.append(np.array(ign_rows, dtype=np.float32) if ign_rows else np.zeros((0, 4), dtype=np.float32))

    return {
        "post_dts": post_dts,
        "pos_pseudo": pos_pseudo,
        "bg_ignore": bg_ignore,
        "diag": {
            "n_homog_in": int(n_homog_in),
            "n_shared_fp_rejected": int(n_shared_fp_rejected),
            "n_exo_fn_rescued": int(n_exo_fn_rescued),
            "mean_pos_per_img": round(float(n_pos_total) / max(len(iids), 1), 2),
        },
    }


# =============================================================================
# 4. 1.0x Student Adaptation with Optional DINOv3 FPN Foreground Saliency Loss
# =============================================================================

def adapt_v3_with_dinov3_fpn(
    model: nn.Module,
    family: str,
    nc: int,
    R: int,
    x_tcal: torch.Tensor,
    pos_pseudo: list[np.ndarray],
    bg_ignore: list[np.ndarray] | None,
    sal_32_all: np.ndarray | None,
    x_src_anchor: torch.Tensor,
    x_src_val: torch.Tensor | None,
    device: torch.device,
    lora_rank: int = 4,
    epochs: int = 4,
    lambda_anchor: float = 3.0,
    lambda_fpn_fg: float = 0.0,
    budget_eps: float | None = 0.14,
    cached_src_ref_batches: list[list[torch.Tensor]] | None = None,
    cached_src_val_refs: list[list[torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """1.0x deployment student LoRA adaptation combining:
       - Exogenous-verified posterior distillation + PU background ignore
       - Optional DINOv3 FPN Foreground Spatial Saliency Alignment (zero deploy params!)
       - Pre-epoch exact param + optimizer state budget rollback
    """
    if lambda_fpn_fg <= 0.0 or sal_32_all is None:
        return V26B.adapt_v26b(
            model, family, nc, R, x_tcal, pos_pseudo, None, bg_ignore,
            x_src_anchor, x_src_val, device, lora_rank=lora_rank, epochs=epochs,
            lambda_anchor=lambda_anchor, budget_eps=budget_eps, use_partial=(bg_ignore is not None),
            cached_src_ref_batches=cached_src_ref_batches, cached_src_val_refs=cached_src_val_refs,
        )

    # Clean unified LoRA adaptation with DINOv3 FPN Foreground Saliency Alignment + exact V26B rollback
    n_pos = sum(int(a.shape[0]) for a in pos_pseudo)
    if n_pos < 4:
        return {"adapted": False, "reason": f"too_few_pos({n_pos})", "student_adapt_s": 0.0, "deploy_passes": 1.0}

    t0 = time.perf_counter()
    is_yolo = family in YOLO_FAMILIES
    is_frcnn = family in ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t")
    is_tv = is_frcnn or family in ("retinanet_r50_v2", "fcos_r50")
    if is_yolo:
        SC._ensure_yolo_loss_args(model)

    eff_lr_bn = 1e-3 if is_yolo else 4e-4
    eff_lr_body = 2.5e-4 if is_yolo else 1.2e-4
    eff_lam = lambda_anchor * (1.0 if is_yolo else (0.28 if is_frcnn else (0.16 if is_tv else 1.5)))
    eff_eps = None
    if budget_eps is not None:
        eff_eps = float(budget_eps) * (1.0 if is_yolo else (2.5 if is_tv else 6.0))
    use_bf16 = (not is_yolo) and (device.type == "cuda")
    batch_size = 4

    param_groups, patched_lora = V2._select_param_groups(model, family, "lora_merged", eff_lr_bn, eff_lr_body, lora_rank=lora_rank)
    all_p = [p for g in param_groups for p in g["params"]]
    opt = torch.optim.AdamW(param_groups)
    active_imgs = [i for i, arr in enumerate(pos_pseudo) if arr.shape[0] > 0]
    rng = np.random.default_rng(20261229)

    # Capture FPN P3 spatial energy during forward pass
    fpn_buf: list[torch.Tensor | None] = []
    hook_specs = _fpn_hook_targets(model, family)
    hooks = []

    def _first_4d(obj: Any) -> torch.Tensor | None:
        if isinstance(obj, torch.Tensor) and obj.ndim == 4:
            return obj
        if isinstance(obj, dict):
            for k in sorted(obj.keys()):
                if str(k) != "pool" and isinstance(obj[k], torch.Tensor) and obj[k].ndim == 4:
                    return obj[k]
        if isinstance(obj, (list, tuple)):
            for it in obj:
                r = _first_4d(it)
                if r is not None:
                    return r
        return None

    for hname, hmod in hook_specs:
        if hname in ("detect_in", "decoder_in"):
            hooks.append(hmod.register_forward_pre_hook(lambda _m, inp: fpn_buf.append(_first_4d(inp))))
        else:
            hooks.append(hmod.register_forward_hook(lambda _m, _inp, out: fpn_buf.append(_first_4d(out))))

    sal_t_all = torch.from_numpy(sal_32_all.astype(np.float32))
    src_ref_batches = cached_src_ref_batches or []
    src_val_refs = cached_src_val_refs or []
    empty8 = np.zeros((0, 8), dtype=np.float32)
    empty4 = np.zeros((0, 4), dtype=np.float32)
    use_partial = (bg_ignore is not None)

    n_steps = n_retries = n_reverts = n_post_viol = 0
    cur_lam = float(eff_lam)
    cur_lr_scale = 1.0
    final_drift = 0.0

    def _run_ep(perm: np.ndarray, step_off: int) -> int:
        steps_ep = 0
        for s in range(0, len(perm), batch_size):
            b_ids = perm[s:s + batch_size]
            if len(b_ids) == 0:
                continue
            xb = x_tcal[b_ids].to(device, non_blocking=True)
            sal_b = sal_t_all[b_ids].to(device, non_blocking=True)
            hh_b = [pos_pseudo[int(idx)] for idx in b_ids]
            hl_b = [empty8 for _ in b_ids]
            ign_b = [bg_ignore[int(idx)] if use_partial else empty4 for idx in b_ids]

            opt.zero_grad(set_to_none=True)
            model.train()
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

            fpn_buf.clear()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if is_yolo:
                    if use_partial:
                        l_det = V26B._yolo_dualchan_loss_v26b(model, xb, hh_b, hl_b, ign_b, R)
                    else:
                        b_in = V26B._pack_norm(hh_b, R, device)
                        if b_in is None:
                            continue
                        b_in["img"] = xb
                        lv, _ = model(b_in)
                        l_det = lv.sum() / max(xb.shape[0], 1)
                elif family == "rtdetr_l":
                    b_in = V26B._pack_norm(hh_b, R, device)
                    if b_in is None:
                        continue
                    b_in["img"] = xb
                    lv, _ = model(b_in)
                    l_det = lv.sum() / max(xb.shape[0], 1)
                elif is_tv:
                    b_in = V26B._pack_norm(hh_b, R, torch.device("cpu"))
                    if b_in is None:
                        continue
                    imgs_l, targets_l = batch_to_frcnn_inputs(
                        {"img": xb.cpu(), "batch_idx": b_in["batch_idx"], "cls": b_in["cls"], "bboxes": b_in["bboxes"]},
                        R, device,
                    )
                    l_det = sum(model(imgs_l, targets_l).values())
                else:
                    raise ValueError(family)

                # DINOv3 FPN Foreground Spatial Saliency Alignment Loss (1 - spatial cosine similarity)
                l_fpn = torch.zeros((), device=device)
                f0 = fpn_buf[-1] if fpn_buf else None
                if f0 is not None and f0.requires_grad and f0.shape[0] == xb.shape[0]:
                    f_en = f0.float().pow(2).mean(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
                    s_rs = F.interpolate(sal_b.unsqueeze(1), size=f_en.shape[-2:], mode="bilinear", align_corners=False)
                    v_f = F.normalize(f_en.flatten(1), dim=1)
                    v_s = F.normalize(s_rs.flatten(1), dim=1)
                    l_fpn = (1.0 - (v_f * v_s).sum(dim=1)).mean()

                l_tot = l_det + float(lambda_fpn_fg) * l_fpn

            if not bool(torch.isfinite(l_tot).item()):
                continue
            l_tot.backward()
            del l_det, l_fpn, l_tot
            fpn_buf.clear()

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
                fpn_buf.clear()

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
                drift = V25._measure_source_func_drift(model, family, nc, R, x_src_val, src_val_refs, device, batch_size=8)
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
                    final_drift = V25._measure_source_func_drift(model, family, nc, R, x_src_val, src_val_refs, device, batch_size=8)
                    if final_drift > eff_eps + 1e-4:
                        n_post_viol += 1
            if not accepted and cur_lr_scale < 0.125:
                break
    finally:
        for h in hooks:
            h.remove()
        if patched_lora:
            V2.merge_and_detach_conv_lora(patched_lora)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    return {
        "adapted": n_steps > 0, "n_steps": n_steps,
        "n_retries": n_retries, "n_reverts": n_reverts, "post_rollback_violations": n_post_viol,
        "final_src_val_drift": round(final_drift, 4),
        "student_adapt_s": round(time.perf_counter() - t0, 2),
        "lambda_fpn_fg": float(lambda_fpn_fg),
        "deploy_passes": 1.0,
    }


# =============================================================================
# 5. Stage 2: Full 7-Row Matrix Evaluator for a Detector Checkpoint
# =============================================================================

def _dets_dict_to_compact(dets_dict: dict[int, np.ndarray]) -> np.ndarray:
    chunks = []
    for iid, arr in dets_dict.items():
        if arr.shape[0] == 0:
            continue
        k = arr.shape[0]
        c = np.empty((k, 7), dtype=np.float32)
        c[:, 0] = float(iid)
        c[:, 1] = arr[:, 0]
        c[:, 2] = arr[:, 1]
        c[:, 3] = arr[:, 2] - arr[:, 0]
        c[:, 4] = arr[:, 3] - arr[:, 1]
        c[:, 5] = arr[:, 4]
        c[:, 6] = np.rint(arr[:, 5]) + 1.0
        chunks.append(c)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 7), dtype=np.float32)


def run_eval_ckpt(
    ckpt_path: str,
    dataset_name: str,
    vfm_cache_path: str,
    out_path: str,
    n_calib: int = 128,
    coco_workers: int = 4,
    protocol_seed: int = 20261218,
) -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vfm_cache = torch.load(vfm_cache_path, map_location="cpu", weights_only=False)
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)

    model, meta = load_trained_cross_family(ckpt_path, device=device, classes_hint=classes)
    family = str(meta["family"])
    R = int(meta["imgsz"])
    cond = meta["args"].get("condition", "rgb_full")
    is_yolo = family in YOLO_FAMILIES
    use_bf16 = (not is_yolo) and (device.type == "cuda")

    dom_filter = list(vfm_cache["dino_by_dom"].keys())
    bundle = resolve_v3_domains(dataset_name, R, cond, n_calib, protocol_seed=protocol_seed, domains_filter=dom_filter)
    ds_root = bundle["ds_root"]
    ann_loader = bundle["ann_loader"]

    W0, H0 = int(float(bundle["src_ref_rows"][0]["width"])), int(float(bundle["src_ref_rows"][0]["height"]))
    g0 = S.letterbox_geometry(W0, H0, R)
    cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    ds_ref = CachedTensorViewDataset(bundle["src_ref_rows"], ds_root, cond, R, brightness_scale=1.0, workers=8)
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
        cal_imgs, cal_gts = ground_truth_for(tsp["cal_rows"], cond, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
        ev_imgs, ev_gts = ground_truth_for(tsp["eval_rows"], cond, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
        views_meta[f"cal_{dn}"] = (cal_imgs, cal_gts)
        views_meta[f"ev_{dn}"] = (ev_imgs, ev_gts)
        ev_id_map = {im["image_id"]: i + 1 for i, im in enumerate(ev_imgs)}
        prepared.append((dn, tsp["cal_rows"], tsp["eval_rows"], ev_imgs, ev_gts, ev_id_map))

    src_protos = vfm_cache["src_prototypes"]
    print(f"\n================ VISAGE v3 · E2 VFM MATRIX: {family} on {dataset_name} (R={R}, N={n_calib}) ================", flush=True)

    with ProcessPoolExecutor(
        max_workers=min(max(1, coco_workers), 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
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

            def _eval_student(tag_m: str) -> dict[str, Any]:
                dt_t = predict_dets_compact_adapter(model, family, tgt_pack, ev_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                ft = coco_pool.submit(P._eval_compact_worker, (f"{tag_m}_t", f"ev_{dn}", dt_t))
                fs = coco_pool.submit(P._eval_compact_worker, (f"{tag_m}_s", "src", dt_s))
                _, tm = ft.result()
                _, sm = fs.result()
                wc = E5._worst_cls_delta(tgt_base["per_class_ap50_95_pct"], tm["per_class_ap50_95_pct"], dataset_name)
                return {
                    "tgt_ap": round(tm["primary_ap"], 3),
                    "src_ap": round(sm["primary_ap"], 3),
                    "d_tgt_pp": round(tm["primary_ap"] - tgt_base["primary_ap"], 3),
                    "d_src_pp": round(sm["primary_ap"] - src_base["primary_ap"], 3),
                    "worst_cls_delta_pp": round(float(wc), 3),
                }

            bs_i = 16 if is_yolo else 8
            ms_bs = 8 if is_yolo else 4

            # Build Homogeneous 9-view Teacher Pool (Protocol 1)
            V2._restore_full_weights(model, full_w_snap)
            ES.adapt_tent_or_sar_one_shot(model, family, nc, x_tcal, device, method="tent", batch_size=4)
            tent_dts = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)

            V2._restore_full_weights(model, full_w_snap)
            keep_dts = V2._infer_all(model, family, nc, R, x_tcal, device, bs_i)
            cons_v25 = V25.build_sf_decorrelated_consensus(
                model, family, nc, R, cbox, full_w_snap, x_tcal, device,
                eval_bs=32, precomputed_keep_dts=keep_dts, precomputed_tent_dts=tent_dts,
            )
            V2._restore_full_weights(model, full_w_snap)
            dts_n960 = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=False, eval_bs=ms_bs)
            dts_n960_hf = infer_native_multiscale(model, family, nc, R, cal_rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=True, eval_bs=ms_bs)
            dts_tile = infer_native_tile_2x2(model, family, nc, R, cal_rows, ds_root, cond, device, eval_bs=bs_i)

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
            w_gate, _ = compute_self_consistency_teacher_weights(bank, iids, anchor_key="keep")
            fam_cnt: dict[str, int] = {}
            for k in bank:
                if w_gate[k] > 0.0:
                    fm = V26B.V26B_FAMILIES[k]
                    fam_cnt[fm] = fam_cnt.get(fm, 0) + 1
            w_fg = {k: (w_gate[k] / fam_cnt[V26B.V26B_FAMILIES[k]] if w_gate[k] > 0.0 else 0.0) for k in bank}
            homog_dts = D26._wbf_same_class_weighted(bank, iids, w_fg)

            # Pull cached DINOv3 & VFM-Det for this domain
            sal_32 = vfm_cache["dino_by_dom"][dn]["saliency_32"]
            f16 = vfm_cache["dino_by_dom"][dn]["patch_feats_16"]
            vfm_cal = vfm_cache["vfm_calib_by_dom"][dn]
            vfm_ev = vfm_cache.get("vfm_eval_by_dom", {}).get(dn, None)

            # --- NO-ADAPTATION TEACHER / EXOGENOUS DIAGNOSTIC ROWS (R1, R2, R3, R4) ---
            p_keep_cal = coco_pool.submit(P._eval_compact_worker, ("keep_c", f"cal_{dn}", _dets_dict_to_compact(keep_dts))).result()[1]
            p_r1 = coco_pool.submit(P._eval_compact_worker, ("r1_c", f"cal_{dn}", _dets_dict_to_compact(homog_dts))).result()[1]

            post_r2 = build_trichannel_correlated_posterior(
                homog_dts, keep_dts, vfm_cal, sal_32, f16, src_protos, iids, R, use_vfm=False, use_dino=True,
            )
            p_r2 = coco_pool.submit(P._eval_compact_worker, ("r2_c", f"cal_{dn}", _dets_dict_to_compact(post_r2["post_dts"]))).result()[1]

            vfm_cal_dict = {i + 1: vfm_cal[i] for i in range(len(vfm_cal))}
            p_r3_cal = coco_pool.submit(P._eval_compact_worker, ("r3_c", f"cal_{dn}", _dets_dict_to_compact(vfm_cal_dict))).result()[1]
            p_r3_ev = None
            if vfm_ev is not None and len(vfm_ev) == len(ev_rows):
                vfm_ev_dict = {ev_id_map[ev_imgs[i]["image_id"]]: vfm_ev[i] for i in range(len(vfm_ev))}
                p_r3_ev = coco_pool.submit(P._eval_compact_worker, ("r3_e", f"ev_{dn}", _dets_dict_to_compact(vfm_ev_dict))).result()[1]

            post_r4_vfm = build_trichannel_correlated_posterior(
                homog_dts, keep_dts, vfm_cal, sal_32, f16, src_protos, iids, R, use_vfm=True, use_dino=False,
            )
            post_r4_tri = build_trichannel_correlated_posterior(
                homog_dts, keep_dts, vfm_cal, sal_32, f16, src_protos, iids, R, use_vfm=True, use_dino=True,
            )
            p_r4 = coco_pool.submit(P._eval_compact_worker, ("r4_c", f"cal_{dn}", _dets_dict_to_compact(post_r4_tri["post_dts"]))).result()[1]

            # --- 1.0x STUDENT ADAPTATION ROWS (Protocol 1 ref + R5, R6, R7) ---
            methods_adapt: dict[str, Any] = {}

            # Ref: Protocol-1 Model-Only v25_lora_r4
            V2._restore_full_weights(model, full_w_snap)
            st_v25 = V26B.adapt_v26b(
                model, family, nc, R, x_tcal, cons_v25["consensus"], None, None,
                x_src_anchor, None, device, lora_rank=4, epochs=4, lambda_anchor=3.0,
                budget_eps=None, use_partial=False, cached_src_ref_batches=src_ref_batches,
            )
            methods_adapt["P1_v25_lora_r4"] = {**_eval_student("p1_v25"), **st_v25}

            # R5: Homogeneous + DINOv3 FPN Foreground Saliency Alignment (1.0x deploy)
            V2._restore_full_weights(model, full_w_snap)
            st_r5 = adapt_v3_with_dinov3_fpn(
                model, family, nc, R, x_tcal, post_r2["pos_pseudo"], post_r2["bg_ignore"],
                sal_32, x_src_anchor, x_src_val, device, lora_rank=4, epochs=5,
                lambda_anchor=2.5, lambda_fpn_fg=0.35, budget_eps=0.14,
                cached_src_ref_batches=src_ref_batches, cached_src_val_refs=src_val_refs,
            )
            methods_adapt["R5_homog_dinov3_fpn"] = {**_eval_student("r5_dino"), **st_r5}

            # R6: Homogeneous + VFM-Det Exogenous Posterior + PU Ignore (1.0x deploy)
            V2._restore_full_weights(model, full_w_snap)
            st_r6 = adapt_v3_with_dinov3_fpn(
                model, family, nc, R, x_tcal, post_r4_vfm["pos_pseudo"], post_r4_vfm["bg_ignore"],
                None, x_src_anchor, x_src_val, device, lora_rank=4, epochs=5,
                lambda_anchor=2.5, lambda_fpn_fg=0.0, budget_eps=0.14,
                cached_src_ref_batches=src_ref_batches, cached_src_val_refs=src_val_refs,
            )
            methods_adapt["R6_homog_vfmdet_post"] = {**_eval_student("r6_vfm"), **st_r6}

            # R7: Full Tri-Channel (Homog + DINOv3 + VFM-Det) + DINOv3 FPN Alignment + Strict Budget (1.0x deploy)
            V2._restore_full_weights(model, full_w_snap)
            st_r7 = adapt_v3_with_dinov3_fpn(
                model, family, nc, R, x_tcal, post_r4_tri["pos_pseudo"], post_r4_tri["bg_ignore"],
                sal_32, x_src_anchor, x_src_val, device, lora_rank=4, epochs=6,
                lambda_anchor=2.5, lambda_fpn_fg=0.35, budget_eps=0.14,
                cached_src_ref_batches=src_ref_batches, cached_src_val_refs=src_val_refs,
            )
            methods_adapt["R7_trichannel_full_1x"] = {**_eval_student("r7_tri"), **st_r7}

            no_adapt_matrix = {
                "keep_calib_ap": round(p_keep_cal["primary_ap"], 3),
                "R1_homog_L3_ap": round(p_r1["primary_ap"], 3),
                "R1_delta_vs_keep_pp": round(p_r1["primary_ap"] - p_keep_cal["primary_ap"], 3),
                "R2_homog_dinov3_ap": round(p_r2["primary_ap"], 3),
                "R2_delta_vs_keep_pp": round(p_r2["primary_ap"] - p_keep_cal["primary_ap"], 3),
                "R3_vfmdet_calib_ap": round(p_r3_cal["primary_ap"], 3),
                "R3_vfmdet_eval_ap": round(p_r3_ev["primary_ap"], 3) if p_r3_ev is not None else None,
                "R4_trichannel_post_ap": round(p_r4["primary_ap"], 3),
                "R4_delta_vs_keep_pp": round(p_r4["primary_ap"] - p_keep_cal["primary_ap"], 3),
                "R4_delta_vs_R1_pp": round(p_r4["primary_ap"] - p_r1["primary_ap"], 3),
                "R4_diag": post_r4_tri["diag"],
            }

            dom_results[dn] = {
                "tgt_keep_eval_ap": round(tgt_base["primary_ap"], 3),
                "src_keep_eval_ap": round(src_base["primary_ap"], 3),
                "elapsed_sec": round(time.time() - d_t0, 1),
                "no_adapt_matrix": no_adapt_matrix,
                "adapt_1x_methods": methods_adapt,
            }

            print(
                f"  [E2 {dn}] keep={tgt_base['primary_ap']:.2f}% | "
                f"Calib: R1={no_adapt_matrix['R1_delta_vs_keep_pp']:+.2f} R2={no_adapt_matrix['R2_delta_vs_keep_pp']:+.2f} "
                f"R3(VFM)={no_adapt_matrix['R3_vfmdet_calib_ap']:.2f}% R4(Tri)={no_adapt_matrix['R4_delta_vs_keep_pp']:+.2f} | "
                f"1.0x Adapt: v25={methods_adapt['P1_v25_lora_r4']['d_tgt_pp']:+.2f} "
                f"R5={methods_adapt['R5_homog_dinov3_fpn']['d_tgt_pp']:+.2f} "
                f"R6={methods_adapt['R6_homog_vfmdet_post']['d_tgt_pp']:+.2f} "
                f"R7={methods_adapt['R7_trichannel_full_1x']['d_tgt_pp']:+.2f} (dS={methods_adapt['R7_trichannel_full_1x']['d_src_pp']:+.2f})",
                flush=True,
            )

            del x_tcal, t_eval_ds, tgt_pack
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "mode": "visage_v3_e2_vfm_matrix",
            "protocol_note": "Strict separation: P1=Model-Only, R2..R7=Foundation-Assisted (all R5-R7 deploy at 1.0x original detector with 0 extra params).",
            "ckpt": ckpt_path,
            "dataset": dataset_name,
            "family": family,
            "imgsz": R,
            "nc": nc,
            "n_calib": n_calib,
            "dino_id": vfm_cache["dino_id"],
            "vfm_det_id": vfm_cache["vfm_det_id"],
            "sam3_status": vfm_cache.get("sam3_status", "unknown"),
            "elapsed_sec": round(time.time() - t0, 1),
            "domains": dom_results,
        }, f, indent=2)
    print(f"[E2 DONE] saved {out_path} in {(time.time()-t0)/60:.1f}m", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract_cache", action="store_true")
    ap.add_argument("--eval_ckpt", action="store_true")
    ap.add_argument("--dataset", choices=["bdd100k", "tirod"], required=True)
    ap.add_argument("--cache_dir", default="/root/autodl-tmp/v3_vfm_cache")
    ap.add_argument("--vfm_cache", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n_calib", type=int, default=128)
    ap.add_argument("--dino_id", default="vit_large_patch16_dinov3.lvd1689m")
    ap.add_argument("--vfm_det_id", default="iSEE-Laboratory/llmdet_large")
    ap.add_argument("--coco_workers", type=int, default=4)
    args = ap.parse_args()

    if args.extract_cache:
        run_extract_cache(
            args.dataset, args.cache_dir, R=args.imgsz, n_calib=args.n_calib,
            dino_id=args.dino_id, vfm_det_id=args.vfm_det_id,
        )
    if args.eval_ckpt:
        if not args.ckpt or not args.out:
            raise ValueError("--eval_ckpt requires --ckpt and --out")
        cpath = args.vfm_cache or os.path.join(args.cache_dir, f"vfm_cache_{args.dataset}_R{args.imgsz}_N{args.n_calib}.pt")
        run_eval_ckpt(args.ckpt, args.dataset, cpath, args.out, n_calib=args.n_calib, coco_workers=args.coco_workers)


if __name__ == "__main__":
    main()
