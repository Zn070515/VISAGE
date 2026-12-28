# -*- coding: utf-8 -*-
"""Unified Cross-Family Three-Pillar Evaluator for VISAGE (Faster R-CNN R50-FPN-v2, RT-DETR-L, YOLO11n).

Zero retraining and ZERO threshold retuning. Evaluates any trained checkpoint across ALL 3 pillars:
  Pillar 1 (Failure Anatomy)   : Source/target AP, raw/pre-threshold head probe (raw_cov, score_med,
                                 joint_cov), and unlabeled count expansion (det@0.05, det@0.25) under
                                 early-BN replacement and DUA-N64.
  Pillar 2 (Fisher Geometry)   : 5-axis & 3-axis photometric Jacobian cond(A), luminance-matched
                                 nuisance subspace B, principal angles theta_min(A_w, B), target
                                 R^2_A / R^2_B, and cross-layer LOLO cosine consistency.
  Pillar 3 (Selective Control) : Frozen POFA-v1 (identical thresholds from YOLO11n 3-fold LODO),
                                 PhysGate-0.25, PhysGate-0.50, OutputOnly, equal-budget N=64 fixed
                                 controls (Fixed-0.25/0.50/SeqBN/StdBN/PRBN-3ax), DUA-N64, and
                                 Safe-Oracle opportunity audit.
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
    evaluate_raw_head_probe,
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

AX3 = P.AX3
POFA_V1_CFG = dict(E5.POFA_V1_CFG)
COMPACT_POOL = list(E5.COMPACT_POOL)
EVAL_ACTIONS_N32 = list(COMPACT_POOL)  # keep, a025, a050, std_seq, prbn_3ax_obl (exact A_5)
EVAL_ACTIONS_N64 = ["keep", "m1_m2_interp_a025", "m1_m2_interp_a050", "m1_m2_std_bn"]
PROTOCOL_VERSION = "cross_family_three_pillar_v2_opt"


def compute_tp_fp_from_compact_dets(
    dt_arr: np.ndarray,
    gts: list[dict],
    id_map: dict[Any, int],
    classes: list[str],
    conf_thresholds: tuple[float, ...] = (0.05, 0.25),
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    """Mathematically bit-identical image-level TP/FP/FN decomposition directly from compact dt_arr
    (N_det, 7): [img_id_1idx, x1, y1, w, h, score, cat_id_1idx]. Zero extra GPU forward passes.
    """
    c2i = {c: i for i, c in enumerate(classes)}
    gts_by_iid: dict[int, list[list[float]]] = {}
    for g in gts:
        iid = id_map[g["image_id"]]
        x1, y1, x2, y2 = g["bbox_xyxy"]
        gts_by_iid.setdefault(iid, []).append([x1, y1, x2, y2, 1.0, float(c2i[g["class_name"]])])
    gts_np = {iid: np.asarray(rows, dtype=np.float64) for iid, rows in gts_by_iid.items()}

    dts_np: dict[int, np.ndarray] = {}
    min_c = min(conf_thresholds)
    if dt_arr.shape[0] > 0:
        sub = dt_arr[dt_arr[:, 5] >= min_c]
        if sub.shape[0] > 0:
            iids = np.rint(sub[:, 0]).astype(np.int64)
            order = np.argsort(iids, kind="mergesort")
            iids_s = iids[order]
            sub_s = sub[order].astype(np.float64, copy=False)
            conv = np.empty((sub_s.shape[0], 6), dtype=np.float64)
            conv[:, 0] = sub_s[:, 1]
            conv[:, 1] = sub_s[:, 2]
            conv[:, 2] = sub_s[:, 1] + sub_s[:, 3]
            conv[:, 3] = sub_s[:, 2] + sub_s[:, 4]
            conv[:, 4] = sub_s[:, 5]
            conv[:, 5] = sub_s[:, 6] - 1.0
            uniq, idx = np.unique(iids_s, return_index=True)
            splits = np.split(conv, idx[1:])
            dts_np = {int(u): sp for u, sp in zip(uniq, splits)}

    all_iids = set(gts_np.keys()) | set(dts_np.keys())
    total_gt = sum(arr.shape[0] for arr in gts_np.values())
    counts = {thr: {"tp": 0, "fp": 0, "fn": 0, "n_dt": 0} for thr in conf_thresholds}

    for iid in all_iids:
        g_arr = gts_np.get(iid, np.zeros((0, 6), dtype=np.float64))
        d_full = dts_np.get(iid, np.zeros((0, 6), dtype=np.float64))
        for thr in conf_thresholds:
            d_arr = d_full[d_full[:, 4] >= thr] if d_full.shape[0] > 0 else d_full
            pairs, _ = E4.greedy_match_same_class(d_arr, g_arr, iou_thr=iou_thr)
            tp = len(pairs)
            counts[thr]["tp"] += tp
            counts[thr]["fp"] += int(d_arr.shape[0]) - tp
            counts[thr]["fn"] += int(g_arr.shape[0]) - tp
            counts[thr]["n_dt"] += int(d_arr.shape[0])

    out: dict[str, Any] = {"total_gt": int(total_gt)}
    for thr in conf_thresholds:
        c = counts[thr]
        prec = c["tp"] / max(c["tp"] + c["fp"], 1)
        rec = c["tp"] / max(total_gt, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        out[f"conf_{thr:.2f}"] = {
            "tp": int(c["tp"]), "fp": int(c["fp"]), "fn": int(c["fn"]), "n_dt": int(c["n_dt"]),
            "precision_pct": round(100.0 * prec, 2),
            "recall_pct": round(100.0 * rec, 2),
            "f1_pct": round(100.0 * f1, 2),
        }
    return out


def compute_raw_probe_from_compact_dets(
    dt_arr: np.ndarray,
    gts: list[dict],
    id_map: dict[Any, int],
    classes: list[str],
    iou_thr: float = 0.5,
    score_thr: float = 0.25,
) -> dict[str, Any]:
    """Compute pre-threshold raw coverage / conditional score median / joint coverage from conf>=0.001 dt_arr."""
    from visage.cross_family import _iou_one_to_many
    c2i = {c: i for i, c in enumerate(classes)}
    dts_np: dict[int, np.ndarray] = {}
    if dt_arr.shape[0] > 0:
        iids = np.rint(dt_arr[:, 0]).astype(np.int64)
        order = np.argsort(iids, kind="mergesort")
        iids_s = iids[order]
        sub_s = dt_arr[order].astype(np.float32, copy=False)
        conv = np.empty((sub_s.shape[0], 6), dtype=np.float32)
        conv[:, 0] = sub_s[:, 1]
        conv[:, 1] = sub_s[:, 2]
        conv[:, 2] = sub_s[:, 1] + sub_s[:, 3]
        conv[:, 3] = sub_s[:, 2] + sub_s[:, 4]
        conv[:, 4] = sub_s[:, 5]
        conv[:, 5] = sub_s[:, 6] - 1.0
        uniq, idx = np.unique(iids_s, return_index=True)
        splits = np.split(conv, idx[1:])
        dts_np = {int(u): sp for u, sp in zip(uniq, splits)}

    n_gt = n_raw = n_joint = 0
    scores: list[float] = []
    per_cls = {c: {"n_gt": 0, "n_raw": 0, "n_joint": 0, "scores": []} for c in classes}
    for g in gts:
        iid = id_map[g["image_id"]]
        cname = g["class_name"]
        cid = c2i[cname]
        n_gt += 1
        per_cls[cname]["n_gt"] += 1
        arr = dts_np.get(iid)
        if arr is None or arr.shape[0] == 0:
            continue
        ious = _iou_one_to_many(g["bbox_xyxy"], arr[:, :4])
        hit = ious >= iou_thr
        if np.any(hit):
            n_raw += 1
            per_cls[cname]["n_raw"] += 1
            same_c = hit & (np.rint(arr[:, 5]).astype(np.int64) == cid)
            sp = float(np.max(arr[same_c, 4])) if np.any(same_c) else 0.0
            scores.append(sp)
            per_cls[cname]["scores"].append(sp)
            if sp >= score_thr:
                n_joint += 1
                per_cls[cname]["n_joint"] += 1
    pc_out = {}
    for c, d in per_cls.items():
        if d["n_gt"] == 0:
            continue
        pc_out[c] = {
            "n_gt": d["n_gt"],
            "raw_cov_pct": round(100.0 * d["n_raw"] / d["n_gt"], 2),
            "score_med": round(float(np.median(d["scores"])), 4) if d["scores"] else 0.0,
            "joint_cov_pct": round(100.0 * d["n_joint"] / d["n_gt"], 2),
        }
    return {
        "n_gt": int(n_gt),
        "raw_cov_pct": round(100.0 * n_raw / max(n_gt, 1), 2),
        "score_med": round(float(np.median(scores)), 4) if scores else 0.0,
        "joint_cov_pct": round(100.0 * n_joint / max(n_gt, 1), 2),
        "per_class": pc_out,
    }

DATASET_SUITES: dict[str, dict[str, Any]] = {
    "antmoving": {
        "source_ref_split": "val",
        "source_eval_split": "id_test",
        "target_specs": [
            {"name": "venue_exploratory", "eval_split": "venue_exploratory"},
        ],
    },
    "tirod": {
        "source_ref_split": "val",
        "source_eval_split": "id_test",
        "target_specs": [
            {"name": "venue_high", "eval_split": "venue_high"},
            {"name": "venue_low", "eval_split": "venue_low"},
            {"name": "High_Fog", "eval_split": "venue_fog", "col_filter": ("condition", "High_Fog")},
            {"name": "High_Rain", "eval_split": "venue_rain", "col_filter": ("condition", "High_Rain")},
            {"name": "Low_Fog", "eval_split": "venue_fog", "col_filter": ("condition", "Low_Fog")},
            {"name": "Low_Rain", "eval_split": "venue_rain", "col_filter": ("condition", "Low_Rain")},
        ],
    },
    "bdd100k": {
        "source_ref_split": "calib_day",
        "source_eval_split": "id_test",
        "target_specs": [
            {"name": "id_test_synth_dark_055", "synthetic_scale": 0.55},
            {"name": "venue_night", "calib_split": "calib_night", "eval_split": "venue_night"},
            {"name": "day_rainy", "calib_split": "calib_day", "eval_split": "id_test", "col_filter": ("weather", "rainy")},
            {"name": "night_rainy", "calib_split": "calib_night", "eval_split": "venue_night", "col_filter": ("weather", "rainy")},
            {"name": "synth_dark035_warm", "stress_mode": "dark035_warm"},
            {"name": "synth_dark055_blur_noise", "stress_mode": "dark055_blur_noise"},
        ],
    },
}


def build_action_deltas_and_physics_generic(
    model: torch.nn.Module,
    obs_layers: list[str],
    act_layers: list[str],
    ckpt_bn: dict,
    x_tcal: torch.Tensor,
    src_state: dict,
    W_fisher: dict,
    W_joint: np.ndarray,
    A_phys: dict,
    A3_phys: dict,
    A3_joint_w: np.ndarray,
    B_raw_phys: dict,
    QA5_joint: np.ndarray,
    QA3_joint: np.ndarray,
    QB_joint: np.ndarray,
    QAB_joint: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Architecture-agnostic exact Fisher-Rao physics diagnostics + 6-action BN delta builder."""
    m1, m2 = act_layers[0], act_layers[1]
    P._restore_bn(model, ckpt_bn)
    tgt_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, obs_layers, batch_size=batch_size)
    tgt_state = P._stats_to_state(tgt_stats, obs_layers)
    d_pool_phys = {ln: tgt_state[ln] - src_state[ln] for ln in obs_layers}
    d_ckpt_phys = {ln: tgt_state[ln] - ckpt_bn[ln][2] for ln in obs_layers}
    d_joint_w = W_joint * P._stack_layers(d_pool_phys, obs_layers)

    lolo = {}
    for hold_ln in obs_layers:
        obs_other = [ln for ln in obs_layers if ln != hold_ln]
        Wo = P._stack_layers(W_fisher, obs_other)
        Ao = Wo[:, None] * P._stack_layers(A_phys, obs_other)
        Bo = Wo[:, None] * P._stack_layers(B_raw_phys, obs_other)
        QBo, _ = P._orthonormal_basis(Bo, energy=0.90, max_rank=6)
        do = Wo * P._stack_layers(d_pool_phys, obs_other)
        u_other = P._solve_inversion(Ao, QBo, do, use_oblique=True, lam_rel=0.05)
        pred_w = W_fisher[hold_ln] * (A_phys[hold_ln] @ u_other)
        obs_w = W_fisher[hold_ln] * d_pool_phys[hold_ln]
        cos_h = float(np.dot(pred_w, obs_w) / (np.linalg.norm(pred_w) * np.linalg.norm(obs_w) + 1e-12))
        lolo[hold_ln] = round(cos_h, 4)
    min_lolo_cos = float(min(lolo.values()))
    u_3ax_obl = P._solve_inversion(A3_joint_w, QB_joint, d_joint_w, use_oblique=True, lam_rel=0.05)

    # Sequential two-layer BN: apply m1, then re-measure exact m2 moments
    P._apply_state_delta(model, ckpt_bn, {m1: d_ckpt_phys[m1]})
    seq_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, obs_layers, batch_size=batch_size)
    seq_state = P._stats_to_state(seq_stats, obs_layers)
    d2_seq = seq_state[m2] - ckpt_bn[m2][2]
    P._restore_bn(model, ckpt_bn)

    d_std_multi = {m1: d_ckpt_phys[m1], m2: d_ckpt_phys[m2]}
    ml_prbn = {m1: A3_phys[m1] @ u_3ax_obl, m2: A3_phys[m2] @ u_3ax_obl}

    action_deltas = {
        "keep": {},
        "m1_m2_interp_a025": {ln: 0.25 * d_std_multi[ln] for ln in d_std_multi},
        "m1_m2_interp_a050": {ln: 0.50 * d_std_multi[ln] for ln in d_std_multi},
        "m1_m2_std_seq": {m1: d_ckpt_phys[m1], m2: d2_seq},
        "m1_m2_std_bn": d_std_multi,
        "m1_m2_prbn_3ax_obl": ml_prbn,
    }
    C_m1 = ckpt_bn[m1][0].shape[0]
    physics = {
        "min_lolo_cos": round(min_lolo_cos, 4),
        "lolo_by_layer": lolo,
        "lvr_m1_signed": round(float(d_ckpt_phys[m1][C_m1:].mean()), 4),
        "u_3ax_obl": [round(float(v), 4) for v in u_3ax_obl.tolist()],
        "u_exp_abs": round(float(abs(u_3ax_obl[0])), 4),
        "r2_A5": round(P._r2_onto_basis(QA5_joint, d_joint_w), 4),
        "r2_A3": round(P._r2_onto_basis(QA3_joint, d_joint_w), 4),
        "r2_B": round(P._r2_onto_basis(QB_joint, d_joint_w), 4),
        "r2_AB": round(P._r2_onto_basis(QAB_joint, d_joint_w), 4),
    }
    return action_deltas, physics


def _action_fisher_norm(deltas: dict[str, np.ndarray], W_fisher: dict[str, np.ndarray]) -> float:
    if not deltas:
        return 0.0
    sq = sum(float(np.sum((W_fisher[ln] * ds) ** 2)) for ln, ds in deltas.items())
    return round(math.sqrt(max(sq, 0.0)), 4)


def _select_policy(physics: dict, fb_by_action: dict[str, dict], mode: str) -> str:
    cfg = POFA_V1_CFG
    stage1_pass = not (
        physics["min_lolo_cos"] < cfg["lolo_thr"]
        or physics["lvr_m1_signed"] > cfg["lvr_max"]
        or physics["u_exp_abs"] < cfg["u_exp_min"]
    )
    if mode == "phys_gate_025":
        return "m1_m2_interp_a025" if stage1_pass else "keep"
    if mode == "phys_gate_050":
        return "m1_m2_interp_a050" if stage1_pass else "keep"
    if mode == "pofa_v1" and not stage1_pass:
        return "keep"
    if mode not in ("pofa_v1", "out_only_uncond"):
        raise ValueError(mode)
    feasible = ["keep"]
    for a in COMPACT_POOL:
        if a == "keep":
            continue
        fb = fb_by_action[a]
        if (
            fb["tgt_ret_eff"] >= cfg["tret_min"]
            and fb["src_ret_025"] >= cfg["sret_min"]
            and fb["det_ratio_005"] <= cfg["det05_max"]
        ):
            feasible.append(a)
    return max(
        feasible,
        key=lambda a: (fb_by_action[a]["uncond_score_delta"], -fb_by_action[a]["fisher_norm"]),
    )


def _is_safe_positive(ev: dict) -> bool:
    return (ev["d_tgt_pp"] > 0.0) and (ev["d_src_pp"] >= -1.5) and (ev["worst_cls_delta_pp"] >= -1.5)


def _is_violation(ev: dict) -> bool:
    return (ev["d_src_pp"] < -1.5) or (ev["worst_cls_delta_pp"] < -1.5)


def run_checkpoint_eval(
    ckpt_path: str,
    dataset_name: str,
    n_src_ref: int = 192,
    n_tgt_calib: int = 32,
    n_tgt_fb: int = 32,
    protocol_seed: int = 20261218,
    batch_size: int = 16,
    eval_batch_size: int = 32,
    coco_workers: int = 8,
    run_raw_probe: bool = True,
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
    R = int(meta["imgsz"])
    condition = meta["args"].get("condition", "rgb_full")

    suite = DATASET_SUITES[dataset_name]
    source_ref_split = suite["source_ref_split"]
    source_eval_split = suite["source_eval_split"]
    target_specs = suite["target_specs"]

    print(
        f"\n================ CROSS-FAMILY EVAL: {family} on {dataset_name} (R={R}) ================\n"
        f"  ckpt={ckpt_path}\n  obs_layers={obs_layers} | act_layers={act_layers}",
        flush=True,
    )

    ckpt_bn = P._ckpt_bn_state(model, obs_layers)
    all_bn_snap = DUA.snapshot_all_bn(model)

    # 1. Source reference & held-out pool (identical deterministic sampling to Exp 5)
    all_src_ref = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_ref_split),
        key=lambda r: r["image_id"],
    )
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(n_src_ref, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])

    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(src_ref_rows, R)
    _, gts_ref = ground_truth_for(src_ref_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)

    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ho = ds_ho.arr.to(torch.float32) / 255.0
    sfb_idx = sorted(
        np.random.default_rng(protocol_seed + 505).choice(
            x_ho.shape[0], size=min(n_tgt_fb, x_ho.shape[0]), replace=False
        ).tolist()
    )
    x_sfb = x_ho[sfb_idx]

    # 2. Pillar 2: Offline Fisher-Rao Photometric Geometry (A, B, cond, theta_min)
    t_off = time.perf_counter()
    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, obs_layers, batch_size=batch_size)
    src_state = P._stats_to_state(src_stats, obs_layers)
    W_fisher = P._fisher_weights(src_stats, obs_layers, "fisher")
    W_joint = P._stack_layers(W_fisher, obs_layers)

    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, obs_layers, batch_size=batch_size)
    B_raw_phys, B_col_names, B_luma_gaps = P._compute_semantic_confounder_raw(
        model, x_ref, m_ref, src_ref_rows, gts_ref, classes, device, obs_layers, batch_size=batch_size
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    offline_basis_s = round(time.perf_counter() - t_off, 2)

    A5_joint_w = W_joint[:, None] * P._stack_layers(A_phys, obs_layers)
    A3_phys = {ln: A_phys[ln][:, AX3] for ln in obs_layers}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, obs_layers)
    B_joint_w = W_joint[:, None] * P._stack_layers(B_raw_phys, obs_layers)

    QA5_joint, sv_A5 = P._orthonormal_basis(A5_joint_w, energy=0.999, max_rank=5)
    QA3_joint, sv_A3 = P._orthonormal_basis(A3_joint_w, energy=0.999, max_rank=3)
    QB_joint, sv_B = P._orthonormal_basis(B_joint_w, energy=0.90, max_rank=8)
    QAB_joint, _ = P._orthonormal_basis(np.concatenate([A5_joint_w, B_joint_w], axis=1), energy=0.999, max_rank=13)

    angles_5ax = P._principal_angles_deg(QA5_joint, QB_joint)
    angles_3ax = P._principal_angles_deg(QA3_joint, QB_joint)
    cond_A5 = float(sv_A5[0] / max(sv_A5[-1], 1e-12)) if len(sv_A5) else float("nan")
    cond_A3 = float(sv_A3[0] / max(sv_A3[-1], 1e-12)) if len(sv_A3) else float("nan")

    geometry_summary = {
        "obs_layers": obs_layers,
        "act_layers": act_layers,
        "obs_state_dim": int(W_joint.shape[0]),
        "offline_basis_s": offline_basis_s,
        "cond_A5": round(cond_A5, 2),
        "cond_A3": round(cond_A3, 2),
        "eff_rank_A5": round(P._effective_rank(sv_A5), 2),
        "eff_rank_A3": round(P._effective_rank(sv_A3), 2),
        "rank_B": int(QB_joint.shape[1]),
        "n_B_contrasts": len(B_col_names),
        "max_luma_gap_B": float(B_luma_gaps.get("max_abs_luma_gap", 0.0)) if isinstance(B_luma_gaps, dict) else 0.0,
        "theta_min_5ax_deg": round(min(angles_5ax), 2) if angles_5ax else None,
        "theta_all_5ax_deg": [round(a, 2) for a in angles_5ax],
        "theta_min_3ax_deg": round(min(angles_3ax), 2) if angles_3ax else None,
        "theta_all_3ax_deg": [round(a, 2) for a in angles_3ax],
    }
    print(
        f"  [GEOMETRY] dim={W_joint.shape[0]} | cond(A5)={cond_A5:.2f} -> cond(A3)={cond_A3:.2f} | "
        f"theta_min(A5,B)={geometry_summary['theta_min_5ax_deg']} deg | "
        f"theta_min(A3,B)={geometry_summary['theta_min_3ax_deg']} deg | rank_B={QB_joint.shape[1]} "
        f"(offline={offline_basis_s}s)",
        flush=True,
    )

    P._restore_bn(model, ckpt_bn)
    src_base_dets_fb = infer_dets_list_adapter(
        model, family, x_sfb, R=R, nc=nc, device=device, conf=0.05, iou=0.7, max_det=300, batch_size=batch_size,
    )

    # 3. Prepare source & target evaluation views
    src_eval_rows = sorted(
        D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
        key=lambda r: r["image_id"],
    )
    src_eval_imgs, src_eval_gts = ground_truth_for(
        src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader
    )
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}

    def _homogeneous_cbox(rows_a: list[dict], rows_b: list[dict]) -> tuple[int, int, int, int]:
        W0, H0 = int(float(rows_a[0]["width"])), int(float(rows_a[0]["height"]))
        g0 = S.letterbox_geometry(W0, H0, R)
        return (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    # Prepare lightweight target metadata first (images/stress tensors loaded lazily one target at a time
    # to cap per-process host RAM at ~5-6 GB instead of ~27 GB on R=640 multi-target benchmarks).
    target_plans = []
    views_meta = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in target_specs:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None or tspec.get("stress_mode") is not None:
            target_plans.append((tspec, None, None, "src", src_id_map, src_eval_imgs, src_eval_gts))
        else:
            cfilt = tspec.get("col_filter")
            if tspec.get("calib_split") is not None:
                cal_rows_all = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["calib_split"], cfilt)
                cal_rows_pool = P._sample_deterministic(cal_rows_all, min(256, len(cal_rows_all)), protocol_seed)
                tgt_eval_rows = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
            else:
                full_t = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
                cal_rows_pool, tgt_eval_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=protocol_seed, calib_frac=0.5)
                cal_rows_pool = P._sample_deterministic(cal_rows_pool, min(256, len(cal_rows_pool)), protocol_seed)
                tgt_eval_rows = sorted(tgt_eval_rows, key=lambda r: r["image_id"])
            t_imgs, t_gts = ground_truth_for(tgt_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            vkey = f"tgt_{tname}"
            views_meta[vkey] = (t_imgs, t_gts)
            t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
            target_plans.append((tspec, cal_rows_pool, tgt_eval_rows, vkey, t_id_map, t_imgs, t_gts))

    # 4. Run evaluation across all targets (spawn avoids COW fork bloat on Linux cgroups)
    target_results: dict[str, Any] = {}
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    with ProcessPoolExecutor(
        max_workers=min(max(1, coco_workers), 8),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        DUA.restore_all_bn(model, all_bn_snap)
        dt_src_base = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
        _, src_base_ap = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_src_base)).result()
        src_tp_fp = compute_tp_fp_from_compact_dets(dt_src_base, src_eval_gts, src_id_map, classes)
        if run_raw_probe:
            src_raw_probe = (
                evaluate_raw_head_probe(model, family, src_eval_pack, classes, R, device)
                if family == "rtdetr_l"
                else compute_raw_probe_from_compact_dets(dt_src_base, src_eval_gts, src_id_map, classes)
            )
        else:
            src_raw_probe = None
        print(
            f"  [SOURCE] `{source_eval_split}` base AP = {src_base_ap['primary_ap']:.2f}% | "
            f"raw_cov={src_raw_probe['raw_cov_pct'] if src_raw_probe else 'n/a'}% "
            f"score_med={src_raw_probe['score_med'] if src_raw_probe else 'n/a'}",
            flush=True,
        )

        for tspec, cal_rows_pool, tgt_eval_rows, vkey, t_id_map, t_imgs, t_gts in target_plans:
            tname = tspec["name"]
            if tspec.get("synthetic_scale") is not None:
                sc_val = float(tspec["synthetic_scale"])
                cbox = _homogeneous_cbox(src_eval_rows, src_ho_rows)
                x_tpool = apply_content_brightness_scale(ds_ho.arr, sc_val, cbox)
                tpool_rows = src_ho_rows
                tgt_ds = ScaledContentViewDataset(src_eval_ds, sc_val, *cbox)
            elif tspec.get("stress_mode") is not None:
                smode = tspec["stress_mode"]
                cbox = _homogeneous_cbox(src_eval_rows, src_ho_rows)
                x_tpool = E5.apply_compound_stress_u8(ds_ho.arr, cbox, smode, base_seed=20261225, workers=8)
                tpool_rows = src_ho_rows
                tgt_ds = E5.CompoundStressViewDataset(src_eval_ds, cbox, smode, base_seed=20261299, workers=8)
            else:
                ds_tpool = CachedTensorViewDataset(cal_rows_pool, ds_root, condition, R, brightness_scale=1.0, workers=8)
                x_tpool = ds_tpool.arr.to(torch.float32) / 255.0
                del ds_tpool
                tpool_rows = cal_rows_pool
                tgt_ds = CachedTensorViewDataset(tgt_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_eval_pack = {
                "loader": DataLoader(tgt_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": tgt_ds,
            }
            DUA.restore_all_bn(model, all_bn_snap)

            n_pool = x_tpool.shape[0]
            k_cal = min(n_tgt_calib, n_pool)
            main_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=k_cal, replace=False).tolist())
            fb_idx, n_sh_grp, fb_gdisj = E4.select_disjoint_feedback_indices(
                tpool_rows, main_idx, group_map, n_tgt_fb, np.random.default_rng(protocol_seed + 713)
            )
            assert set(main_idx).isdisjoint(set(fb_idx))
            idx_64 = sorted(main_idx + fb_idx)

            x_tcal_32 = x_tpool[main_idx]
            x_tfb = x_tpool[fb_idx]
            x_tcal_64 = x_tpool[idx_64]
            fb_rows = [tpool_rows[i] for i in fb_idx]
            m_tfb = P._build_content_mask(fb_rows, R)
            x_tfb_hf = torch.flip(x_tfb, dims=[3])
            x_tfb_br = P._apply_photometric_u(x_tfb, m_tfb, np.array([math.log(1.10), 0.0, 0.0, 0.0, 0.0]))

            # Baseline target eval + raw head probe + exact TP/FP (zero extra GPU pass!)
            dt_tbase = predict_dets_compact_adapter(model, family, tgt_eval_pack, t_id_map, R, nc, device)
            _, tgt_base_ap = coco_pool.submit(P._eval_compact_worker, ("tgt_base", vkey, dt_tbase)).result()
            base_pc = tgt_base_ap["per_class_ap50_95_pct"]

            do_probe_this = run_raw_probe and tname in (
                "venue_exploratory", "venue_high", "venue_low", "venue_night", "id_test_synth_dark_055"
            )
            tgt_tp_fp_base = compute_tp_fp_from_compact_dets(dt_tbase, tgt_eval_pack["gts"], t_id_map, classes) if do_probe_this else None
            if do_probe_this:
                tgt_raw_base = (
                    evaluate_raw_head_probe(model, family, tgt_eval_pack, classes, R, device)
                    if family == "rtdetr_l"
                    else compute_raw_probe_from_compact_dets(dt_tbase, tgt_eval_pack["gts"], t_id_map, classes)
                )
            else:
                tgt_raw_base = None

            # --- N=32 POFA-v1 physics + feedback + exact A_5 actions ---
            deltas_32, phys_32 = build_action_deltas_and_physics_generic(
                model, obs_layers, act_layers, ckpt_bn, x_tcal_32, src_state, W_fisher, W_joint,
                A_phys, A3_phys, A3_joint_w, B_raw_phys, QA5_joint, QA3_joint, QB_joint, QAB_joint,
                device, batch_size=batch_size,
            )

            P._restore_bn(model, ckpt_bn)
            base_fb = infer_dets_list_adapter(model, family, x_tfb, R=R, nc=nc, device=device, conf=0.05, batch_size=batch_size)
            base_hf = infer_dets_list_adapter(model, family, x_tfb_hf, R=R, nc=nc, device=device, conf=0.05, batch_size=batch_size)
            base_br = infer_dets_list_adapter(model, family, x_tfb_br, R=R, nc=nc, device=device, conf=0.05, batch_size=batch_size)
            base_fb_m = E4.compute_feedback_metrics(base_fb, base_fb, base_hf, base_br, src_base_dets_fb, src_base_dets_fb, R)
            base_fb_m["fisher_norm"] = 0.0

            fb_by_action = {"keep": base_fb_m}
            futs_32 = {}
            for aname in EVAL_ACTIONS_N32:
                if aname == "keep":
                    continue
                P._apply_state_delta(model, ckpt_bn, deltas_32[aname])
                act_fb = infer_dets_list_adapter(model, family, x_tfb, R=R, nc=nc, device=device, conf=0.05, batch_size=batch_size)
                act_hf = infer_dets_list_adapter(model, family, x_tfb_hf, R=R, nc=nc, device=device, conf=0.05, batch_size=batch_size)
                act_br = infer_dets_list_adapter(model, family, x_tfb_br, R=R, nc=nc, device=device, conf=0.05, batch_size=batch_size)
                src_act = infer_dets_list_adapter(model, family, x_sfb, R=R, nc=nc, device=device, conf=0.05, batch_size=batch_size)
                fb_m = E4.compute_feedback_metrics(base_fb, act_fb, act_hf, act_br, src_base_dets_fb, src_act, R)
                fb_m["fisher_norm"] = _action_fisher_norm(deltas_32[aname], W_fisher)
                fb_by_action[aname] = fb_m

                dt_t = predict_dets_compact_adapter(model, family, tgt_eval_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                futs_32[aname] = (
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_32_{aname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_32_{aname}_s", "src", dt_s)),
                )
            P._restore_bn(model, ckpt_bn)

            evals_32 = {
                "keep": {
                    "d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0,
                    "target": tgt_base_ap, "source": src_base_ap,
                }
            }
            for aname, (ft, fs) in futs_32.items():
                _, mt = ft.result()
                _, ms = fs.result()
                evals_32[aname] = {
                    "d_tgt_pp": round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4),
                    "d_src_pp": round(ms["primary_ap"] - src_base_ap["primary_ap"], 4),
                    "worst_cls_delta_pp": E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name),
                    "target": mt, "source": ms,
                }

            # --- Equal-budget N=64 canonical fixed actions (a025, a050, std_bn) ---
            deltas_64, phys_64 = build_action_deltas_and_physics_generic(
                model, obs_layers, act_layers, ckpt_bn, x_tcal_64, src_state, W_fisher, W_joint,
                A_phys, A3_phys, A3_joint_w, B_raw_phys, QA5_joint, QA3_joint, QB_joint, QAB_joint,
                device, batch_size=batch_size,
            )
            futs_64 = {}
            raw_probe_stdbn = None
            tgt_tp_fp_stdbn = None
            for aname in EVAL_ACTIONS_N64:
                if aname == "keep":
                    continue
                P._apply_state_delta(model, ckpt_bn, deltas_64[aname])
                dt_t = predict_dets_compact_adapter(model, family, tgt_eval_pack, t_id_map, R, nc, device)
                dt_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
                if do_probe_this and aname == "m1_m2_std_bn":
                    tgt_tp_fp_stdbn = compute_tp_fp_from_compact_dets(dt_t, tgt_eval_pack["gts"], t_id_map, classes)
                    raw_probe_stdbn = (
                        evaluate_raw_head_probe(model, family, tgt_eval_pack, classes, R, device)
                        if family == "rtdetr_l"
                        else compute_raw_probe_from_compact_dets(dt_t, tgt_eval_pack["gts"], t_id_map, classes)
                    )
                futs_64[aname] = (
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_64_{aname}_t", vkey, dt_t)),
                    coco_pool.submit(P._eval_compact_worker, (f"{tname}_64_{aname}_s", "src", dt_s)),
                )
            P._restore_bn(model, ckpt_bn)

            evals_64 = {
                "keep": {
                    "d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0,
                    "target": tgt_base_ap, "source": src_base_ap,
                }
            }
            for aname, (ft, fs) in futs_64.items():
                _, mt = ft.result()
                _, ms = fs.result()
                evals_64[aname] = {
                    "d_tgt_pp": round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4),
                    "d_src_pp": round(ms["primary_ap"] - src_base_ap["primary_ap"], 4),
                    "worst_cls_delta_pp": E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name),
                    "target": mt, "source": ms,
                }

            # --- External baseline: DUA-N64 (all BN layers, exact same 64 target images) ---
            DUA.restore_all_bn(model, all_bn_snap)
            dua_meta = DUA.adapt_dua_one_shot(model, x_tcal_64, device, dua_batch_size=4)
            dt_dua_t = predict_dets_compact_adapter(model, family, tgt_eval_pack, t_id_map, R, nc, device)
            dt_dua_s = predict_dets_compact_adapter(model, family, src_eval_pack, src_id_map, R, nc, device)
            # Submit both DUA COCOeval jobs asynchronously before local TP/FP + raw probe so CPU overlaps!
            fut_dua_t = coco_pool.submit(P._eval_compact_worker, (f"{tname}_dua_t", vkey, dt_dua_t))
            fut_dua_s = coco_pool.submit(P._eval_compact_worker, (f"{tname}_dua_s", "src", dt_dua_s))
            tgt_tp_fp_dua = compute_tp_fp_from_compact_dets(dt_dua_t, tgt_eval_pack["gts"], t_id_map, classes) if do_probe_this else None
            if do_probe_this:
                raw_probe_dua = (
                    evaluate_raw_head_probe(model, family, tgt_eval_pack, classes, R, device)
                    if family == "rtdetr_l"
                    else compute_raw_probe_from_compact_dets(dt_dua_t, tgt_eval_pack["gts"], t_id_map, classes)
                )
            else:
                raw_probe_dua = None
            _, mt_dua = fut_dua_t.result()
            _, ms_dua = fut_dua_s.result()
            DUA.restore_all_bn(model, all_bn_snap)

            dua_eval = {
                **dua_meta,
                "d_tgt_pp": round(mt_dua["primary_ap"] - tgt_base_ap["primary_ap"], 4),
                "d_src_pp": round(ms_dua["primary_ap"] - src_base_ap["primary_ap"], 4),
                "worst_cls_delta_pp": E5._worst_cls_delta(base_pc, mt_dua["per_class_ap50_95_pct"], dataset_name),
                "target": mt_dua, "source": ms_dua,
            }

            # --- Frozen policy decisions & Safe-Oracle audit ---
            policies = {}
            for pname in ("pofa_v1", "phys_gate_025", "phys_gate_050", "out_only_uncond"):
                chosen = _select_policy(phys_32, fb_by_action, pname)
                ev = evals_32[chosen]
                policies[pname] = {
                    "action": chosen,
                    "d_tgt_pp": ev["d_tgt_pp"],
                    "d_src_pp": ev["d_src_pp"],
                    "worst_cls_delta_pp": ev["worst_cls_delta_pp"],
                }

            safe_cands = [a for a in COMPACT_POOL if a != "keep" and _is_safe_positive(evals_32[a])]
            oracle_act = max(safe_cands, key=lambda a: evals_32[a]["d_tgt_pp"]) if safe_cands else "keep"
            oracle_ev = evals_32[oracle_act]

            pofa_act = policies["pofa_v1"]["action"]
            pofa_ev = evals_32[pofa_act]
            stage1_pass = not (
                phys_32["min_lolo_cos"] < POFA_V1_CFG["lolo_thr"]
                or phys_32["lvr_m1_signed"] > POFA_V1_CFG["lvr_max"]
                or phys_32["u_exp_abs"] < POFA_V1_CFG["u_exp_min"]
            )
            if pofa_act == "keep":
                pofa_outcome = "missed_safe" if safe_cands else "correct_abstain"
                abstain_stage = "stage2" if stage1_pass else "stage1"
            else:
                abstain_stage = "active"
                if _is_violation(pofa_ev):
                    pofa_outcome = "violating_active"
                elif pofa_ev["d_tgt_pp"] > 0.0:
                    pofa_outcome = "captured_safe"
                else:
                    pofa_outcome = "unproductive_active"

            t_entry = {
                "n_pool": int(n_pool),
                "n_calib": int(k_cal),
                "n_fb": int(len(fb_idx)),
                "n_eval": int(len(tgt_eval_pack["imgs"])),
                "target_base": tgt_base_ap,
                "source_base": src_base_ap,
                "n32_physics": phys_32,
                "n32_feedback": fb_by_action,
                "n32_evals": evals_32,
                "n64_physics": phys_64,
                "n64_evals": evals_64,
                "dua_n64": dua_eval,
                "policies": policies,
                "safe_oracle": {
                    "has_safe_positive": bool(safe_cands),
                    "safe_candidates": safe_cands,
                    "oracle_action": oracle_act,
                    "oracle_d_tgt_pp": oracle_ev["d_tgt_pp"],
                    "oracle_d_src_pp": oracle_ev["d_src_pp"],
                    "pofa_outcome": pofa_outcome,
                    "pofa_stage": abstain_stage,
                    "pofa_regret_pp": round(oracle_ev["d_tgt_pp"] - pofa_ev["d_tgt_pp"], 4),
                },
                "raw_head_probe": {
                    "base": tgt_raw_base,
                    "m1_m2_std_bn": raw_probe_stdbn,
                    "dua_n64": raw_probe_dua,
                } if do_probe_this else None,
                "tp_fp_decomposition": {
                    "keep": tgt_tp_fp_base,
                    "m1_m2_std_bn_n64": tgt_tp_fp_stdbn,
                    "dua_n64": tgt_tp_fp_dua,
                } if do_probe_this else None,
            }
            target_results[tname] = t_entry

            print(
                f"  [{tname:24s}] base={tgt_base_ap['primary_ap']:5.2f}% | "
                f"LOLO={phys_32['min_lolo_cos']:+.3f} lvr={phys_32['lvr_m1_signed']:+.3f} |u|={phys_32['u_exp_abs']:.3f} | "
                f"POFA={pofa_act:18s}({pofa_ev['d_tgt_pp']:+5.2f}/{pofa_ev['d_src_pp']:+5.2f}) | "
                f"PG25=({policies['phys_gate_025']['d_tgt_pp']:+5.2f}/{policies['phys_gate_025']['d_src_pp']:+5.2f}) | "
                f"Std64=({evals_64['m1_m2_std_bn']['d_tgt_pp']:+5.2f}/{evals_64['m1_m2_std_bn']['d_src_pp']:+5.2f}) | "
                f"DUA64=({dua_eval['d_tgt_pp']:+5.2f}/{dua_eval['d_src_pp']:+5.2f})",
                flush=True,
            )
            del tgt_eval_pack, tgt_ds, x_tpool, x_tcal_32, x_tfb, x_tcal_64, x_tfb_hf, x_tfb_br
            gc.collect()

    DUA.restore_all_bn(model, all_bn_snap)
    del model, src_eval_ds, src_eval_pack, target_plans, ds_ref, x_ref, ds_ho, x_ho
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "protocol_version": PROTOCOL_VERSION,
        "family": family,
        "family_spec": spec,
        "dataset": dataset_name,
        "ckpt_path": ckpt_path,
        "imgsz": R,
        "pofa_v1_cfg": POFA_V1_CFG,
        "geometry": geometry_summary,
        "source_raw_probe": src_raw_probe,
        "source_tp_fp": src_tp_fp,
        "elapsed_sec": round(time.time() - t0, 1),
        "targets": target_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=list(DATASET_SUITES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--coco_workers", type=int, default=8)
    ap.add_argument("--protocol_seed", type=int, default=20261218)
    ap.add_argument("--no_raw_probe", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_checkpoint_eval(
        ckpt_path=args.ckpt,
        dataset_name=args.dataset,
        protocol_seed=args.protocol_seed,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        coco_workers=args.coco_workers,
        run_raw_probe=not args.no_raw_probe,
        device=device,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[SAVED] {args.out} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
