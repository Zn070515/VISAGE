# -*- coding: utf-8 -*-
"""Exp 4: Physics-Guided Constrained Output-Feedback Action Selector (Zero-Retraining Gate).

Evaluates 11 pre-existing candidate actions from `runs/prbn_v2_confirm/confirm_p0_results.json`
across all 12 frozen checkpoints (s42/s43/s44 x AntMoving, TiROD, BDD100K none/bright) and
7 target regimes (21 model-target instances) WITHOUT re-running large eval sets.

For each model-target instance:
  1. Reconstructs the EXACT BN intervention deltas used in `confirm_p0_results.json`
     (verifying bit-exact parity of `min_lolo_cos`, `u_3ax_obl`, and every action's `fisher_norm`).
  2. Draws a strictly DISJOINT unlabeled target feedback set `x_tfb` (N_fb=32, disjoint from
     `x_tcal` and eval split; preferring group-disjoint groups whenever available and logging
     `n_shared_groups_cal_fb`) and an unlabeled source feedback set `x_sfb` (N=32).
  3. Computes strictly label-free input-side & output-side observables for every action a in A:
       Input-side (state-space physics):
         - min_lolo_cos         : cross-layer photometric consistency
         - lvr_m1_signed        : signed log-variance ratio on model.1.bn (contraction vs explosion)
         - u_exp_abs            : |u_3ax_obl.log_exposure| (estimated exposure magnitude)
         - fisher_norm          : ||delta_s(a)||_F
       Output-side (disjoint feedback set x_tfb & x_sfb):
         - tgt_ret_025 / 010    : baseline target detection retention (conf>=0.25 / >=0.10, IoU>=0.5)
         - tgt_ret_eff          : tgt_ret_025 if n_base_025 >= 5 else tgt_ret_010 (low-support safe)
         - src_ret_025          : baseline SOURCE detection retention (unlabeled x_sfb, conf>=0.25)
         - det_ratio_005 / 025  : Laplace-smoothed detection count ratio vs baseline
         - snr_exp_ratio        : det_ratio_025 / det_ratio_005
         - uncond_score_delta   : median score change across ALL baseline >=0.10 boxes (killed -> 0.0)
         - matched_score_delta  : conditional median score change on matched >=0.10 boxes
         - hflip_f1 / gain      : HFlip equivariant prediction F1 (conf>=0.25, IoU>=0.5, same cls)
         - hflip_tp_gain_smooth : (N_hf_tp(a) - N_hf_tp(keep)) / (N_hf_tp(keep) + 5.0)
         - hflip_tp_gain_per_img: (N_hf_tp(a) - N_hf_tp(keep)) / N_fb
         - new_ver_gain_smooth  : N_new_hflip_verified(a) / (n_base_025 + 5.0)
         - micro_photo_f1       : small photometric perturbation (+10% brightness) prediction F1
  4. Audits per-observable Spearman/Kendall correlation with true AP gain, source loss, and
     worst-class drop, and evaluates BOTH fixed-prior selectors AND true 3-fold Leave-One-Domain-Out
     (LODO) cross-validated constrained selectors over {antmoving, tirod, bdd100k}.
"""
from __future__ import annotations
import os, sys, gc, csv, json, time, math, argparse, collections
import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from visage import data as D, sampling as S, external as X
from train_pilot import build_model, ground_truth_for
import bn_recalibration as BN
from bn_safety_observables import exact_stats_multi_layer_single_pass
from bdd100k_eval_suite import CachedTensorViewDataset, apply_content_brightness_scale
import prbn_gate0 as P
import prbn_v2_confirm as C

OBS_LAYERS = P.OBS_LAYERS
AX3 = P.AX3
PROTOCOL_VERSION = "exp4_output_feedback_v1"

ACTION_NAMES = [
    "keep",
    "m1_std_bn",
    "m2_std_bn",
    "m1_prbn_3ax_obl",
    "m2_prbn_3ax_obl",
    "m1_m2_std_bn",
    "m1_m2_std_seq",
    "m1_m2_interp_a025",
    "m1_m2_interp_a050",
    "m1_m2_interp_a075",
    "m1_m2_prbn_3ax_obl",
]


# =============================================================================
# Detection box matching & equivariance helpers (pure, unit-tested)
# =============================================================================

def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (M, 4) xyxy, b: (N, 4) xyxy -> (M, N) IoU matrix."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ba = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-12)


def greedy_match_same_class(ref_dets: np.ndarray, cand_dets: np.ndarray,
                            iou_thr: float = 0.5) -> tuple[list[tuple[int, int, float]], set[int]]:
    """Greedy one-to-one same-class matching between ref_dets and cand_dets.
    Each array has shape (K, 6): [x1, y1, x2, y2, score, cls].
    Sorts both ref and cand by score descending; strict `>` breaks equal-IoU ties in favor
    of the higher-scoring candidate.
    """
    if ref_dets.shape[0] == 0 or cand_dets.shape[0] == 0:
        return [], set()
    ref_ord = np.argsort(-ref_dets[:, 4], kind="mergesort")
    cand_ord = np.argsort(-cand_dets[:, 4], kind="mergesort")
    iou_m = box_iou_matrix(ref_dets[:, :4], cand_dets[:, :4])
    used_cand = set()
    pairs = []
    for ri in ref_ord:
        rc = int(round(ref_dets[ri, 5]))
        best_j = -1
        best_iou = -1.0
        for cj in cand_ord:
            cj_int = int(cj)
            if cj_int in used_cand:
                continue
            if int(round(cand_dets[cj_int, 5])) != rc:
                continue
            v = float(iou_m[ri, cj_int])
            if v >= iou_thr and v > best_iou:
                best_iou = v
                best_j = cj_int
        if best_j >= 0:
            used_cand.add(best_j)
            pairs.append((int(ri), int(best_j), best_iou))
    return pairs, used_cand


def flip_boxes_h(dets: np.ndarray, R: int) -> np.ndarray:
    """Reflect xyxy boxes horizontally across x = R / 2 (exact inverse of torch.flip(..., dims=[3]))."""
    if dets.shape[0] == 0:
        return dets.copy()
    out = dets.copy()
    x1 = float(R) - dets[:, 2]
    x2 = float(R) - dets[:, 0]
    out[:, 0] = np.clip(x1, 0.0, float(R))
    out[:, 2] = np.clip(x2, 0.0, float(R))
    return out


def compute_feedback_metrics(base_dets: list[np.ndarray], act_dets: list[np.ndarray],
                             act_hflip_dets: list[np.ndarray], act_bright_dets: list[np.ndarray],
                             src_base_dets: list[np.ndarray], src_act_dets: list[np.ndarray],
                             R: int) -> dict:
    """Compute strictly label-free output-feedback observables for one action."""
    def _filt(arr: np.ndarray, thr: float) -> np.ndarray:
        if arr.shape[0] == 0:
            return arr
        return arr[arr[:, 4] >= thr]

    n_fb_imgs = max(len(base_dets), 1)
    n_base_005 = sum(int(_filt(d, 0.05).shape[0]) for d in base_dets)
    n_base_025 = sum(int(_filt(d, 0.25).shape[0]) for d in base_dets)
    n_act_005 = sum(int(_filt(d, 0.05).shape[0]) for d in act_dets)
    n_act_025 = sum(int(_filt(d, 0.25).shape[0]) for d in act_dets)

    ret25_num, ret25_den = 0, 0
    ret10_num, ret10_den = 0, 0
    cond_score_deltas = []
    uncond_score_deltas = []
    hf_tp, hf_n_orig, hf_n_flip = 0, 0, 0
    new_tot, new_hf_ver = 0, 0
    mp_tp, mp_n_a, mp_n_b = 0, 0, 0

    for bd, ad, fd, pd in zip(base_dets, act_dets, act_hflip_dets, act_bright_dets):
        bd25, ad25 = _filt(bd, 0.25), _filt(ad, 0.25)
        bd10, ad10 = _filt(bd, 0.10), _filt(ad, 0.10)
        ad05 = _filt(ad, 0.05)
        fd25 = flip_boxes_h(_filt(fd, 0.25), R)
        pd25 = _filt(pd, 0.25)

        p25, used_ad25 = greedy_match_same_class(bd25, ad25, iou_thr=0.5)
        ret25_num += len(p25)
        ret25_den += bd25.shape[0]

        p10, _ = greedy_match_same_class(bd10, ad10, iou_thr=0.5)
        ret10_num += len(p10)
        ret10_den += bd10.shape[0]
        for ri, cj, _ in p10:
            cond_score_deltas.append(float(ad10[cj, 4] - bd10[ri, 4]))

        # Unconditional score delta (eliminates survivorship bias when baseline boxes are killed)
        p10_full, _ = greedy_match_same_class(bd10, ad05, iou_thr=0.5)
        matched_map = {ri: float(ad05[cj, 4]) for ri, cj, _ in p10_full}
        for ri in range(bd10.shape[0]):
            new_s = matched_map.get(ri, 0.0)
            uncond_score_deltas.append(new_s - float(bd10[ri, 4]))

        # HFlip F1 on action's own predictions (conf>=0.25)
        phf, _ = greedy_match_same_class(ad25, fd25, iou_thr=0.5)
        hf_tp += len(phf)
        hf_n_orig += ad25.shape[0]
        hf_n_flip += fd25.shape[0]
        matched_orig_hf = {ri for ri, _, _ in phf}

        for idx_a in range(ad25.shape[0]):
            if idx_a not in used_ad25:
                new_tot += 1
                if idx_a in matched_orig_hf:
                    new_hf_ver += 1

        # Micro-photometric stability F1 (conf>=0.25)
        pmp, _ = greedy_match_same_class(ad25, pd25, iou_thr=0.5)
        mp_tp += len(pmp)
        mp_n_a += ad25.shape[0]
        mp_n_b += pd25.shape[0]

    sret_num, sret_den = 0, 0
    for sbd, sad in zip(src_base_dets, src_act_dets):
        sbd25, sad25 = _filt(sbd, 0.25), _filt(sad, 0.25)
        sp, _ = greedy_match_same_class(sbd25, sad25, iou_thr=0.5)
        sret_num += len(sp)
        sret_den += sbd25.shape[0]

    tgt_ret_025 = ret25_num / max(ret25_den, 1) if ret25_den > 0 else 1.0
    tgt_ret_010 = ret10_num / max(ret10_den, 1) if ret10_den > 0 else 1.0
    low_support_025 = bool(ret25_den < 5)
    tgt_ret_eff = tgt_ret_010 if low_support_025 else tgt_ret_025
    src_ret_025 = sret_num / max(sret_den, 1) if sret_den > 0 else 1.0

    det_ratio_005 = (n_act_005 + 1.0) / (n_base_005 + 1.0)
    det_ratio_025 = (n_act_025 + 1.0) / (n_base_025 + 1.0)
    snr_exp_ratio = det_ratio_025 / max(det_ratio_005, 1e-6)
    hflip_f1 = (2.0 * hf_tp) / max(hf_n_orig + hf_n_flip, 1)
    micro_photo_f1 = (2.0 * mp_tp) / max(mp_n_a + mp_n_b, 1)

    return {
        "n_fb_imgs": int(n_fb_imgs),
        "n_base_005": int(n_base_005),
        "n_base_025": int(n_base_025),
        "n_act_005": int(n_act_005),
        "n_act_025": int(n_act_025),
        "low_support_025": low_support_025,
        "tgt_ret_025": round(float(tgt_ret_025), 4),
        "tgt_ret_010": round(float(tgt_ret_010), 4),
        "tgt_ret_eff": round(float(tgt_ret_eff), 4),
        "src_ret_025": round(float(src_ret_025), 4),
        "det_ratio_005": round(float(det_ratio_005), 4),
        "det_ratio_025": round(float(det_ratio_025), 4),
        "snr_exp_ratio": round(float(snr_exp_ratio), 4),
        "matched_score_delta": round(float(np.median(cond_score_deltas)) if cond_score_deltas else 0.0, 4),
        "uncond_score_delta": round(float(np.median(uncond_score_deltas)) if uncond_score_deltas else 0.0, 4),
        "hflip_f1": round(float(hflip_f1), 4),
        "hflip_tp_count": int(hf_tp),
        "new_det_025_count": int(new_tot),
        "new_det_hflip_verified": int(new_hf_ver),
        "new_det_hflip_prec": round(new_hf_ver / max(new_tot, 1), 4) if new_tot > 0 else 0.0,
        "micro_photo_f1": round(float(micro_photo_f1), 4),
    }


@torch.no_grad()
def infer_dets_list(model, x_f32: torch.Tensor, R: int, nc: int, device,
                    batch_size: int = 32, conf: float = 0.05, iou: float = 0.7, max_det: int = 300) -> list[np.ndarray]:
    """Run NMS inference on a small feedback tensor (N, 3, R, R) and return list of valid (K, 6) arrays."""
    from ultralytics.utils.nms import non_max_suppression
    model.eval()
    out_list = []
    for i in range(0, x_f32.shape[0], batch_size):
        im = x_f32[i:i + batch_size].to(device)
        out = model(im)
        pred = out[0] if isinstance(out, (list, tuple)) else out
        dets = non_max_suppression(pred, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=nc)
        for det in dets:
            if det is None or len(det) == 0:
                out_list.append(np.zeros((0, 6), dtype=np.float64))
            else:
                d = det.detach().cpu().numpy().astype(np.float64)
                d[:, 0] = np.clip(d[:, 0], 0.0, float(R))
                d[:, 1] = np.clip(d[:, 1], 0.0, float(R))
                d[:, 2] = np.clip(d[:, 2], 0.0, float(R))
                d[:, 3] = np.clip(d[:, 3], 0.0, float(R))
                keep = (d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])
                out_list.append(d[keep] if np.any(keep) else np.zeros((0, 6), dtype=np.float64))
    return out_list


def _rank_array(x: np.ndarray) -> np.ndarray:
    """Average-tie rank array for exact Spearman correlation without scipy dependency."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    rx, ry = _rank_array(x), _rank_array(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 2:
        return float("nan")
    conc, disc, tx, ty = 0, 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0.0 and dy == 0.0:
                continue
            elif dx == 0.0:
                tx += 1
            elif dy == 0.0:
                ty += 1
            elif dx * dy > 0.0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt(max((conc + disc + tx) * (conc + disc + ty), 1))
    return float((conc - disc) / denom)


def _load_group_map(split_csv: str) -> dict[str, str]:
    gmap = {}
    with open(split_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gmap[r["image_id"]] = r.get("group_id", r["image_id"])
    return gmap


def select_disjoint_feedback_indices(tpool_rows: list[dict], main_idx: list[int],
                                     group_map: dict[str, str], n_tgt_fb: int,
                                     rng: np.random.Generator) -> tuple[list[int], int, bool]:
    """Select n_tgt_fb indices from tpool_rows strictly disjoint from main_idx,
    preferring group-disjoint candidates whenever available.
    Returns (fb_idx, n_shared_groups, strictly_group_disjoint).
    """
    main_set = set(main_idx)
    cal_groups = {group_map.get(tpool_rows[i]["image_id"], tpool_rows[i]["image_id"]) for i in main_idx}
    rem_idx = [i for i in range(len(tpool_rows)) if i not in main_set]
    if len(rem_idx) < n_tgt_fb:
        raise ValueError(f"Insufficient disjoint feedback images: {len(rem_idx)} < {n_tgt_fb}")

    rem_gdisjoint = [i for i in rem_idx if group_map.get(tpool_rows[i]["image_id"], tpool_rows[i]["image_id"]) not in cal_groups]
    rem_gshared = [i for i in rem_idx if group_map.get(tpool_rows[i]["image_id"], tpool_rows[i]["image_id"]) in cal_groups]

    if len(rem_gdisjoint) >= n_tgt_fb:
        fb_idx = sorted(rng.choice(rem_gdisjoint, size=n_tgt_fb, replace=False).tolist())
    else:
        need_more = n_tgt_fb - len(rem_gdisjoint)
        extra = rng.choice(rem_gshared, size=need_more, replace=False).tolist()
        fb_idx = sorted(rem_gdisjoint + extra)

    fb_groups = {group_map.get(tpool_rows[i]["image_id"], tpool_rows[i]["image_id"]) for i in fb_idx}
    n_shared = len(cal_groups & fb_groups)
    return fb_idx, n_shared, (n_shared == 0)


def _extract_p0_action_truth(p0_target_entry: dict, dataset_name: str) -> dict[str, dict]:
    """Extract exact ground-truth (d_tgt_pp, d_src_pp, worst_cls_delta_pp, fisher_norm_p0)
    for all 11 actions from `confirm_p0_results.json`.
    Consistent with primary_ap denominators (only excludes BDD100K unsupported `train` class).
    """
    m1 = p0_target_entry["actuator_evals"]["model.1.bn"]
    m2 = p0_target_entry["actuator_evals"]["model.2.cv1.bn"]
    ml = p0_target_entry["multilayer_evals"]
    base_pc = m1["baseline"]["target"]["per_class_ap50_95_pct"]

    def _worst_cls_delta(eval_obj: dict) -> float:
        pc = eval_obj["target"]["per_class_ap50_95_pct"]
        deltas = []
        for c, bval in base_pc.items():
            if dataset_name == "bdd100k" and c == "train":
                continue
            v = pc.get(c)
            if bval is None or v is None:
                continue
            deltas.append(float(v) - float(bval))
        return round(min(deltas), 4) if deltas else 0.0

    mapping = {
        "keep": None,
        "m1_std_bn": m1["std_bn_a100"],
        "m2_std_bn": m2["std_bn_a100"],
        "m1_prbn_3ax_obl": m1["prbn_v2_3axis_obl"],
        "m2_prbn_3ax_obl": m2["prbn_v2_3axis_obl"],
        "m1_m2_std_bn": ml["std_bn_m1_m2"],
        "m1_m2_std_seq": ml["std_bn_m1_m2_seq"],
        "m1_m2_interp_a025": ml["std_interp_m1_m2_a025"],
        "m1_m2_interp_a050": ml["std_interp_m1_m2_a050"],
        "m1_m2_interp_a075": ml["std_interp_m1_m2_a075"],
        "m1_m2_prbn_3ax_obl": ml["prbn_v2_3axis_m1_m2"],
    }
    out = {}
    for aname, obj in mapping.items():
        if obj is None:
            out[aname] = {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0, "fisher_norm_p0": 0.0}
        else:
            out[aname] = {
                "d_tgt_pp": float(obj["d_tgt_pp"]),
                "d_src_pp": float(obj["d_src_pp"]),
                "worst_cls_delta_pp": _worst_cls_delta(obj),
                "fisher_norm_p0": float(obj.get("fisher_norm", 0.0)),
            }
    return out


def run_one_model_exp4(domain_tag: str, model_seed: int, run_dir: str, dataset_name: str,
                       target_specs: list[dict], source_ref_split: str, source_eval_split: str,
                       p0_model_entry: dict,
                       n_src_ref: int, n_tgt_calib: int, n_tgt_fb: int,
                       seed: int, device, batch_size: int = 32) -> dict:
    tag = f"{domain_tag}_s{model_seed}"
    print(f"\n================ EXP 4 OUTPUT-FEEDBACK: {tag} ({dataset_name}) ================", flush=True)
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = ds_cfg["classes"]
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    group_map = _load_group_map(ds_cfg["split_csv"])

    ck_path = os.path.join(ROOT, run_dir, "best.pt") if not os.path.isabs(run_dir) else os.path.join(run_dir, "best.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 640))
    condition = ck_args.get("condition", "rgb_full")

    model = build_model(nc, ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ckpt_bn = P._ckpt_bn_state(model, OBS_LAYERS)

    # Exact same source ref & held-out split as prbn_v2_confirm.py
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

    # Decode held-out source pool (also provides strictly x_ref-disjoint unlabeled source feedback x_sfb!)
    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ho = ds_ho.arr.to(torch.float32) / 255.0
    sfb_idx = sorted(np.random.default_rng(seed + 505).choice(x_ho.shape[0], size=min(n_tgt_fb, x_ho.shape[0]), replace=False).tolist())
    x_sfb = x_ho[sfb_idx]

    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, OBS_LAYERS, batch_size=batch_size)
    src_state = P._stats_to_state(src_stats, OBS_LAYERS)
    W_fisher = P._fisher_weights(src_stats, OBS_LAYERS, "fisher")
    W_joint = P._stack_layers(W_fisher, OBS_LAYERS)

    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, OBS_LAYERS, batch_size=batch_size)
    B_raw_phys, _, _ = P._compute_semantic_confounder_raw(
        model, x_ref, m_ref, src_ref_rows, gts_ref, classes, device, OBS_LAYERS, batch_size=batch_size
    )
    A3_phys = {ln: A_phys[ln][:, AX3] for ln in OBS_LAYERS}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, OBS_LAYERS)
    B_joint_w = W_joint[:, None] * P._stack_layers(B_raw_phys, OBS_LAYERS)
    QB_joint, _ = P._orthonormal_basis(B_joint_w, energy=0.90, max_rank=8)

    # Baseline detections on unlabeled source feedback set
    P._restore_bn(model, ckpt_bn)
    src_base_dets = infer_dets_list(model, x_sfb, R, nc, device, batch_size=batch_size)

    has_synth = any(ts.get("synthetic_scale") is not None for ts in target_specs)
    src_eval_rows = (
        sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
               key=lambda r: r["image_id"])
        if has_synth else None
    )

    out_targets = {}
    for tspec in target_specs:
        tname = tspec["name"]
        print(f"  --- Target `{tname}` ---", flush=True)
        P._restore_bn(model, ckpt_bn)

        if tspec.get("synthetic_scale") is not None:
            sc_val = float(tspec["synthetic_scale"])
            g0 = S.letterbox_geometry(int(float(src_eval_rows[0]["width"])), int(float(src_eval_rows[0]["height"])), R)
            cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])
            x_tpool = apply_content_brightness_scale(ds_ho.arr, sc_val, cbox)
            tpool_rows = src_ho_rows
        else:
            if tspec.get("calib_split") is not None:
                cal_rows_all = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["calib_split"])
                cal_rows_pool = P._sample_deterministic(cal_rows_all, min(256, len(cal_rows_all)), seed)
            else:
                full_t = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["eval_split"])
                cal_rows_pool, _, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=seed, calib_frac=0.5)
                cal_rows_pool = P._sample_deterministic(cal_rows_pool, min(256, len(cal_rows_pool)), seed)
            ds_tpool = CachedTensorViewDataset(cal_rows_pool, ds_root, condition, R, brightness_scale=1.0, workers=8)
            x_tpool = ds_tpool.arr.to(torch.float32) / 255.0
            tpool_rows = cal_rows_pool

        n_pool = x_tpool.shape[0]
        k_cal = min(n_tgt_calib, n_pool)
        main_idx = sorted(np.random.default_rng(seed + 13).choice(n_pool, size=k_cal, replace=False).tolist())
        fb_idx, n_shared_groups, fb_gdisjoint = select_disjoint_feedback_indices(
            tpool_rows, main_idx, group_map, n_tgt_fb, np.random.default_rng(seed + 713)
        )
        assert set(main_idx).isdisjoint(set(fb_idx)), "Calib and feedback indices MUST be disjoint!"

        x_tcal = x_tpool[main_idx]
        x_tfb = x_tpool[fb_idx]
        fb_rows = [tpool_rows[i] for i in fb_idx]
        m_tfb = P._build_content_mask(fb_rows, R)
        x_tfb_hflip = torch.flip(x_tfb, dims=[3])
        x_tfb_bright = P._apply_photometric_u(x_tfb, m_tfb, np.array([math.log(1.10), 0.0, 0.0, 0.0, 0.0]))

        # Exact target calibration stats & P0 physics diagnostics
        tgt_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, OBS_LAYERS, batch_size=batch_size)
        tgt_state = P._stats_to_state(tgt_stats, OBS_LAYERS)
        d_pool_phys = {ln: tgt_state[ln] - src_state[ln] for ln in OBS_LAYERS}
        d_ckpt_phys = {ln: tgt_state[ln] - ckpt_bn[ln][2] for ln in OBS_LAYERS}
        d_joint_w = W_joint * P._stack_layers(d_pool_phys, OBS_LAYERS)

        lolo = {}
        for hold_ln in OBS_LAYERS:
            obs_other = [ln for ln in OBS_LAYERS if ln != hold_ln]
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

        # Full parity verification against archived P0 JSON
        p0_t = p0_model_entry["targets"][tname]
        p0_lolo = float(p0_t["min_lolo_cos"])
        if abs(min_lolo_cos - p0_lolo) > 1e-3:
            raise RuntimeError(f"LOLO parity mismatch on {tag}/{tname}: got {min_lolo_cos} vs P0 {p0_lolo}")
        p0_u = p0_t["u_hat_3ax_obl_lrel05"]
        p0_u_vec = np.array([p0_u["log_exposure"], p0_u["wb_rb"], p0_u["wb_gm"]], dtype=np.float64)
        if float(np.max(np.abs(u_3ax_obl - p0_u_vec))) > 1e-3:
            raise RuntimeError(f"u_3ax_obl parity mismatch on {tag}/{tname}: got {u_3ax_obl} vs P0 {p0_u_vec}")

        # Sequential two-layer AdaBN delta
        P._apply_state_delta(model, ckpt_bn, {"model.1.bn": d_ckpt_phys["model.1.bn"]})
        seq_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, OBS_LAYERS, batch_size=batch_size)
        seq_state = P._stats_to_state(seq_stats, OBS_LAYERS)
        d2_seq = seq_state["model.2.cv1.bn"] - ckpt_bn["model.2.cv1.bn"][2]
        P._restore_bn(model, ckpt_bn)

        prbn_single = {}
        for act_ln in ("model.1.bn", "model.2.cv1.bn"):
            W_l = W_fisher[act_ln]
            norm_std = float(np.linalg.norm(W_l * d_ckpt_phys[act_ln]))
            d3 = A3_phys[act_ln] @ u_3ax_obl
            cap3 = min(1.0, norm_std / max(float(np.linalg.norm(W_l * d3)), 1e-12))
            prbn_single[act_ln] = cap3 * d3

        d_std_multi = {"model.1.bn": d_ckpt_phys["model.1.bn"], "model.2.cv1.bn": d_ckpt_phys["model.2.cv1.bn"]}
        ml_prbn = {"model.1.bn": A3_phys["model.1.bn"] @ u_3ax_obl,
                   "model.2.cv1.bn": A3_phys["model.2.cv1.bn"] @ u_3ax_obl}

        action_deltas = {
            "keep": {},
            "m1_std_bn": {"model.1.bn": d_ckpt_phys["model.1.bn"]},
            "m2_std_bn": {"model.2.cv1.bn": d_ckpt_phys["model.2.cv1.bn"]},
            "m1_prbn_3ax_obl": {"model.1.bn": prbn_single["model.1.bn"]},
            "m2_prbn_3ax_obl": {"model.2.cv1.bn": prbn_single["model.2.cv1.bn"]},
            "m1_m2_std_bn": d_std_multi,
            "m1_m2_std_seq": {"model.1.bn": d_ckpt_phys["model.1.bn"], "model.2.cv1.bn": d2_seq},
            "m1_m2_interp_a025": {ln: 0.25 * d_std_multi[ln] for ln in d_std_multi},
            "m1_m2_interp_a050": {ln: 0.50 * d_std_multi[ln] for ln in d_std_multi},
            "m1_m2_interp_a075": {ln: 0.75 * d_std_multi[ln] for ln in d_std_multi},
            "m1_m2_prbn_3ax_obl": ml_prbn,
        }

        C_m1 = ckpt_bn["model.1.bn"][0].shape[0]
        lvr_m1_signed = float(d_ckpt_phys["model.1.bn"][C_m1:].mean())
        u_exp_abs = float(abs(u_3ax_obl[0]))

        # Baseline feedback detections
        P._restore_bn(model, ckpt_bn)
        base_fb_dets = infer_dets_list(model, x_tfb, R, nc, device, batch_size=batch_size)
        base_fb_hf = infer_dets_list(model, x_tfb_hflip, R, nc, device, batch_size=batch_size)
        base_fb_br = infer_dets_list(model, x_tfb_bright, R, nc, device, batch_size=batch_size)
        base_fb_metrics = compute_feedback_metrics(base_fb_dets, base_fb_dets, base_fb_hf, base_fb_br, src_base_dets, src_base_dets, R)
        base_hf_f1 = base_fb_metrics["hflip_f1"]
        base_hf_tp = base_fb_metrics["hflip_tp_count"]

        p0_truth = _extract_p0_action_truth(p0_t, dataset_name)
        actions_out = {}
        for aname in ACTION_NAMES:
            bn_d = action_deltas[aname]
            if bn_d:
                P._apply_state_delta(model, ckpt_bn, bn_d)
                fnorm = math.sqrt(sum(float(np.sum((W_fisher[ln] * bn_d[ln]) ** 2)) for ln in bn_d))
                act_fb = infer_dets_list(model, x_tfb, R, nc, device, batch_size=batch_size)
                act_hf = infer_dets_list(model, x_tfb_hflip, R, nc, device, batch_size=batch_size)
                act_br = infer_dets_list(model, x_tfb_bright, R, nc, device, batch_size=batch_size)
                src_act = infer_dets_list(model, x_sfb, R, nc, device, batch_size=batch_size)
                fb_m = compute_feedback_metrics(base_fb_dets, act_fb, act_hf, act_br, src_base_dets, src_act, R)
            else:
                P._restore_bn(model, ckpt_bn)
                fnorm = 0.0
                fb_m = dict(base_fb_metrics)

            # Verify exact action Fisher norm parity against P0 JSON (when recorded > 0)
            p0_fn = p0_truth[aname]["fisher_norm_p0"]
            if p0_fn > 0.0 and abs(fnorm - p0_fn) > 2e-3:
                raise RuntimeError(f"Fisher norm parity mismatch on {tag}/{tname}/{aname}: got {fnorm:.4f} vs P0 {p0_fn:.4f}")

            fb_m["hflip_f1_gain"] = round(fb_m["hflip_f1"] - base_hf_f1, 4)
            fb_m["hflip_tp_gain_smooth"] = round((fb_m["hflip_tp_count"] - base_hf_tp) / (base_hf_tp + 5.0), 4)
            fb_m["hflip_tp_gain_per_img"] = round((fb_m["hflip_tp_count"] - base_hf_tp) / max(n_tgt_fb, 1), 4)
            fb_m["new_ver_gain_smooth"] = round(fb_m["new_det_hflip_verified"] / (fb_m["n_base_025"] + 5.0), 4)
            fb_m["fisher_norm"] = round(float(fnorm), 4)
            actions_out[aname] = {
                "truth": p0_truth[aname],
                "feedback": fb_m,
            }

        P._restore_bn(model, ckpt_bn)
        dt_vec = [actions_out[a]["truth"]["d_tgt_pp"] for a in ACTION_NAMES]
        obs_str = []
        for k_obs in ("tgt_ret_eff", "src_ret_025", "uncond_score_delta", "hflip_tp_gain_smooth", "snr_exp_ratio"):
            ov = [actions_out[a]["feedback"][k_obs] for a in ACTION_NAMES]
            obs_str.append(f"{k_obs[:11]}={spearman_corr(ov, dt_vec):+.2f}")
        print(f"    lolo={min_lolo_cos:.3f} lvr={lvr_m1_signed:+.3f} |u_exp|={u_exp_abs:.3f} fb_gdisj={fb_gdisjoint}(sh={n_shared_groups}) | rho(d_tgt): " + " ".join(obs_str), flush=True)

        out_targets[tname] = {
            "n_calib": k_cal,
            "n_fb": n_tgt_fb,
            "n_shared_groups_cal_fb": int(n_shared_groups),
            "fb_group_disjoint": bool(fb_gdisjoint),
            "input_physics": {
                "min_lolo_cos": round(min_lolo_cos, 4),
                "lolo_by_layer": lolo,
                "lvr_m1_signed": round(lvr_m1_signed, 4),
                "u_3ax_obl": [round(float(v), 4) for v in u_3ax_obl.tolist()],
                "u_exp_abs": round(u_exp_abs, 4),
            },
            "actions": actions_out,
        }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "domain_tag": domain_tag,
        "dataset": dataset_name,
        "model_seed": model_seed,
        "run_dir": run_dir,
        "imgsz": R,
        "targets": out_targets,
    }


def _make_selector(lolo_thr: float, lvr_max: float, u_exp_min: float,
                   tret_min: float, sret_min: float, det05_max: float,
                   score_key: str, allowed_actions: list[str]):
    def _sel(inst: dict) -> str:
        ph = inst["physics"]
        if ph["min_lolo_cos"] < lolo_thr or ph["lvr_m1_signed"] > lvr_max or ph["u_exp_abs"] < u_exp_min:
            return "keep"
        feasible = ["keep"]
        for a in allowed_actions:
            if a == "keep":
                continue
            fb = inst["actions"][a]["feedback"]
            if (fb["tgt_ret_eff"] >= tret_min and
                fb["src_ret_025"] >= sret_min and
                fb["det_ratio_005"] <= det05_max):
                feasible.append(a)
        if score_key == "max_hflip_tp_smooth":
            return max(feasible, key=lambda a: (inst["actions"][a]["feedback"]["hflip_tp_gain_smooth"], -inst["actions"][a]["feedback"]["fisher_norm"]))
        elif score_key == "max_new_ver_smooth":
            return max(feasible, key=lambda a: (inst["actions"][a]["feedback"]["new_ver_gain_smooth"], -inst["actions"][a]["feedback"]["fisher_norm"]))
        elif score_key == "max_uncond_score":
            return max(feasible, key=lambda a: (inst["actions"][a]["feedback"]["uncond_score_delta"], -inst["actions"][a]["feedback"]["fisher_norm"]))
        elif score_key == "max_hflip_f1_gain":
            return max(feasible, key=lambda a: (inst["actions"][a]["feedback"]["hflip_f1_gain"], -inst["actions"][a]["feedback"]["fisher_norm"]))
        elif score_key == "max_safe_norm":
            return max(feasible, key=lambda a: inst["actions"][a]["feedback"]["fisher_norm"])
        raise ValueError(score_key)
    return _sel


def _summarize_policy_on(inst_subset: list[dict], policy_fn) -> dict:
    per_regime = collections.defaultdict(list)
    all_dt, all_ds, all_wc, all_reg_max = [], [], [], []
    n_safe_viol = 0
    choices = {}
    for inst in inst_subset:
        chosen = policy_fn(inst)
        choices[inst["key"]] = chosen
        tr = inst["actions"][chosen]["truth"]
        best_tgt = max(inst["actions"][a]["truth"]["d_tgt_pp"] for a in ACTION_NAMES)
        reg_max = max(0.0, best_tgt - tr["d_tgt_pp"])
        is_safe = (tr["d_src_pp"] >= -1.5) and (tr["worst_cls_delta_pp"] >= -1.5)
        if not is_safe:
            n_safe_viol += 1
        all_dt.append(tr["d_tgt_pp"])
        all_ds.append(tr["d_src_pp"])
        all_wc.append(tr["worst_cls_delta_pp"])
        all_reg_max.append(reg_max)
        rkey = f"{inst['domain_tag']}__{inst['target_name']}"
        per_regime[rkey].append((chosen, tr["d_tgt_pp"], tr["d_src_pp"], tr["worst_cls_delta_pp"]))
    regime_summary = {}
    for rkey, vals in per_regime.items():
        regime_summary[rkey] = {
            "mean_d_tgt": round(float(np.mean([v[1] for v in vals])), 3),
            "mean_d_src": round(float(np.mean([v[2] for v in vals])), 3),
            "mean_worst_cls": round(float(np.mean([v[3] for v in vals])), 3),
            "chosen_actions": [v[0] for v in vals],
        }
    return {
        "n_instances": len(inst_subset),
        "mean_d_tgt": round(float(np.mean(all_dt)), 4),
        "mean_d_src": round(float(np.mean(all_ds)), 4),
        "mean_worst_cls": round(float(np.mean(all_wc)), 4),
        "min_d_tgt": round(float(np.min(all_dt)), 4),
        "min_d_src": round(float(np.min(all_ds)), 4),
        "min_worst_cls": round(float(np.min(all_wc)), 4),
        "mean_regret_vs_max_tgt": round(float(np.mean(all_reg_max)), 4),
        "n_safe_violations": int(n_safe_viol),
        "n_catastrophic_tgt_lt_m1": int(sum(1 for x in all_dt if x < -1.0)),
        "n_catastrophic_src_lt_m2": int(sum(1 for x in all_ds if x < -2.0)),
        "choices": choices,
        "per_regime": regime_summary,
    }


def analyze_exp4_results(results_by_model: dict) -> dict:
    """Aggregate correlations, fixed baselines, fixed-prior rules, and TRUE 3-fold LODO evaluation."""
    instances = []
    for mtag, mdata in results_by_model.items():
        for tname, tdata in mdata["targets"].items():
            instances.append({
                "key": f"{mtag}__{tname}",
                "domain_group": mdata["dataset"],  # antmoving | tirod | bdd100k
                "domain_tag": mdata["domain_tag"],
                "target_name": tname,
                "physics": tdata["input_physics"],
                "actions": tdata["actions"],
            })

    obs_keys = [
        "tgt_ret_025", "tgt_ret_010", "tgt_ret_eff", "src_ret_025",
        "det_ratio_005", "det_ratio_025", "snr_exp_ratio",
        "matched_score_delta", "uncond_score_delta",
        "hflip_f1", "hflip_f1_gain", "hflip_tp_gain_smooth", "hflip_tp_gain_per_img",
        "new_ver_gain_smooth", "new_det_hflip_prec",
        "micro_photo_f1", "fisher_norm",
    ]
    corr_summary = {}
    for ok in obs_keys:
        sp_tgt, kt_tgt, sp_src, sp_wc = [], [], [], []
        for inst in instances:
            xv = [inst["actions"][a]["feedback"][ok] for a in ACTION_NAMES]
            yt = [inst["actions"][a]["truth"]["d_tgt_pp"] for a in ACTION_NAMES]
            ys = [inst["actions"][a]["truth"]["d_src_pp"] for a in ACTION_NAMES]
            yw = [inst["actions"][a]["truth"]["worst_cls_delta_pp"] for a in ACTION_NAMES]
            sp_tgt.append(spearman_corr(xv, yt))
            kt_tgt.append(kendall_tau(xv, yt))
            sp_src.append(spearman_corr(xv, ys))
            sp_wc.append(spearman_corr(xv, yw))
        corr_summary[ok] = {
            "mean_spearman_d_tgt": round(float(np.nanmean(sp_tgt)), 4),
            "mean_kendall_d_tgt": round(float(np.nanmean(kt_tgt)), 4),
            "mean_spearman_d_src": round(float(np.nanmean(sp_src)), 4),
            "mean_spearman_worst_cls": round(float(np.nanmean(sp_wc)), 4),
        }

    policies = {}
    for aname in ["keep", "m1_m2_interp_a025", "m1_m2_interp_a050", "m1_m2_std_seq", "m1_m2_std_bn", "m1_m2_prbn_3ax_obl"]:
        policies[f"fixed__{aname}"] = _summarize_policy_on(instances, lambda inst, a=aname: a)

    policies["oracle__max_tgt"] = _summarize_policy_on(
        instances, lambda inst: max(ACTION_NAMES, key=lambda a: inst["actions"][a]["truth"]["d_tgt_pp"])
    )
    policies["oracle__safe_max_tgt"] = _summarize_policy_on(
        instances,
        lambda inst: max(
            [a for a in ACTION_NAMES if inst["actions"][a]["truth"]["d_src_pp"] >= -1.5 and inst["actions"][a]["truth"]["worst_cls_delta_pp"] >= -1.5] or ["keep"],
            key=lambda a: inst["actions"][a]["truth"]["d_tgt_pp"],
        ),
    )

    # Fixed-prior candidate selectors (explicitly labeled as fixed_prior, NOT LODO)
    compact_pool = ["keep", "m1_m2_interp_a025", "m1_m2_interp_a050", "m1_m2_std_seq", "m1_m2_prbn_3ax_obl"]
    fixed_prior_specs = [
        ("fixed_prior__phys_only_a050", _make_selector(0.50, 0.20, 0.05, 0.0, 0.0, 99.0, "max_safe_norm", ["keep", "m1_m2_interp_a050"])),
        ("fixed_prior__out_only_hflip_tp", _make_selector(-1.0, 99.0, 0.0, 0.85, 0.90, 1.35, "max_hflip_tp_smooth", compact_pool)),
        ("fixed_prior__out_only_uncond_score", _make_selector(-1.0, 99.0, 0.0, 0.85, 0.90, 1.35, "max_uncond_score", compact_pool)),
        ("fixed_prior__joint_hflip_tp_compact", _make_selector(0.50, 0.20, 0.05, 0.85, 0.90, 1.35, "max_hflip_tp_smooth", compact_pool)),
        ("fixed_prior__joint_new_ver_compact", _make_selector(0.50, 0.20, 0.05, 0.85, 0.90, 1.35, "max_new_ver_smooth", compact_pool)),
        ("fixed_prior__joint_uncond_score_compact", _make_selector(0.50, 0.20, 0.05, 0.85, 0.90, 1.35, "max_uncond_score", compact_pool)),
        ("fixed_prior__joint_hflip_tp_full", _make_selector(0.50, 0.20, 0.05, 0.85, 0.90, 1.35, "max_hflip_tp_smooth", ACTION_NAMES)),
        ("fixed_prior__joint_safe_norm_compact", _make_selector(0.50, 0.20, 0.05, 0.85, 0.90, 1.35, "max_safe_norm", compact_pool)),
    ]
    for sname, sfn in fixed_prior_specs:
        policies[sname] = _summarize_policy_on(instances, sfn)

    # TRUE 3-fold Leave-One-Domain-Out (LODO) cross-validation over domain_group
    # Pre-registered compact hyperparameter grid (fitted STRICTLY on 2 training domains, tested on held-out domain!)
    lodo_grid = []
    for lolo_thr in (0.45, 0.50):
        for lvr_max in (0.10, 0.30, 99.0):
            for tret_min in (0.80, 0.85):
                for sret_min in (0.88, 0.92):
                    for skey in ("max_hflip_tp_smooth", "max_uncond_score", "max_safe_norm"):
                        lodo_grid.append({
                            "lolo_thr": lolo_thr, "lvr_max": lvr_max, "u_exp_min": 0.05,
                            "tret_min": tret_min, "sret_min": sret_min, "det05_max": 1.35,
                            "score_key": skey,
                        })

    def _train_objective(tr_insts: list[dict], cfg: dict) -> float:
        # Domain-balanced safe utility: average per-domain mean(d_tgt + 0.5*min(0, d_src) + 0.5*min(0, worst_cls))
        fn = _make_selector(**cfg, allowed_actions=compact_pool)
        by_dom = collections.defaultdict(list)
        for inst in tr_insts:
            a = fn(inst)
            tr = inst["actions"][a]["truth"]
            u = tr["d_tgt_pp"] + 0.5 * min(0.0, tr["d_src_pp"]) + 0.5 * min(0.0, tr["worst_cls_delta_pp"])
            by_dom[inst["domain_group"]].append(u)
        return float(np.mean([np.mean(v) for v in by_dom.values()]))

    domain_groups = sorted({inst["domain_group"] for inst in instances})
    lodo_folds = {}
    lodo_choices = {}
    if len(domain_groups) >= 2:
        for held_dom in domain_groups:
            tr_insts = [inst for inst in instances if inst["domain_group"] != held_dom]
            te_insts = [inst for inst in instances if inst["domain_group"] == held_dom]
            best_cfg = max(lodo_grid, key=lambda c: _train_objective(tr_insts, c))
            fn = _make_selector(**best_cfg, allowed_actions=compact_pool)
            fold_eval = _summarize_policy_on(te_insts, fn)
            lodo_folds[held_dom] = {"selected_cfg": best_cfg, "held_out_eval": fold_eval}
            lodo_choices.update(fold_eval["choices"])
        policies["lodo_cv__joint_compact"] = _summarize_policy_on(instances, lambda inst: lodo_choices[inst["key"]])

    return {
        "n_instances": len(instances),
        "observable_correlations": corr_summary,
        "policies": policies,
        "lodo_folds": lodo_folds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0_json", default=os.path.join(ROOT, "runs", "prbn_v2_confirm", "confirm_p0_results.json"))
    ap.add_argument("--domains", default="antmoving,tirod,bdd100k_none,bdd100k_bright")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--n_src_ref", type=int, default=192)
    ap.add_argument("--n_tgt_calib", type=int, default=32)
    ap.add_argument("--n_tgt_fb", type=int, default=32)
    ap.add_argument("--protocol_seed", type=int, default=20261218)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "exp4_output_feedback", "exp4_results.json"))
    args = ap.parse_args()

    with open(args.p0_json, "r", encoding="utf-8") as f:
        p0_master = json.load(f)

    # Verify CLI protocol metadata matches archived P0 JSON
    for k, v in [
        ("protocol_seed", args.protocol_seed),
        ("n_src_ref", args.n_src_ref),
        ("n_tgt_calib", args.n_tgt_calib),
    ]:
        if int(p0_master.get(k, -1)) != int(v):
            raise ValueError(f"Protocol mismatch vs P0 JSON on `{k}`: p0={p0_master.get(k)} vs cli={v}")

    domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    t0 = time.time()
    results_by_model = {}
    for dtag in domains:
        dcfg = C.DOMAINS[dtag]
        for s in seeds:
            mtag = f"{dtag}_s{s}"
            res = run_one_model_exp4(
                dtag, s, dcfg["run_dirs"][s], dcfg["dataset_name"],
                dcfg["target_specs"], dcfg["source_ref_split"], dcfg["source_eval_split"],
                p0_master["results"][mtag],
                n_src_ref=args.n_src_ref, n_tgt_calib=args.n_tgt_calib, n_tgt_fb=args.n_tgt_fb,
                seed=args.protocol_seed, device=device, batch_size=args.batch_size,
            )
            results_by_model[mtag] = res

    summary = analyze_exp4_results(results_by_model)
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_seed": args.protocol_seed,
        "n_src_ref": args.n_src_ref,
        "n_tgt_calib": args.n_tgt_calib,
        "n_tgt_fb": args.n_tgt_fb,
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": summary,
        "models": results_by_model,
    }
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n================ EXP 4 DONE ({payload['elapsed_sec']}s) -> {args.out} ================", flush=True)
    print("\n--- Mean Per-Instance Correlations (21 instances) ---")
    for ok, vals in summary["observable_correlations"].items():
        print(f"  {ok:22s}: rho_tgt={vals['mean_spearman_d_tgt']:+.3f} tau_tgt={vals['mean_kendall_d_tgt']:+.3f} | rho_src={vals['mean_spearman_d_src']:+.3f} rho_wc={vals['mean_spearman_worst_cls']:+.3f}")
    print("\n--- Policy Summary Across All 21 Instances ---")
    for pname, pv in summary["policies"].items():
        print(f"  {pname:40s}: d_tgt={pv['mean_d_tgt']:+6.3f} d_src={pv['mean_d_src']:+6.3f} wc={pv['mean_worst_cls']:+6.3f} | min_t={pv['min_d_tgt']:+6.2f} min_s={pv['min_d_src']:+6.2f} | reg={pv['mean_regret_vs_max_tgt']:5.3f} viol={pv['n_safe_violations']}")


if __name__ == "__main__":
    main()
