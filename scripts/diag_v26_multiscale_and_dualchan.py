#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P1-A Diagnostic: 4-Layer True Multi-Scale + Tile Oracle, Same-Bank GLSE Fusion & Dual-Channel Recovery.

Directly executes ChatGPT.md Sections 5.1, 5.3, 7.3, 8 (Directions A/B/C), and 9 (P1/P2):
  1. 4-Layer Teacher Bank & Oracle Ladder (Direction B):
       L1: Old 640-interp `sf_dec` bank + original family-weighted WBF
       L2: Old 640-interp `sf_dec` bank + GT-assisted Oracle
       L3: True Native Multi-Scale (960, 1280) + 2x2 Tile + Dynamic-TV Bank + Self-Gated WBF
       L4: True Native Multi-Scale + Tile Bank + GT-assisted Oracle
  2. Controlled Same-Bank Fusion Attribution (Sec 5.1 + Direction C) on the EXACT SAME L3 bank:
       - `samebank_naive_wbf`       : uniform weight=1.0 across all states
       - `samebank_family_eq_wbf`   : equal weight per intervention family
       - `samebank_self_gated_wbf`  : unlabeled geometric-anchor toxic-teacher gating
       - `samebank_corr_glse_wbf`   : shrinkage-covariance GLSE optimal weights (Direction C)
       - `samebank_scale_geom_only` : pure scale+tile+geom views (zero BN/Tent states)
  3. Class-Agnostic Dual-Channel Clustering vs Same-Class WBF Diagnostic (Sec 5.3 + Direction A):
       - Measures how many high-IoU GT objects were DROPPED by same-class WBF due to class
         disagreement, yet RECOVERED into `HighGeo+LowSem (HL)` by class-agnostic geometric clustering!
       - Reports exact precision, recall, and IoU of each regime (`HH`, `HL`, `LH`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch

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
from visage.cross_family import load_trained_cross_family
from visage.v26_primitives import (
    compute_self_consistency_teacher_weights,
    compute_shrinkage_glse_weights,
    dual_channel_class_agnostic_cluster,
    infer_native_multiscale,
    infer_native_tile_2x2,
)
from train_pilot import ground_truth_for
import eval_cross_family_pofa as ECF
import eval_supplements as ES
import eval_visage_v2_breakthrough as V2
import diag_teacher_pool_oracle as DIAG
import audit_p0_res_and_step_control as P0A


L3_FAMILIES = {
    "keep": "orig",
    "geom_hflip": "geom",
    "nat_960": "scale",
    "nat_960_hflip": "scale_geom",
    "nat_1280": "scale",
    "tile_2x2": "tile",
    "phys_sharp": "phys",
    "phys_gamma": "phys",
    "seq_a050": "stat",
    "grad_tent": "grad",
}


def _wbf_same_class_weighted(
    s_dts: dict[str, dict[int, np.ndarray]],
    iids: list[int],
    weights: dict[str, float],
    iou_thr: float = 0.55,
    min_sc: float = 0.05,
) -> dict[int, np.ndarray]:
    active = [k for k in s_dts if weights.get(k, 0.0) > 0.0]
    w_tot = sum(weights[k] for k in active)
    out: dict[int, np.ndarray] = {}
    for iid in iids:
        cands = []
        for st in active:
            arr = s_dts[st].get(iid, np.zeros((0, 6)))
            if arr.shape[0] == 0:
                continue
            sub = arr[arr[:, 4] >= min_sc]
            w = float(weights[st])
            for r in sub:
                cands.append((float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), int(r[5]), st, w))
        if not cands:
            out[iid] = np.zeros((0, 6), dtype=np.float64)
            continue
        cands.sort(key=lambda t: -(t[4] * t[7]))
        clusters = []
        for c in cands:
            bx = np.array(c[:4], dtype=np.float64)
            best_i, best_iou = -1, iou_thr
            for ci, cl in enumerate(clusters):
                if cl["cls"] != c[5] or c[6] in cl["states"]:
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
                    best_i = ci
            if best_i >= 0:
                cl = clusters[best_i]
                cl["states"].add(c[6])
                w_add = c[4] * c[7]
                cl["box"] = (cl["box"] * cl["w_sum"] + bx * w_add) / max(cl["w_sum"] + w_add, 1e-9)
                cl["w_sum"] += w_add
            else:
                clusters.append({"cls": c[5], "states": {c[6]}, "box": bx, "w_sum": c[4] * c[7]})
        rows = []
        for cl in clusters:
            sc = float(cl["w_sum"] / max(w_tot, 1e-9))
            b = cl["box"]
            rows.append([b[0], b[1], b[2], b[3], sc, float(cl["cls"])])
        arr_o = np.asarray(rows, dtype=np.float64)
        arr_o = arr_o[np.argsort(-arr_o[:, 4])[:250]]
        out[iid] = arr_o
    return out


def _gt_oracle_union(
    s_dts: dict[str, dict[int, np.ndarray]],
    iids: list[int],
    gt_by_i: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Offline diagnostic GT-assisted selection over teacher union (upper bound diagnostic ONLY)."""
    out: dict[int, np.ndarray] = {}
    for iid in iids:
        g_arr = gt_by_i.get(iid, np.zeros((0, 5)))
        all_b = [d[iid] for d in s_dts.values() if iid in d and d[iid].shape[0] > 0]
        if not all_b:
            out[iid] = np.zeros((0, 6), dtype=np.float64)
            continue
        pool = np.concatenate(all_b, axis=0)
        if g_arr.shape[0] == 0:
            out[iid] = np.zeros((0, 6), dtype=np.float64)
            continue
        chosen = []
        for gr in g_arr:
            sc_p = pool[np.rint(pool[:, 5]).astype(int) == int(gr[4])]
            if sc_p.shape[0] == 0:
                continue
            xx1 = np.maximum(gr[0], sc_p[:, 0])
            yy1 = np.maximum(gr[1], sc_p[:, 1])
            xx2 = np.minimum(gr[2], sc_p[:, 2])
            yy2 = np.minimum(gr[3], sc_p[:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            ga = (gr[2] - gr[0]) * (gr[3] - gr[1])
            pa = np.maximum(0.0, sc_p[:, 2] - sc_p[:, 0]) * np.maximum(0.0, sc_p[:, 3] - sc_p[:, 1])
            ious = inter / np.maximum(ga + pa - inter, 1e-9)
            bi = int(np.argmax(ious))
            if ious[bi] >= 0.50:
                row = sc_p[bi].copy()
                row[4] = max(float(row[4]), 0.50 + 0.45 * float(ious[bi]))
                chosen.append(row)
        out[iid] = np.asarray(chosen, dtype=np.float64) if chosen else np.zeros((0, 6), dtype=np.float64)
    return out


def _eval_regime_quality(
    regime_per_img: list[np.ndarray],
    gt_by_i: dict[int, np.ndarray],
    same_class_hh_per_img: list[np.ndarray],
) -> dict[str, Any]:
    """Measure geometric precision (class-agnostic IoU>=0.5), semantic precision (same-class IoU>=0.5),
    and how many GT boxes were NOT covered by same-class HH yet ARE covered geometrically by this regime."""
    n_pred = n_geo_tp = n_sem_tp = n_rescued_gt = 0
    for idx, arr in enumerate(regime_per_img):
        iid = idx + 1
        g_arr = gt_by_i.get(iid, np.zeros((0, 5)))
        if arr.shape[0] == 0:
            continue
        n_pred += int(arr.shape[0])
        if g_arr.shape[0] == 0:
            continue
        # Which GTs are already matched by same-class HH?
        sc_hh = same_class_hh_per_img[idx]
        gt_cov_sc = np.zeros(g_arr.shape[0], dtype=bool)
        if sc_hh.shape[0] > 0:
            for gi, gr in enumerate(g_arr):
                sub = sc_hh[np.rint(sc_hh[:, 5]).astype(int) == int(gr[4])]
                if sub.shape[0] == 0:
                    continue
                xx1, yy1 = np.maximum(gr[0], sub[:, 0]), np.maximum(gr[1], sub[:, 1])
                xx2, yy2 = np.minimum(gr[2], sub[:, 2]), np.minimum(gr[3], sub[:, 3])
                inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
                ga = (gr[2] - gr[0]) * (gr[3] - gr[1])
                sa = np.maximum(0.0, sub[:, 2] - sub[:, 0]) * np.maximum(0.0, sub[:, 3] - sub[:, 1])
                if np.max(inter / np.maximum(ga + sa - inter, 1e-9)) >= 0.50:
                    gt_cov_sc[gi] = True

        # Check predictions against GTs
        gt_hit_geo = np.zeros(g_arr.shape[0], dtype=bool)
        for pr in arr:
            xx1, yy1 = np.maximum(pr[0], g_arr[:, 0]), np.maximum(pr[1], g_arr[:, 1])
            xx2, yy2 = np.minimum(pr[2], g_arr[:, 2]), np.minimum(pr[3], g_arr[:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            pa = max(0.0, pr[2] - pr[0]) * max(0.0, pr[3] - pr[1])
            ga = np.maximum(0.0, g_arr[:, 2] - g_arr[:, 0]) * np.maximum(0.0, g_arr[:, 3] - g_arr[:, 1])
            ious = inter / np.maximum(pa + ga - inter, 1e-9)
            bi = int(np.argmax(ious))
            if ious[bi] >= 0.50:
                n_geo_tp += 1
                gt_hit_geo[bi] = True
                if int(round(pr[5])) == int(g_arr[bi, 4]):
                    n_sem_tp += 1
        n_rescued_gt += int((gt_hit_geo & (~gt_cov_sc)).sum())
    return {
        "n_boxes": n_pred,
        "geo_prec_pct": round(100.0 * n_geo_tp / max(n_pred, 1), 2),
        "sem_prec_pct": round(100.0 * n_sem_tp / max(n_pred, 1), 2),
        "rescued_gt_missed_by_samecls": n_rescued_gt,
    }


def run_v26_diagnostic(
    ckpt_path: str,
    dataset_name: str,
    n_eval_imgs: int = 256,
    real_only: bool = True,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    t0 = time.time()
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = list(ds_cfg["classes"])
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    suite = ECF.DATASET_SUITES[dataset_name]

    model, meta = load_trained_cross_family(ckpt_path, device=device, classes_hint=classes)
    family = meta["family"]
    R = int(meta["imgsz"])
    cond = meta["args"].get("condition", "C0_clean")
    is_yolo = family in ("yolo11n", "yolov8n", "yolo11m")
    full_w_snap = V2._snapshot_full_weights(model)

    print(f"\n=== [P1-A V2.6 ORACLE + GLSE + DUALCHAN] {os.path.basename(os.path.dirname(ckpt_path))} ({family} on {dataset_name}, R={R}) ===", flush=True)
    tgt_out: dict[str, Any] = {}

    for tspec in suite["target_specs"]:
        tname = tspec["name"]
        if real_only and tspec.get("bright_scale") is not None:
            continue
        t_rows_all = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["eval_split"])
        t_rows = t_rows_all[:min(n_eval_imgs, len(t_rows_all))]
        ds_t = D.VisageDataset(t_rows, ds_root, cond, train=False, R=R, classes=classes, annotation_loader=ann_loader)
        x_base = torch.stack([ds_t[i]["img"] for i in range(len(ds_t))], 0)
        cbox = S.content_box(int(float(t_rows[0]["width"])), int(float(t_rows[0]["height"])), R)
        imgs, gts = ground_truth_for(ds_t, classes=classes)
        gt_by_i = DIAG._build_gt_by_img(imgs, gts, classes)
        iids = list(range(1, len(t_rows) + 1))

        bs_i = 16 if is_yolo else 8
        ms_bs = 8 if is_yolo else 4

        # --- Build Old L1/L2 bank (640-interp, fixed TV transform) ---
        V2._restore_full_weights(model, full_w_snap)
        dts_keep = V2._infer_all(model, family, nc, R, x_base, device, bs_i)
        dts_hflip = V2._unflip_dets_dict(V2._infer_all(model, family, nc, R, V2._hflip_content_tensor(x_base, cbox), device, bs_i), cbox)
        dts_sharp = V2._infer_all(model, family, nc, R, V2._apply_unsharp_contrast(x_base, cbox, amount=0.65), device, bs_i)
        dts_gamma = V2._infer_all(model, family, nc, R, DIAG._apply_dark_lift_gamma(x_base, cbox, gamma=0.65), device, bs_i)
        dts_old_s125 = DIAG._infer_multiscale_zoom(model, family, nc, R, cbox, x_base, device, scale=1.25, eval_bs=ms_bs)
        dts_old_s150 = DIAG._infer_multiscale_zoom(model, family, nc, R, cbox, x_base, device, scale=1.50, eval_bs=ms_bs) if R >= 480 else None

        full_bn_snap = ES._snapshot_bn_full(model)
        ES.adapt_bn_sequential_online(model, full_bn_snap, x_base[:min(128, len(x_base))], alpha=0.50, device=device, batch_size=16)
        dts_seq50 = V2._infer_all(model, family, nc, R, x_base, device, bs_i)
        V2._restore_full_weights(model, full_w_snap)
        ES.adapt_tent_or_sar_one_shot(model, family, nc, x_base[:min(128, len(x_base))], device, method="tent", batch_size=4)
        dts_tent = V2._infer_all(model, family, nc, R, x_base, device, bs_i)
        V2._restore_full_weights(model, full_w_snap)

        old_bank = {
            "keep": dts_keep, "geom_hflip": dts_hflip, "phys_sharp": dts_sharp,
            "phys_gamma": dts_gamma, "scale_125": dts_old_s125,
            "seq_a050": dts_seq50, "grad_tent": dts_tent,
        }
        if dts_old_s150 is not None:
            old_bank["scale_150"] = dts_old_s150

        # --- Build New L3/L4 bank (TRUE native 960/1280 + 2x2 Tile + dynamic TV transform) ---
        if R >= 480:
            dts_nat960 = infer_native_multiscale(model, family, nc, R, ds_t.rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=False, eval_bs=ms_bs)
            dts_nat960_hf = infer_native_multiscale(model, family, nc, R, ds_t.rows, ds_root, cond, 960, device, use_dynamic_scale=True, hflip=True, eval_bs=ms_bs)
            dts_nat1280 = infer_native_multiscale(model, family, nc, R, ds_t.rows, ds_root, cond, 1280, device, use_dynamic_scale=True, hflip=False, eval_bs=max(2, ms_bs // 2))
            dts_tile = infer_native_tile_2x2(model, family, nc, R, ds_t.rows, ds_root, cond, device, eval_bs=bs_i)
        else:
            # AntMoving R320: native 480 + 640 + 2x2 tile
            dts_nat960 = infer_native_multiscale(model, family, nc, R, ds_t.rows, ds_root, cond, 480, device, use_dynamic_scale=True, hflip=False, eval_bs=bs_i)
            dts_nat960_hf = infer_native_multiscale(model, family, nc, R, ds_t.rows, ds_root, cond, 480, device, use_dynamic_scale=True, hflip=True, eval_bs=bs_i)
            dts_nat1280 = infer_native_multiscale(model, family, nc, R, ds_t.rows, ds_root, cond, 640, device, use_dynamic_scale=True, hflip=False, eval_bs=ms_bs)
            dts_tile = infer_native_tile_2x2(model, family, nc, R, ds_t.rows, ds_root, cond, device, eval_bs=bs_i)

        new_bank = {
            "keep": dts_keep, "geom_hflip": dts_hflip,
            "nat_960": dts_nat960, "nat_960_hflip": dts_nat960_hf,
            "nat_1280": dts_nat1280, "tile_2x2": dts_tile,
            "phys_sharp": dts_sharp, "phys_gamma": dts_gamma,
            "seq_a050": dts_seq50, "grad_tent": dts_tent,
        }

        # 1) 4-Layer Ladder
        old_fam_w = {k: (0.5 if k in ("phys_sharp", "phys_gamma", "scale_125", "scale_150") else 1.0) for k in old_bank}
        l1_dts = _wbf_same_class_weighted(old_bank, iids, old_fam_w)
        l2_or = _gt_oracle_union(old_bank, iids, gt_by_i)
        l4_or = _gt_oracle_union(new_bank, iids, gt_by_i)

        # 2) Controlled Same-Bank Fusion Ablation on exact L3 `new_bank`
        w_naive = {k: 1.0 for k in new_bank}
        fam_cnt: dict[str, int] = {}
        for k in new_bank:
            fm = L3_FAMILIES[k]
            fam_cnt[fm] = fam_cnt.get(fm, 0) + 1
        w_fam_eq = {k: 1.0 / fam_cnt[L3_FAMILIES[k]] for k in new_bank}
        w_gate, gate_diag = compute_self_consistency_teacher_weights(new_bank, iids, anchor_key="keep")
        w_glse_loc, w_glse_cls, glse_meta = compute_shrinkage_glse_weights(new_bank, iids, w_gate, shrink_lam=0.35)
        w_sg_only = {k: (1.0 if k in ("keep", "geom_hflip", "nat_960", "nat_960_hflip", "nat_1280", "tile_2x2") else 0.0) for k in new_bank}

        dts_naive = _wbf_same_class_weighted(new_bank, iids, w_naive)
        dts_fameq = _wbf_same_class_weighted(new_bank, iids, w_fam_eq)
        dts_gated = _wbf_same_class_weighted(new_bank, iids, w_gate)
        dts_glse = _wbf_same_class_weighted(new_bank, iids, w_glse_loc)
        dts_sg = _wbf_same_class_weighted(new_bank, iids, w_sg_only)

        # 3) Dual-Channel Class-Agnostic Clustering Diagnostic (Direction A)
        dc = dual_channel_class_agnostic_cluster(new_bank, iids, w_glse_loc, w_glse_cls, L3_FAMILIES)
        # Same-class HH baseline at identical score threshold for fair rescue comparison
        sc_hh_per_img = [
            dts_glse[iid][dts_glse[iid][:, 4] >= 0.24] if dts_glse[iid].shape[0] > 0 else np.zeros((0, 6))
            for iid in iids
        ]
        dc_qual = {
            "HH": _eval_regime_quality(dc["hh_per_img"], gt_by_i, sc_hh_per_img),
            "HL_loc_only": _eval_regime_quality(dc["hl_per_img"], gt_by_i, sc_hh_per_img),
            "LH_sem_only": _eval_regime_quality(dc["lh_per_img"], gt_by_i, sc_hh_per_img),
        }

        ev = {
            "keep": P0A._eval_dts_ap_and_small_rec(dts_keep, imgs, gts, classes, gt_by_i, R),
            "L1_old_sfdec": P0A._eval_dts_ap_and_small_rec(l1_dts, imgs, gts, classes, gt_by_i, R),
            "L2_old_oracle": P0A._eval_dts_ap_and_small_rec(l2_or, imgs, gts, classes, gt_by_i, R),
            "L3_samebank_naive": P0A._eval_dts_ap_and_small_rec(dts_naive, imgs, gts, classes, gt_by_i, R),
            "L3_samebank_fameq": P0A._eval_dts_ap_and_small_rec(dts_fameq, imgs, gts, classes, gt_by_i, R),
            "L3_samebank_gated": P0A._eval_dts_ap_and_small_rec(dts_gated, imgs, gts, classes, gt_by_i, R),
            "L3_samebank_glse": P0A._eval_dts_ap_and_small_rec(dts_glse, imgs, gts, classes, gt_by_i, R),
            "L3_samebank_scale_geom": P0A._eval_dts_ap_and_small_rec(dts_sg, imgs, gts, classes, gt_by_i, R),
            "L3_dualchan_fused": P0A._eval_dts_ap_and_small_rec(dc["fused_all_dict"], imgs, gts, classes, gt_by_i, R),
            "L4_new_oracle": P0A._eval_dts_ap_and_small_rec(l4_or, imgs, gts, classes, gt_by_i, R),
        }
        tgt_out[tname] = {
            "evals": ev,
            "gate_diag": gate_diag,
            "glse_meta": glse_meta,
            "glse_w_loc": w_glse_loc,
            "glse_w_cls": w_glse_cls,
            "dualchan_counts": dc["counts"],
            "dualchan_regime_quality": dc_qual,
        }
        print(
            f"  [{tname:<14}] keep={ev['keep']['ap50_95']:5.2f} | L1_old={ev['L1_old_sfdec']['ap50_95']:5.2f} L2_or={ev['L2_old_oracle']['ap50_95']:5.2f} | "
            f"L3: naive={ev['L3_samebank_naive']['ap50_95']:5.2f} fam={ev['L3_samebank_fameq']['ap50_95']:5.2f} "
            f"gate={ev['L3_samebank_gated']['ap50_95']:5.2f} glse={ev['L3_samebank_glse']['ap50_95']:5.2f} "
            f"sg={ev['L3_samebank_scale_geom']['ap50_95']:5.2f} dc={ev['L3_dualchan_fused']['ap50_95']:5.2f} | "
            f"L4_or={ev['L4_new_oracle']['ap50_95']:5.2f} (smRec {ev['keep']['recall_small_pct']:.1f}%->{ev['L4_new_oracle']['recall_small_pct']:.1f}%) | "
            f"HL_rescued={dc_qual['HL_loc_only']['rescued_gt_missed_by_samecls']} (geoP={dc_qual['HL_loc_only']['geo_prec_pct']:.1f}%)",
            flush=True,
        )
        del x_base
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "mode": "v26_multiscale_glse_dualchan_diag", "dataset": dataset_name, "family": family,
        "imgsz": R, "ckpt": ckpt_path, "n_eval_imgs": n_eval_imgs,
        "elapsed_sec": round(time.time() - t0, 1), "targets": tgt_out,
    }


def main() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n_eval_imgs", type=int, default=256)
    ap.add_argument("--real_only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_v26_diagnostic(args.ckpt, args.dataset, n_eval_imgs=args.n_eval_imgs, real_only=args.real_only, device=dev)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[SAVED P1-A DIAG] {args.out}", flush=True)


if __name__ == "__main__":
    main()
