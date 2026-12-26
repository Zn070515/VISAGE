#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Desktop Runtime & Peak VRAM Profiler for Frozen POFA-v1 (v2 — Fixed Imports, Path & Semantics).

Fixes all Round-4 audit findings:
  1. Uses actual repo modules (`bdd100k_eval_suite.CachedTensorViewDataset` and
     `bn_safety_observables.exact_stats_multi_layer_single_pass`).
  2. Default checkpoint matches actual repo directory (`runs/p2_bdd100k_r640/pre640_none_s42`).
  3. Reuses the exact frozen deterministic sampling protocol from `exp5_blind_validation.py`.
  4. Separately profiles:
       (a) One-time offline source setup (N_ref=192: empirical stats, 5-ax Jacobian A, nuisance Q_B),
       (b) Online Path A — Stage-1 physics gate ONLY (early exit, NO candidate/std_seq construction),
       (c) Online Path B — Stage-1 pass + candidate construction (incl. std_seq) + Stage-2 pool A5
           inference + actual proxy metric computation + `select_pofa_v1` decision,
       (d) Online Path C — Fixed equal-target-budget N=64 single-shot BN interpolation (`a025`),
       (e) Post-adaptation single-frame latency measured on the ACTUALLY APPLIED adapted BN state
           (NOT after `_restore_bn`!), separating raw `model(x)` forward vs. full forward + NMS.
  5. Resets and records per-stage peak CUDA VRAM (`torch.cuda.reset_peak_memory_stats`) and supports
     `--require-cuda` to prevent silent CPU timing.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _sync_cuda(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak_vram(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device) -> float:
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        return round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    return 0.0


def _compute_physics_only(model, ckpt_bn, x_tcal, src_state, W_fisher, W_joint,
                          A_phys, A3_joint_w, B_raw_phys, QB_joint,
                          device, batch_size: int = 32):
    """Exact Stage-1 physics gate computation ONLY (no std_seq pass, no candidate deltas)."""
    import prbn_gate0 as P
    import exp5_blind_validation as E5
    from bn_safety_observables import exact_stats_multi_layer_single_pass

    P._restore_bn(model, ckpt_bn)
    tgt_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, E5.OBS_LAYERS, batch_size=batch_size)
    tgt_state = P._stats_to_state(tgt_stats, E5.OBS_LAYERS)
    d_pool_phys = {ln: tgt_state[ln] - src_state[ln] for ln in E5.OBS_LAYERS}
    d_ckpt_phys = {ln: tgt_state[ln] - ckpt_bn[ln][2] for ln in E5.OBS_LAYERS}
    d_joint_w = W_joint * P._stack_layers(d_pool_phys, E5.OBS_LAYERS)

    lolo = {}
    for hold_ln in E5.OBS_LAYERS:
        obs_other = [ln for ln in E5.OBS_LAYERS if ln != hold_ln]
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

    u_3ax_obl = P._solve_inversion(A3_joint_w, QB_joint, d_joint_w, use_oblique=True, lam_rel=0.05)
    C_m1 = ckpt_bn["model.1.bn"][0].shape[0]
    phys = {
        "min_lolo_cos": round(float(min(lolo.values())), 4),
        "lolo_by_layer": lolo,
        "lvr_m1_signed": round(float(d_ckpt_phys["model.1.bn"][C_m1:].mean()), 4),
        "u_3ax_obl": [round(float(v), 4) for v in u_3ax_obl.tolist()],
        "u_exp_abs": round(float(abs(u_3ax_obl[0])), 4),
    }
    return phys, d_ckpt_phys, u_3ax_obl


def _build_candidates_after_stage1(model, ckpt_bn, x_tcal, d_ckpt_phys, A3_phys, u_3ax_obl,
                                   device, batch_size: int = 32):
    """Build pool A5 candidate deltas ONLY after Stage 1 passes (includes std_seq pass)."""
    import prbn_gate0 as P
    import exp5_blind_validation as E5
    from bn_safety_observables import exact_stats_multi_layer_single_pass

    P._apply_state_delta(model, ckpt_bn, {"model.1.bn": d_ckpt_phys["model.1.bn"]})
    seq_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, E5.OBS_LAYERS, batch_size=batch_size)
    seq_state = P._stats_to_state(seq_stats, E5.OBS_LAYERS)
    d2_seq = seq_state["model.2.cv1.bn"] - ckpt_bn["model.2.cv1.bn"][2]
    P._restore_bn(model, ckpt_bn)

    d_std_multi = {"model.1.bn": d_ckpt_phys["model.1.bn"], "model.2.cv1.bn": d_ckpt_phys["model.2.cv1.bn"]}
    return {
        "keep": {},
        "m1_m2_interp_a025": {ln: 0.25 * d_std_multi[ln] for ln in d_std_multi},
        "m1_m2_interp_a050": {ln: 0.50 * d_std_multi[ln] for ln in d_std_multi},
        "m1_m2_std_seq": {"model.1.bn": d_ckpt_phys["model.1.bn"], "model.2.cv1.bn": d2_seq},
        "m1_m2_prbn_3ax_obl": {"model.1.bn": A3_phys["model.1.bn"] @ u_3ax_obl,
                               "model.2.cv1.bn": A3_phys["model.2.cv1.bn"] @ u_3ax_obl},
    }


def _compute_deployment_feedback(model, ckpt_bn, action_deltas, x_tfb, x_sfb,
                                 W_fisher, R, nc, device, batch_size: int = 32):
    """Run ONLY the deployment-required Stage-2 feedback passes (no diagnostic hflip/bright)
    and compute the exact 4 POFA-v1 output proxies + Fisher norm."""
    import prbn_gate0 as P
    import exp4_output_feedback as E4
    import exp5_blind_validation as E5

    P._restore_bn(model, ckpt_bn)
    tgt_base = E4.infer_dets_list(model, x_tfb, R, nc, device, batch_size=batch_size)
    src_base = E4.infer_dets_list(model, x_sfb, R, nc, device, batch_size=batch_size)

    fb_by_action = {}
    for aname in E5.COMPACT_POOL:
        delta = action_deltas[aname]
        if aname == "keep":
            tgt_act, src_act = tgt_base, src_base
            fnorm = 0.0
        else:
            P._apply_state_delta(model, ckpt_bn, delta)
            tgt_act = E4.infer_dets_list(model, x_tfb, R, nc, device, batch_size=batch_size)
            src_act = E4.infer_dets_list(model, x_sfb, R, nc, device, batch_size=batch_size)
            fnorm = float(np.sqrt(sum(float(np.sum((W_fisher[ln] * dv) ** 2)) for ln, dv in delta.items())))
        P._restore_bn(model, ckpt_bn)

        # Compute exact deployment proxies matching exp4_output_feedback.py verbatim (no hflip/bright)
        def _filt(arr, thr):
            return arr[arr[:, 4] >= thr] if arr.shape[0] > 0 else arr

        ret25_num = ret25_den = ret10_num = ret10_den = 0
        uncond_deltas = []
        n_b005 = n_a005 = 0
        for bd, ad in zip(tgt_base, tgt_act):
            bd25, ad25 = _filt(bd, 0.25), _filt(ad, 0.25)
            bd10, ad10 = _filt(bd, 0.10), _filt(ad, 0.10)
            ad05 = _filt(ad, 0.05)
            n_b005 += int(_filt(bd, 0.05).shape[0])
            n_a005 += int(ad05.shape[0])
            p25, _ = E4.greedy_match_same_class(bd25, ad25, iou_thr=0.5)
            ret25_num += len(p25); ret25_den += bd25.shape[0]
            p10, _ = E4.greedy_match_same_class(bd10, ad10, iou_thr=0.5)
            ret10_num += len(p10); ret10_den += bd10.shape[0]
            p10_full, _ = E4.greedy_match_same_class(bd10, ad05, iou_thr=0.5)
            mmap = {ri: float(ad05[cj, 4]) for ri, cj, _ in p10_full}
            for ri in range(bd10.shape[0]):
                uncond_deltas.append(mmap.get(ri, 0.0) - float(bd10[ri, 4]))

        sret_num = sret_den = 0
        for sbd, sad in zip(src_base, src_act):
            sbd25, sad25 = _filt(sbd, 0.25), _filt(sad, 0.25)
            sp, _ = E4.greedy_match_same_class(sbd25, sad25, iou_thr=0.5)
            sret_num += len(sp); sret_den += sbd25.shape[0]

        tgt_ret_025 = ret25_num / max(ret25_den, 1) if ret25_den > 0 else 1.0
        tgt_ret_010 = ret10_num / max(ret10_den, 1) if ret10_den > 0 else 1.0
        tgt_ret_eff = tgt_ret_010 if ret25_den < 5 else tgt_ret_025
        src_ret_025 = sret_num / max(sret_den, 1) if sret_den > 0 else 1.0
        det_ratio_005 = (n_a005 + 1.0) / (n_b005 + 1.0)
        uncond_sd = float(np.median(uncond_deltas)) if uncond_deltas else 0.0
        fb_by_action[aname] = {
            "tgt_ret_eff": round(float(tgt_ret_eff), 4),
            "src_ret_025": round(float(src_ret_025), 4),
            "det_ratio_005": round(float(det_ratio_005), 4),
            "uncond_score_delta": round(float(uncond_sd), 4),
            "fisher_norm": round(float(fnorm), 4),
        }
    return fb_by_action


def main():
    ap = argparse.ArgumentParser(description="Profile actual POFA-v1 wall-clock latency & per-stage peak VRAM on GPU.")
    ap.add_argument("--dataset", default="bdd100k", choices=["antmoving", "tirod", "bdd100k"])
    ap.add_argument("--run-dir", default="runs/p2_bdd100k_r640/pre640_none_s42")
    ap.add_argument("--n-ref", type=int, default=192)
    ap.add_argument("--n-cal", type=int, default=32)
    ap.add_argument("--n-fb", type=int, default=32)
    ap.add_argument("--protocol-seed", type=int, default=20261218)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-infer-reps", type=int, default=100)
    ap.add_argument("--require-cuda", action="store_true", help="Abort if CUDA GPU is unavailable.")
    ap.add_argument("--out", default=os.path.join(ROOT, "manuscript", "data", "desktop_runtime_profile.json"))
    args = ap.parse_args()

    ck_path = os.path.join(ROOT, args.run_dir, "best.pt") if not os.path.isabs(args.run_dir) else os.path.join(args.run_dir, "best.pt")
    if not os.path.exists(ck_path):
        print(f"ERROR: Checkpoint not found: {ck_path}", file=sys.stderr)
        sys.exit(1)

    import torch
    if args.require_cuda and not torch.cuda.is_available():
        print("ERROR: --require-cuda specified but no CUDA GPU detected.", file=sys.stderr)
        sys.exit(2)

    from ultralytics.utils.nms import non_max_suppression
    from visage import data as D, external as X, sampling as S
    from train_pilot import build_model, ground_truth_for
    from bdd100k_eval_suite import CachedTensorViewDataset
    from bn_safety_observables import exact_stats_multi_layer_single_pass
    import bn_recalibration as BN
    import prbn_gate0 as P
    import exp4_output_feedback as E4
    import exp5_blind_validation as E5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_cfg = X.resolve_dataset(args.dataset, ROOT)
    classes = ds_cfg["classes"]
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    group_map = E4._load_group_map(ds_cfg["split_csv"])

    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 640))
    condition = ck_args.get("condition", "rgb_full")

    model = build_model(nc, ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ckpt_bn = P._ckpt_bn_state(model, E5.OBS_LAYERS)

    # Exact frozen Exp 5 sampling protocol
    src_split = "calib_day" if args.dataset == "bdd100k" else "val"
    all_src_ref = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=src_split),
                         key=lambda r: r["image_id"])
    perm_s = np.random.default_rng(args.protocol_seed).permutation(len(all_src_ref))
    n_ref = min(args.n_ref, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])

    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(src_ref_rows, R)
    _, gts_ref = ground_truth_for(src_ref_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)

    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ho = ds_ho.arr.to(torch.float32) / 255.0
    sfb_idx = sorted(np.random.default_rng(args.protocol_seed + 505).choice(x_ho.shape[0], size=min(args.n_fb, x_ho.shape[0]), replace=False).tolist())
    x_sfb = x_ho[sfb_idx]

    # Build TWO real target batches under the frozen protocol:
    #   (1) a pass-gate photometric shift (dark035_warm on BDD, or venue on AntMoving)
    #   (2) a reject-gate shift (calib_night on BDD, or venue_high on TiROD)
    if args.dataset == "bdd100k":
        W0, H0 = int(float(src_ho_rows[0]["width"])), int(float(src_ho_rows[0]["height"]))
        g0 = S.letterbox_geometry(W0, H0, R)
        cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])
        x_pass_pool = E5.apply_compound_stress_u8(ds_ho.arr, cbox, "dark035_warm", base_seed=20261225, workers=8)
        pass_rows = src_ho_rows
        night_all = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="calib_night"),
                           key=lambda r: r["image_id"])
        reject_rows = P._sample_deterministic(night_all, min(256, len(night_all)), args.protocol_seed)
        x_reject_pool = CachedTensorViewDataset(reject_rows, ds_root, condition, R, brightness_scale=1.0, workers=8).arr.to(torch.float32) / 255.0
    else:
        tgt_split = "venue_exploratory" if args.dataset == "antmoving" else "venue_high"
        full_t = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tgt_split),
                        key=lambda r: r["image_id"])
        cal_pool, _, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=args.protocol_seed, calib_frac=0.5)
        pass_rows = P._sample_deterministic(cal_pool, min(256, len(cal_pool)), args.protocol_seed)
        x_pass_pool = CachedTensorViewDataset(pass_rows, ds_root, condition, R, brightness_scale=1.0, workers=8).arr.to(torch.float32) / 255.0
        reject_rows, x_reject_pool = pass_rows, x_pass_pool

    def _split_cal_fb(x_pool, pool_rows):
        n_p = x_pool.shape[0]
        main_idx = sorted(np.random.default_rng(args.protocol_seed + 13).choice(n_p, size=min(args.n_cal, n_p), replace=False).tolist())
        fb_idx, _, _ = E4.select_disjoint_feedback_indices(
            pool_rows, main_idx, group_map, args.n_fb, np.random.default_rng(args.protocol_seed + 713)
        )
        return x_pool[main_idx], x_pool[fb_idx], x_pool[sorted(main_idx + fb_idx)]

    x_tcal_pass, x_tfb_pass, x_tcal64_pass = _split_cal_fb(x_pass_pool, pass_rows)
    x_tcal_rej, _, _ = _split_cal_fb(x_reject_pool, reject_rows)

    # Warmup GPU
    with torch.no_grad():
        _ = model(x_tcal_pass[:2].to(device))
    _sync_cuda(device)

    # --- 1. Offline source setup (one-time per checkpoint; count actual image forwards via pre-hook) ---
    fwd_counter = [0]
    def _count_hook(_mod, inp):
        if inp and hasattr(inp[0], "shape"):
            fwd_counter[0] += int(inp[0].shape[0])
    hk = model.register_forward_pre_hook(_count_hook)
    _reset_peak_vram(device)
    t0 = time.perf_counter()
    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, E5.OBS_LAYERS, batch_size=args.batch_size)
    src_state = P._stats_to_state(src_stats, E5.OBS_LAYERS)
    W_fisher = P._fisher_weights(src_stats, E5.OBS_LAYERS, "fisher")
    W_joint = P._stack_layers(W_fisher, E5.OBS_LAYERS)
    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, E5.OBS_LAYERS, batch_size=args.batch_size)
    fwd_after_A = fwd_counter[0]
    B_raw_phys, _, _ = P._compute_semantic_confounder_raw(model, x_ref, m_ref, src_ref_rows, gts_ref, classes, device, E5.OBS_LAYERS, batch_size=args.batch_size)
    fwd_after_B = fwd_counter[0]
    A3_phys = {ln: A_phys[ln][:, E5.AX3] for ln in E5.OBS_LAYERS}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, E5.OBS_LAYERS)
    QB_joint, _ = P._orthonormal_basis(W_joint[:, None] * P._stack_layers(B_raw_phys, E5.OBS_LAYERS), energy=0.90, max_rank=8)
    _sync_cuda(device)
    hk.remove()
    t_offline_s = time.perf_counter() - t0
    vram_offline = _peak_vram_mb(device)

    # --- 2. Online Path A: Stage-1 early exit (physics gate ONLY, no std_seq / Stage 2) ---
    _reset_peak_vram(device)
    t1 = time.perf_counter()
    phys_rej, _, _ = _compute_physics_only(
        model, ckpt_bn, x_tcal_rej, src_state, W_fisher, W_joint,
        A_phys, A3_joint_w, B_raw_phys, QB_joint, device, batch_size=args.batch_size,
    )
    P._restore_bn(model, ckpt_bn)
    _sync_cuda(device)
    t_stage1_early_exit_s = time.perf_counter() - t1
    vram_stage1 = _peak_vram_mb(device)

    # --- 3. Online Path B: Stage-1 pass + candidate build + Stage-2 feedback + select_pofa_v1 ---
    _reset_peak_vram(device)
    t2_s1 = time.perf_counter()
    phys_pass, d_ckpt_pass, u3_pass = _compute_physics_only(
        model, ckpt_bn, x_tcal_pass, src_state, W_fisher, W_joint,
        A_phys, A3_joint_w, B_raw_phys, QB_joint, device, batch_size=args.batch_size,
    )
    _sync_cuda(device)
    t_pass_s1_only = time.perf_counter() - t2_s1

    t2_cand = time.perf_counter()
    deltas_a5 = _build_candidates_after_stage1(
        model, ckpt_bn, x_tcal_pass, d_ckpt_pass, A3_phys, u3_pass, device, batch_size=args.batch_size
    )
    _sync_cuda(device)
    t_cand_build_s = time.perf_counter() - t2_cand

    t2_fb = time.perf_counter()
    fb_a5 = _compute_deployment_feedback(
        model, ckpt_bn, deltas_a5, x_tfb_pass, x_sfb, W_fisher, R, nc, device, batch_size=args.batch_size
    )
    chosen_action = E5.select_pofa_v1(phys_pass, fb_a5, mode="pofa_v1")
    if chosen_action == "keep":
        P._restore_bn(model, ckpt_bn)
    else:
        P._apply_state_delta(model, ckpt_bn, deltas_a5[chosen_action])
    _sync_cuda(device)
    t_stage2_fb_select_s = time.perf_counter() - t2_fb
    vram_stage2 = _peak_vram_mb(device)

    # --- 4. Post-adaptation single-frame inference on the ACTUALLY APPLIED adapted BN state ---
    # (If chosen_action happened to be keep on a dataset, apply a025 only if explicitly noted; never call _restore_bn first!)
    x1 = x_tcal_pass[:1].to(device)
    _reset_peak_vram(device)
    t3_fwd = time.perf_counter()
    with torch.no_grad():
        for _ in range(args.n_infer_reps):
            _ = model(x1)
    _sync_cuda(device)
    t_single_fwd_ms = (time.perf_counter() - t3_fwd) * 1000.0 / args.n_infer_reps

    t3_full = time.perf_counter()
    with torch.no_grad():
        for _ in range(args.n_infer_reps):
            out = model(x1)
            out = out[0] if isinstance(out, (list, tuple)) else out
            _ = non_max_suppression(out, conf_thres=0.05, iou_thres=0.7, max_det=300, nc=nc)
    _sync_cuda(device)
    t_single_full_ms = (time.perf_counter() - t3_full) * 1000.0 / args.n_infer_reps
    vram_infer = _peak_vram_mb(device)

    # --- 5. Online Path C: Fixed N=64 single-shot BN interpolation (`n64_a025`) ---
    _reset_peak_vram(device)
    t4 = time.perf_counter()
    P._restore_bn(model, ckpt_bn)
    s64 = exact_stats_multi_layer_single_pass(model, x_tcal64_pass, device, E5.OBS_LAYERS, batch_size=args.batch_size)
    st64 = P._stats_to_state(s64, E5.OBS_LAYERS)
    d64 = {ln: 0.25 * (st64[ln] - ckpt_bn[ln][2]) for ln in ("model.1.bn", "model.2.cv1.bn")}
    P._apply_state_delta(model, ckpt_bn, d64)
    _sync_cuda(device)
    t_fixed_n64_s = time.perf_counter() - t4
    vram_fixed_n64 = _peak_vram_mb(device)
    P._restore_bn(model, ckpt_bn)

    telemetry = {
        "dataset": args.dataset,
        "run_dir": args.run_dir,
        "imgsz": R,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "protocol_seed": args.protocol_seed,
        "n_ref": n_ref,
        "n_cal": args.n_cal,
        "n_fb": args.n_fb,
        "batch_size": args.batch_size,
        "stages": {
            "offline_setup": {
                "wall_s": round(t_offline_s, 3),
                "peak_vram_mb": vram_offline,
                "forward_passes_src_and_A": fwd_after_A,
                "forward_passes_nuisance_B": fwd_after_B - fwd_after_A,
                "forward_passes_total": fwd_after_B,
            },
            "online_path_A_stage1_early_exit": {
                "wall_s": round(t_stage1_early_exit_s, 3),
                "peak_vram_mb": vram_stage1,
                "forward_passes": args.n_cal,
                "physics_summary": phys_rej,
            },
            "online_path_B_stage1_plus_stage2_full": {
                "stage1_physics_s": round(t_pass_s1_only, 3),
                "candidate_build_incl_std_seq_s": round(t_cand_build_s, 3),
                "stage2_feedback_and_select_s": round(t_stage2_fb_select_s, 3),
                "total_wall_s": round(t_pass_s1_only + t_cand_build_s + t_stage2_fb_select_s, 3),
                "peak_vram_mb": vram_stage2,
                "forward_passes": 2 * args.n_cal + 5 * 2 * args.n_fb,
                "chosen_action": chosen_action,
                "physics_summary": phys_pass,
            },
            "online_path_C_fixed_n64_interp_a025": {
                "wall_s": round(t_fixed_n64_s, 3),
                "peak_vram_mb": vram_fixed_n64,
                "forward_passes": args.n_cal + args.n_fb,
            },
            "post_adaptation_single_frame_inference": {
                "active_bn_state": chosen_action,
                "raw_model_forward_ms": round(t_single_fwd_ms, 3),
                "full_forward_plus_nms_ms": round(t_single_full_ms, 3),
                "peak_vram_mb": vram_infer,
                "n_reps": args.n_infer_reps,
            },
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(telemetry, f, indent=2)
    print(json.dumps(telemetry, indent=2))


if __name__ == "__main__":
    main()
