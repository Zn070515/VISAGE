#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Desktop Helper (Priority 1C): Measure Actual RTX 4090 Wall-Clock Latency & Peak VRAM
for Frozen POFA-v1 (Offline Setup, Stage-1 Physics Gate, Stage-2 Output Feedback,
and Post-Adaptation Single-Frame Inference).

Zero retraining; runs strictly on existing frozen checkpoints and local datasets.
Writes structured timing/VRAM telemetry to `manuscript/data/desktop_runtime_profile.json`.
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


def main():
    ap = argparse.ArgumentParser(description="Profile actual POFA-v1 wall-clock latency & peak VRAM on desktop GPU.")
    ap.add_argument("--dataset", default="bdd100k", choices=["antmoving", "tirod", "bdd100k"])
    ap.add_argument("--run-dir", default="runs/p2_bdd100k_r640/none_s42")
    ap.add_argument("--n-ref", type=int, default=192)
    ap.add_argument("--n-cal", type=int, default=32)
    ap.add_argument("--n-fb", type=int, default=32)
    ap.add_argument("--n-infer-reps", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(ROOT, "manuscript", "data", "desktop_runtime_profile.json"))
    args = ap.parse_args()

    ck_path = os.path.join(ROOT, args.run_dir, "best.pt") if not os.path.isabs(args.run_dir) else os.path.join(args.run_dir, "best.pt")
    if not os.path.exists(ck_path):
        print(f"ERROR: Checkpoint not found: {ck_path}", file=sys.stderr)
        print("Run this script on the desktop workstation with local runs/ and datasets.", file=sys.stderr)
        sys.exit(1)

    import torch
    from visage import data as D, external as X
    from train_pilot import build_model, ground_truth_for
    from bn_recalib_eval import CachedTensorViewDataset, exact_stats_multi_layer_single_pass
    import prbn_gate0 as P
    import exp4_output_feedback as E4
    import exp5_blind_validation as E5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_cfg = X.resolve_dataset(args.dataset, ROOT)
    classes = ds_cfg["classes"]
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]

    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 640))
    condition = ck_args.get("condition", "rgb_full")

    model = build_model(nc, ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    ckpt_bn = P._ckpt_bn_state(model, E5.OBS_LAYERS)

    src_split = "calib_day" if args.dataset == "bdd100k" else "val"
    tgt_split = "calib_night" if args.dataset == "bdd100k" else ("venue_high" if args.dataset == "tirod" else "venue_exploratory")
    src_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=src_split), key=lambda r: r["image_id"])
    tgt_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tgt_split), key=lambda r: r["image_id"])

    ref_rows = src_rows[:args.n_ref]
    sfb_rows = src_rows[args.n_ref:args.n_ref + args.n_fb]
    tcal_rows = tgt_rows[:args.n_cal]
    tfb_rows = tgt_rows[args.n_cal:args.n_cal + args.n_fb]

    x_ref = CachedTensorViewDataset(ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=4).arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(ref_rows, R)
    _, gts_ref = ground_truth_for(ref_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    x_sfb = CachedTensorViewDataset(sfb_rows, ds_root, condition, R, brightness_scale=1.0, workers=4).arr.to(torch.float32) / 255.0
    x_tcal = CachedTensorViewDataset(tcal_rows, ds_root, condition, R, brightness_scale=1.0, workers=4).arr.to(torch.float32) / 255.0
    x_tfb = CachedTensorViewDataset(tfb_rows, ds_root, condition, R, brightness_scale=1.0, workers=4).arr.to(torch.float32) / 255.0

    # Warmup GPU
    with torch.no_grad():
        _ = model(x_tcal[:2].to(device))
    _sync_cuda(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 1. Offline source setup (one-time per checkpoint)
    t0 = time.perf_counter()
    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, E5.OBS_LAYERS, batch_size=32)
    src_state = P._stats_to_state(src_stats, E5.OBS_LAYERS)
    W_fisher = P._fisher_weights(src_stats, E5.OBS_LAYERS, "fisher")
    W_joint = P._stack_layers(W_fisher, E5.OBS_LAYERS)
    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, E5.OBS_LAYERS, batch_size=32)
    B_raw_phys, _, _ = P._compute_semantic_confounder_raw(model, x_ref, m_ref, ref_rows, gts_ref, classes, device, E5.OBS_LAYERS, batch_size=32)
    A3_phys = {ln: A_phys[ln][:, E5.AX3] for ln in E5.OBS_LAYERS}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, E5.OBS_LAYERS)
    QB_joint, _ = P._orthonormal_basis(W_joint[:, None] * P._stack_layers(B_raw_phys, E5.OBS_LAYERS), energy=0.90, max_rank=8)
    _sync_cuda(device)
    t_offline_s = time.perf_counter() - t0

    # 2. Online Stage 1 (target calibration + physics gate)
    t1 = time.perf_counter()
    action_deltas, phys = E5.build_action_deltas_and_physics(
        model, ckpt_bn, x_tcal, src_state, W_fisher, W_joint,
        A_phys, A3_phys, A3_joint_w, B_raw_phys, QB_joint, device, batch_size=32,
    )
    _sync_cuda(device)
    t_stage1_s = time.perf_counter() - t1

    # 3. Online Stage 2 (pool A5 forward passes on x_tfb + x_sfb — deployment path only, no hflip/bright)
    t2 = time.perf_counter()
    P._restore_bn(model, ckpt_bn)
    _ = E4.infer_dets_list(model, x_tfb, R, nc, device, batch_size=32)
    _ = E4.infer_dets_list(model, x_sfb, R, nc, device, batch_size=32)
    for aname in E5.COMPACT_POOL:
        if aname == "keep":
            continue
        P._apply_state_delta(model, ckpt_bn, action_deltas[aname])
        _ = E4.infer_dets_list(model, x_tfb, R, nc, device, batch_size=32)
        _ = E4.infer_dets_list(model, x_sfb, R, nc, device, batch_size=32)
    P._restore_bn(model, ckpt_bn)
    _sync_cuda(device)
    t_stage2_s = time.perf_counter() - t2

    # 4. Post-adaptation single-frame inference latency (frozen weights, batch=1)
    x1 = x_tcal[:1].to(device)
    _sync_cuda(device)
    t3 = time.perf_counter()
    with torch.no_grad():
        for _ in range(args.n_infer_reps):
            _ = model(x1)
    _sync_cuda(device)
    t_single_ms = (time.perf_counter() - t3) * 1000.0 / args.n_infer_reps
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    telemetry = {
        "dataset": args.dataset,
        "run_dir": args.run_dir,
        "imgsz": R,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "n_ref": args.n_ref,
        "n_cal": args.n_cal,
        "n_fb": args.n_fb,
        "offline_setup_s": round(t_offline_s, 3),
        "online_stage1_physics_s": round(t_stage1_s, 3),
        "online_stage2_feedback_a5_s": round(t_stage2_s, 3),
        "online_total_if_stage1_passes_s": round(t_stage1_s + t_stage2_s, 3),
        "post_adapt_single_frame_ms": round(t_single_ms, 3),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(telemetry, f, indent=2)
    print(json.dumps(telemetry, indent=2))


if __name__ == "__main__":
    main()
