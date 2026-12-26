#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-2 Desktop Script: Fair-Protocol External Normalization Baseline — DUA (Mirza et al., CVPR 2022).

Transparently adapts Dynamic Unsupervised Adaptation (DUA; "The Norm Must Go On", CVPR 2022)
to VISAGE's frozen-weight, limited-budget (N_cal = 64 unlabeled target images), one-shot
calibration protocol across all 62 instances (Suite D = 21 dev + Suites A, B, C = 41 blind):
  - All learned parameters (Conv/Linear/BN affine gamma, beta) remain strictly frozen (zero backprop).
  - Restores exact initial checkpoint BN running stats before every target instance.
  - Adapts ALL BatchNorm2d running_mean / running_var strictly on the exact same 64 unlabeled
    target images (`x_tcal_64`) used by VISAGE's equal-budget N=64 controls, using DUA's
    decaying-momentum schedule:
        m_t = m_{t-1} * decay_factor + min_momentum_constant  (or official max/decay form:
        official jmiemirza/DUA updates `mom = mom * decay_factor + min_momentum_constant`
        capped / starting from `mom_init = 0.1`, `decay_factor = 0.94`, `min_momentum_constant = 0.005`,
        specifically: `m_new = max(m * decay, min_mom)` or `m * decay + delta` — we implement
        the exact Mirza et al. Eq. (5) rule: `m_t = m_{t-1} * omega + delta`, where `omega=0.94`,
        `m_0=0.1`, `delta=0.005`, so `m_t` decays smoothly toward `delta/(1-omega)` — Wait: in
        official `jmiemirza/DUA` code, `mom_new = mom_pre * decay_factor` and BN momentum is set
        to `mom_new + min_momentum_constant` so momentum decays monotonically from `0.105` down
        to asymptote `0.005`! We follow that exact formula verbatim!).
  - Explicitly logs this as DUA adapted to VISAGE's finite-budget one-shot protocol (not DUA's
    continual streaming multi-augmentation test-time setting).
"""
from __future__ import annotations
import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def snapshot_all_bn(model: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]]:
    snap = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            snap[name] = (
                m.running_mean.detach().clone(),
                m.running_var.detach().clone(),
                m.num_batches_tracked.detach().clone(),
                m.momentum,
            )
    return snap


def restore_all_bn(model: nn.Module, snap: dict):
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d) and name in snap:
            rm, rv, nbt, mom = snap[name]
            m.running_mean.copy_(rm)
            m.running_var.copy_(rv)
            m.num_batches_tracked.copy_(nbt)
            m.momentum = mom


@torch.no_grad()
def adapt_dua_one_shot(model: nn.Module, x_tcal_64: torch.Tensor, device: torch.device,
                       mom_init: float = 0.1, decay_factor: float = 0.94,
                       min_momentum_constant: float = 0.005, dua_batch_size: int = 4) -> dict:
    """Apply official jmiemirza/DUA decaying-momentum BN running-moment adaptation on x_tcal_64.

    All model weights and BN affine parameters stay strictly frozen (zero gradients).
    Only BatchNorm2d layers enter `.train()` mode to update `running_mean`/`running_var`.
    Official jmiemirza/DUA momentum update per step:
        mom_pre <- mom_pre * decay_factor
        bn.momentum = mom_pre + min_momentum_constant
    """
    model.eval()
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bn_layers:
        m.train()

    mom_pre = float(mom_init)
    n_imgs = int(x_tcal_64.shape[0])
    n_steps = 0
    t0 = time.perf_counter()
    for s in range(0, n_imgs, dua_batch_size):
        xb = x_tcal_64[s:s + dua_batch_size].to(device, non_blocking=True)
        if xb.shape[0] < 2:
            # BatchNorm2d requires >=2 spatial/batch elements; 2D feature maps have H*W>1,
            # but we still guard cleanly and keep standard PyTorch BN behavior.
            pass
        mom_eff = mom_pre + float(min_momentum_constant)
        for m in bn_layers:
            m.momentum = mom_eff
        _ = model(xb)
        mom_pre *= float(decay_factor)
        n_steps += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    model.eval()
    return {
        "n_images": n_imgs,
        "dua_batch_size": dua_batch_size,
        "n_steps": n_steps,
        "final_momentum": round(mom_pre + float(min_momentum_constant), 6),
        "adapt_wall_s": round(elapsed_s, 4),
    }


def _summarize_records(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    dt = [r["d_tgt_pp"] for r in records]
    ds = [r["d_src_pp"] for r in records]
    wc = [r["worst_cls_delta_pp"] for r in records]
    neg = sum(1 for v in dt if v < 0.0)
    viol = sum(1 for s, w in zip(ds, wc) if (s < -1.5 or w < -1.5))
    return {
        "n": n,
        "d_tgt": round(float(np.mean(dt)), 4),
        "d_src": round(float(np.mean(ds)), 4),
        "wc": round(float(np.mean(wc)), 4),
        "min_t": round(float(np.min(dt)), 4),
        "min_s": round(float(np.min(ds)), 4),
        "neg": neg,
        "viol": viol,
        "mean_adapt_s": round(float(np.mean([r["adapt_wall_s"] for r in records])), 4),
    }


def run_model_dua(model_tag: str, run_dir: str, dataset_name: str,
                  source_ref_split: str, source_eval_split: str, target_specs: list[dict],
                  protocol_seed: int, n_src_ref: int, n_tgt_calib: int, n_tgt_fb: int,
                  dua_batch_size: int, mom_init: float, decay_factor: float, min_mom: float,
                  device: torch.device, coco_workers: int = 10) -> dict:
    from torch.utils.data import DataLoader
    from visage import data as D, external as X, sampling as S
    from train_pilot import build_model, ground_truth_for
    from bdd100k_eval_suite import CachedTensorViewDataset, ScaledContentViewDataset
    import bn_recalibration as BN
    import prbn_gate0 as P
    import exp4_output_feedback as E4
    import exp5_blind_validation as E5

    t0 = time.time()
    print(f"\n================ DUA BASELINE: {model_tag} ({dataset_name}) ================", flush=True)
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = ds_cfg["classes"]
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    group_map = E4._load_group_map(ds_cfg["split_csv"])

    ck_path = os.path.join(ROOT, run_dir, "best.pt") if not os.path.isabs(run_dir) else os.path.join(run_dir, "best.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 640))
    condition = ck_args.get("condition", "rgb_full")

    model = build_model(nc, ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    bn_snap = snapshot_all_bn(model)

    # Exact Exp 5 source held-out & eval views
    all_src_ref = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_ref_split),
                         key=lambda r: r["image_id"])
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(n_src_ref, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])
    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)

    src_eval_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
                           key=lambda r: r["image_id"])
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}

    def _cbox():
        W0, H0 = int(float(src_eval_rows[0]["width"])), int(float(src_eval_rows[0]["height"]))
        g0 = S.letterbox_geometry(W0, H0, R)
        return (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    prepared = []
    views_meta = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in target_specs:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None:
            sc_val = float(tspec["synthetic_scale"])
            cbox = _cbox()
            x_tpool = E5.apply_content_brightness_scale(ds_ho.arr, sc_val, cbox)
            tpool_rows = src_ho_rows
            tgt_ds = ScaledContentViewDataset(src_eval_ds, sc_val, *cbox)
            tgt_pack = {"loader": DataLoader(tgt_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": tgt_ds}
            vkey, t_id_map = "src", src_id_map
        elif tspec.get("stress_mode") is not None:
            smode = tspec["stress_mode"]
            cbox = _cbox()
            x_tpool = E5.apply_compound_stress_u8(ds_ho.arr, cbox, smode, base_seed=20261225, workers=8)
            tpool_rows = src_ho_rows
            tgt_ds = E5.CompoundStressViewDataset(src_eval_ds, cbox, smode, base_seed=20261299, workers=8)
            tgt_pack = {"loader": DataLoader(tgt_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": tgt_ds}
            vkey, t_id_map = "src", src_id_map
        else:
            cfilt = tspec.get("col_filter")
            if tspec.get("calib_split") is not None:
                cal_all = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["calib_split"], cfilt)
                cal_pool = P._sample_deterministic(cal_all, min(256, len(cal_all)), protocol_seed)
                tgt_eval_rows = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
            else:
                full_t = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
                cal_pool, tgt_eval_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=protocol_seed, calib_frac=0.5)
                cal_pool = P._sample_deterministic(cal_pool, min(256, len(cal_pool)), protocol_seed)
                tgt_eval_rows = sorted(tgt_eval_rows, key=lambda r: r["image_id"])
            x_tpool = CachedTensorViewDataset(cal_pool, ds_root, condition, R, brightness_scale=1.0, workers=8).arr.to(torch.float32) / 255.0
            tpool_rows = cal_pool
            t_imgs, t_gts = ground_truth_for(tgt_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            t_ds = CachedTensorViewDataset(tgt_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_pack = {"loader": DataLoader(t_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                        "imgs": t_imgs, "gts": t_gts, "ds": t_ds}
            vkey = f"tgt_{tname}"
            views_meta[vkey] = (t_imgs, t_gts)
            t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
        prepared.append((tname, x_tpool, tpool_rows, tgt_pack, vkey, t_id_map))

    target_results = {}
    with ProcessPoolExecutor(
        max_workers=max(1, coco_workers),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        restore_all_bn(model, bn_snap)
        dt_src_base = P._predict_dets_compact(model, src_eval_pack, src_id_map, R, nc, device)
        _, src_base_ap = coco_pool.submit(P._eval_compact_worker, ("base:src", "src", dt_src_base)).result()

        for tname, x_tpool, tpool_rows, tgt_pack, vkey, t_id_map in prepared:
            restore_all_bn(model, bn_snap)
            dt_tgt_base = P._predict_dets_compact(model, tgt_pack, t_id_map, R, nc, device)
            _, tgt_base_ap = coco_pool.submit(P._eval_compact_worker, (f"base:{tname}", vkey, dt_tgt_base)).result()
            base_pc = tgt_base_ap["per_class_ap50_95_pct"]

            # Exact same 64 unlabeled target images (`x_tcal_64`) as Exp 5 equal-budget controls!
            n_pool = x_tpool.shape[0]
            k_cal = min(n_tgt_calib, n_pool)
            main_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_pool, size=k_cal, replace=False).tolist())
            fb_idx, _, _ = E4.select_disjoint_feedback_indices(
                tpool_rows, main_idx, group_map, n_tgt_fb, np.random.default_rng(protocol_seed + 713)
            )
            x_tcal_64 = x_tpool[sorted(main_idx + fb_idx)]

            restore_all_bn(model, bn_snap)
            dua_meta = adapt_dua_one_shot(
                model, x_tcal_64, device,
                mom_init=mom_init, decay_factor=decay_factor,
                min_momentum_constant=min_mom, dua_batch_size=dua_batch_size,
            )
            dt_t = P._predict_dets_compact(model, tgt_pack, t_id_map, R, nc, device)
            dt_s = P._predict_dets_compact(model, src_eval_pack, src_id_map, R, nc, device)
            fut_t = coco_pool.submit(P._eval_compact_worker, (f"dua:{tname}:tgt", vkey, dt_t))
            fut_s = coco_pool.submit(P._eval_compact_worker, (f"dua:{tname}:src", "src", dt_s))
            _, mt = fut_t.result()
            _, ms = fut_s.result()
            restore_all_bn(model, bn_snap)

            res = {
                "d_tgt_pp": round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4),
                "d_src_pp": round(ms["primary_ap"] - src_base_ap["primary_ap"], 4),
                "worst_cls_delta_pp": E5._worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name),
                "base_tgt_ap": round(tgt_base_ap["primary_ap"], 4),
                "base_src_ap": round(src_base_ap["primary_ap"], 4),
                "dua_meta": dua_meta,
                "adapt_wall_s": dua_meta["adapt_wall_s"],
            }
            target_results[tname] = res
            print(f"  [{tname:24s}] DUA(N64, bs={dua_batch_size}): dt={res['d_tgt_pp']:+6.2f} ds={res['d_src_pp']:+6.2f} wc={res['worst_cls_delta_pp']:+6.2f} ({dua_meta['adapt_wall_s']:.3f}s)", flush=True)

    restore_all_bn(model, bn_snap)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"model_tag": model_tag, "dataset": dataset_name, "run_dir": run_dir, "elapsed_sec": round(time.time() - t0, 1), "targets": target_results}


def main():
    ap = argparse.ArgumentParser(description="Fair-protocol N=64 DUA (CVPR 2022) external baseline across all 62 VISAGE instances.")
    ap.add_argument("--suites", default="A,B,C,D", help="Suites to run: A,B,C (41 blind) and D (21 dev).")
    ap.add_argument("--dua-batch-size", type=int, default=4)
    ap.add_argument("--mom-init", type=float, default=0.1)
    ap.add_argument("--decay-factor", type=float, default=0.94)
    ap.add_argument("--min-mom", type=float, default=0.005)
    ap.add_argument("--protocol-seed", type=int, default=20261218)
    ap.add_argument("--coco-workers", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "manuscript", "data", "exp5_dua_baseline_results.json"))
    args = ap.parse_args()

    import prbn_v2_confirm as C
    suites = {x.strip().upper() for x in args.suites.split(",") if x.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    if os.path.exists(args.out):
        master = json.load(open(args.out, "r", encoding="utf-8"))
    else:
        master = {
            "method": "DUA (Mirza et al., CVPR 2022) adapted to VISAGE frozen-weight N=64 one-shot protocol",
            "protocol_note": "Freezes all learned weights; adapts all BatchNorm2d running moments on exact x_tcal_64; restores initial BN before every instance.",
            "dua_cfg": {
                "mom_init": args.mom_init,
                "decay_factor": args.decay_factor,
                "min_momentum_constant": args.min_mom,
                "dua_batch_size": args.dua_batch_size,
            },
            "protocol_seed": args.protocol_seed,
            "suites": {},
        }

    def _save():
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(master, f, indent=2)
        os.replace(tmp, args.out)

    if "A" in suites:
        sa = master["suites"].setdefault("A_yolov8n_cross_arch", {})
        for s in (42, 43, 44, 45, 46):
            mtag = f"yolov8n_antmoving_s{s}"
            if mtag not in sa:
                sa[mtag] = run_model_dua(
                    mtag, f"runs/p2_yolov8n_antmoving/rgb_full_s{s}", "antmoving", "val", "id_test",
                    [{"name": "venue_exploratory", "eval_split": "venue_exploratory"}],
                    args.protocol_seed, 192, 32, 32, args.dua_batch_size, args.mom_init, args.decay_factor, args.min_mom, device, args.coco_workers,
                )
                _save()

    if "B" in suites:
        sb = master["suites"].setdefault("B_tirod_unseen_weather", {})
        tirod_specs = [
            {"name": "High_Fog", "eval_split": "venue_fog", "col_filter": ("condition", "High_Fog")},
            {"name": "High_Rain", "eval_split": "venue_rain", "col_filter": ("condition", "High_Rain")},
            {"name": "Low_Fog", "eval_split": "venue_fog", "col_filter": ("condition", "Low_Fog")},
            {"name": "Low_Rain", "eval_split": "venue_rain", "col_filter": ("condition", "Low_Rain")},
        ]
        for s in (42, 43, 44):
            mtag = f"tirod_s{s}"
            if mtag not in sb:
                sb[mtag] = run_model_dua(
                    mtag, C.DOMAINS["tirod"]["run_dirs"][s], "tirod", "val", "id_test", tirod_specs,
                    args.protocol_seed, 192, 32, 32, args.dua_batch_size, args.mom_init, args.decay_factor, args.min_mom, device, args.coco_workers,
                )
                _save()

    if "C" in suites:
        sc = master["suites"].setdefault("C_bdd100k_unseen_regimes", {})
        bdd_specs = [
            {"name": "day_rainy", "calib_split": "calib_day", "eval_split": "id_test", "col_filter": ("weather", "rainy")},
            {"name": "night_rainy", "calib_split": "calib_night", "eval_split": "venue_night", "col_filter": ("weather", "rainy")},
            {"name": "synth_dark035_warm", "stress_mode": "dark035_warm"},
            {"name": "synth_dark055_blur_noise", "stress_mode": "dark055_blur_noise"},
        ]
        for dtag in ("bdd100k_none", "bdd100k_bright"):
            for s in (42, 43, 44):
                mtag = f"{dtag}_s{s}"
                if mtag not in sc:
                    sc[mtag] = run_model_dua(
                        mtag, C.DOMAINS[dtag]["run_dirs"][s], "bdd100k", "calib_day", "id_test", bdd_specs,
                        args.protocol_seed, 192, 32, 32, args.dua_batch_size, args.mom_init, args.decay_factor, args.min_mom, device, args.coco_workers,
                    )
                    _save()

    if "D" in suites:
        sd = master["suites"].setdefault("D_dev21_orig7", {})
        for dtag in ("antmoving", "tirod", "bdd100k_none", "bdd100k_bright"):
            dcfg = C.DOMAINS[dtag]
            for s in (42, 43, 44):
                mtag = f"{dtag}_s{s}"
                if mtag not in sd:
                    sd[mtag] = run_model_dua(
                        mtag, dcfg["run_dirs"][s], dcfg["dataset_name"],
                        dcfg["source_ref_split"], dcfg["source_eval_split"], dcfg["target_specs"],
                        args.protocol_seed, 192, 32, 32, args.dua_batch_size, args.mom_init, args.decay_factor, args.min_mom, device, args.coco_workers,
                    )
                    _save()

    # Compute exact aggregate summaries
    summaries = {}
    blind_all = []
    for sname, smodels in master["suites"].items():
        recs = [tdata for mdata in smodels.values() for tdata in mdata["targets"].values()]
        summaries[sname] = _summarize_records(recs)
        if not sname.startswith("D_"):
            blind_all.extend(recs)
    summaries["ALL_BLIND_41"] = _summarize_records(blind_all)
    master["summaries"] = summaries
    _save()
    print("\n================ DUA BASELINE SUMMARIES ================")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
