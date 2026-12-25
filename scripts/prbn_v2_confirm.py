# -*- coding: utf-8 -*-
"""PR-BN v2 3-seed confirmation (s42/s43/s44) of the compact Gate 0 winner.

Zero retraining. Reuses the exact Gate 0 v2 protocol (`scripts/prbn_gate0.py`) for:
  - luminance-matched confounder basis B,
  - scale-invariant relative Tikhonov ridge (lam_rel=0.05),
  - Fisher-Rao state coordinates s_l = [mu; log(var + eps)].

Confirms across 3 model seeds (42/43/44) x 4 domains (AntMoving, TiROD, BDD100K none/bright):
  - single-layer `prbn_v2_3axis_obl` (model.1.bn and model.2.cv1.bn),
  - decoupled multi-layer `prbn_v2_3axis_m1_m2`,
  - LOLO-gated abstention (`min_lolo_cos < 0.5` -> exact restore of original BN buffers),
  compared against `std_bn_a100`, `std_bn_m1_m2`, exact Fisher-norm matched scalar controls,
  and P0 stronger baselines: sequential two-layer AdaBN (`std_bn_m1_m2_seq`), fixed-alpha
  two-layer interpolation (a025/a050/a075), per-layer & global matched-norm scalar controls,
  and 3-axis orthogonal projection (`prbn_v2_3axis_ortho*`).

Also emits per-class AP50:95 / AP50 for every evaluation and saves compact per-image
detection arrays (`runs/prbn_v2_confirm/preds/.../*.npz`) for downstream group bootstrap.
Resume skips a finished run only when its full fingerprint (protocol/script/checkpoint/split/
parameters) matches.
"""
from __future__ import annotations
import os, sys, gc, json, time, math, argparse, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.utils.data import DataLoader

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
from bdd100k_eval_suite import CachedTensorViewDataset, ScaledContentViewDataset, apply_content_brightness_scale
import prbn_gate0 as P

OBS_LAYERS = P.OBS_LAYERS  # ["model.0.bn", "model.1.bn", "model.2.cv1.bn"]
AX3 = P.AX3
PHOTO_NAMES = P.PHOTO_NAMES
LOLO_GATE_THRESHOLD = 0.5
PROTOCOL_VERSION = "prbn_v2_confirm_v2_p0_baselines"
MULTI_INTERP_ALPHAS = (0.25, 0.50, 0.75)
PREDS_ROOT = os.path.join(ROOT, "runs", "prbn_v2_confirm", "preds")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

DOMAINS = {
    "antmoving": dict(
        dataset_name="antmoving",
        run_dirs={42: "runs/p2_pretrained/rgb_full_s42",
                  43: "runs/p2_pretrained/rgb_full_s43",
                  44: "runs/p2_pretrained/rgb_full_s44"},
        source_ref_split="val",
        source_eval_split="id_test",
        target_specs=[{"name": "venue_exploratory", "eval_split": "venue_exploratory"}],
    ),
    "tirod": dict(
        dataset_name="tirod",
        run_dirs={42: "runs/p2_tirod_sanity_v3/pre640_ep20",
                  43: "runs/p2_tirod_sanity_v3/pre640_ep20_s43",
                  44: "runs/p2_tirod_sanity_v3/pre640_ep20_s44"},
        source_ref_split="val",
        source_eval_split="id_test",
        target_specs=[
            {"name": "venue_high", "eval_split": "venue_high"},
            {"name": "venue_low", "eval_split": "venue_low"},
        ],
    ),
    "bdd100k_none": dict(
        dataset_name="bdd100k",
        run_dirs={42: "runs/p2_bdd100k_r640/pre640_none_s42",
                  43: "runs/p2_bdd100k_r640/pre640_none_s43",
                  44: "runs/p2_bdd100k_r640/pre640_none_s44"},
        source_ref_split="calib_day",
        source_eval_split="id_test",
        target_specs=[
            {"name": "id_test_synth_dark_055", "synthetic_scale": 0.55},
            {"name": "venue_night", "calib_split": "calib_night", "eval_split": "venue_night"},
        ],
    ),
    "bdd100k_bright": dict(
        dataset_name="bdd100k",
        run_dirs={42: "runs/p2_bdd100k_r640/pre640_brightness_s42",
                  43: "runs/p2_bdd100k_r640/pre640_brightness_s43",
                  44: "runs/p2_bdd100k_r640/pre640_brightness_s44"},
        source_ref_split="calib_day",
        source_eval_split="id_test",
        target_specs=[
            {"name": "id_test_synth_dark_055", "synthetic_scale": 0.55},
            {"name": "venue_night", "calib_split": "calib_night", "eval_split": "venue_night"},
        ],
    ),
}


def run_one_model(domain_tag: str, model_seed: int, run_dir: str, dataset_name: str,
                  target_specs: list[dict], source_ref_split: str, source_eval_split: str,
                  n_src_ref: int, n_tgt_calib: int, seed: int, device,
                  batch_size: int = 32, coco_workers: int = 10) -> dict:
    t0 = time.time()
    tag = f"{domain_tag}_s{model_seed}"
    print(f"\n================ PR-BN v2 CONFIRM: {tag} ({dataset_name}) | {run_dir} ================", flush=True)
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

    # Source reference pool (protocol sampling seed fixed across model seeds -> paired comparison)
    all_src_ref = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_ref_split),
                         key=lambda r: r["image_id"])
    rng_s = np.random.default_rng(seed)
    perm_s = rng_s.permutation(len(all_src_ref))
    n_ref = min(n_src_ref, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])

    print(f"  Loading source ref ({len(src_ref_rows)} imgs) & held-out ({len(src_ho_rows)} imgs) from `{source_ref_split}` @ R={R}...", flush=True)
    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(src_ref_rows, R)
    _, gts_ref = ground_truth_for(src_ref_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)

    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)

    src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, OBS_LAYERS, batch_size=batch_size)
    src_state = P._stats_to_state(src_stats, OBS_LAYERS)
    W_fisher = P._fisher_weights(src_stats, OBS_LAYERS, "fisher")
    W_joint = P._stack_layers(W_fisher, OBS_LAYERS)

    print("  Computing photometric Jacobian A and luminance-matched confounder basis B...", flush=True)
    A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, OBS_LAYERS, batch_size=batch_size)
    B_raw_phys, b_col_names, b_luma_audit = P._compute_semantic_confounder_raw(
        model, x_ref, m_ref, src_ref_rows, gts_ref, classes, device, OBS_LAYERS, batch_size=batch_size
    )
    print(f"  B audit: n_contrasts={b_luma_audit['n_contrasts']}, max_|d_luma|={b_luma_audit['max_abs_luma_gap']:.5f}", flush=True)

    A_joint_w = W_joint[:, None] * P._stack_layers(A_phys, OBS_LAYERS)
    A3_phys = {ln: A_phys[ln][:, AX3] for ln in OBS_LAYERS}
    A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, OBS_LAYERS)
    B_joint_w = W_joint[:, None] * P._stack_layers(B_raw_phys, OBS_LAYERS)
    QB_joint, _ = P._orthonormal_basis(B_joint_w, energy=0.90, max_rank=8)

    # Pre-cache source & target evaluation views
    src_eval_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
                           key=lambda r: r["image_id"])
    print(f"  Caching source eval split `{source_eval_split}` ({len(src_eval_rows)} imgs)...", flush=True)
    ckpt_sha256 = _file_sha256(ck_path)
    split_sha256 = _file_sha256(ds_cfg["split_csv"])
    pred_root = os.path.join(PREDS_ROOT, tag)
    os.makedirs(pred_root, exist_ok=True)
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
            tgt_eval_rows = src_eval_rows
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
            t_imgs, t_gts = ground_truth_for(tgt_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            t_ds = CachedTensorViewDataset(tgt_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_eval_pack = {
                "loader": DataLoader(t_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": t_ds,
            }
            vkey = f"tgt_{tname}"
            views_meta[vkey] = (t_imgs, t_gts)
            t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
        prepared_targets.append((tspec, x_tpool, tgt_eval_rows, tgt_eval_pack, vkey, t_id_map))

    target_results = {}
    with ProcessPoolExecutor(
        max_workers=max(1, coco_workers),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        P._restore_bn(model, ckpt_bn)
        dt_src_base = P._predict_dets_compact(model, src_eval_pack, src_id_map, R, nc, device)
        np.savez_compressed(os.path.join(pred_root, "_src_base.npz"), dets=dt_src_base.astype(np.float64))
        _, src_base_ap = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_src_base)).result()
        print(f"  Source `{source_eval_split}` baseline primary AP = {src_base_ap['primary_ap']:.2f}%", flush=True)

        for tspec, x_tpool, tgt_eval_rows, tgt_eval_pack, vkey, t_id_map in prepared_targets:
            tname = tspec["name"]
            print(f"\n  --- Target Domain: `{tname}` ---", flush=True)
            # IMPORTANT: restore frozen checkpoint BN buffers before estimating target calibration
            # statistics. Otherwise a multi-target model leaks the previous target's last applied
            # intervention state into this target's tgt_stats (downstream BN input distributions).
            P._restore_bn(model, ckpt_bn)
            n_pool = x_tpool.shape[0]
            k_cal = min(n_tgt_calib, n_pool)
            main_idx = sorted(np.random.default_rng(seed + 13).choice(n_pool, size=k_cal, replace=False).tolist())
            x_tcal = x_tpool[main_idx]
            tgt_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, OBS_LAYERS, batch_size=batch_size)
            tgt_state = P._stats_to_state(tgt_stats, OBS_LAYERS)
            d_pool_phys = {ln: tgt_state[ln] - src_state[ln] for ln in OBS_LAYERS}
            d_ckpt_phys = {ln: tgt_state[ln] - ckpt_bn[ln][2] for ln in OBS_LAYERS}
            d_joint_w = W_joint * P._stack_layers(d_pool_phys, OBS_LAYERS)

            QA_joint, _ = P._orthonormal_basis(A_joint_w, energy=0.999, max_rank=len(PHOTO_NAMES))
            Q_AB, _ = P._orthonormal_basis(np.concatenate([QA_joint, QB_joint], axis=1), energy=0.9999,
                                           max_rank=QA_joint.shape[1] + QB_joint.shape[1])
            r2_A = P._r2_onto_basis(QA_joint, d_joint_w)
            r2_B = P._r2_onto_basis(QB_joint, d_joint_w)
            r2_AB = P._r2_onto_basis(Q_AB, d_joint_w)

            # LOLO cross-layer consistency (identical to Gate 0 v2)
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
                rel_res = float(np.linalg.norm(obs_w - pred_w) / (np.linalg.norm(obs_w) + 1e-12))
                lolo[hold_ln] = {"cos_pred_vs_obs": round(cos_h, 4), "rel_residual": round(rel_res, 4)}
            min_lolo_cos = float(min(v["cos_pred_vs_obs"] for v in lolo.values()))
            gate_active = bool(min_lolo_cos >= LOLO_GATE_THRESHOLD)

            u_3ax_obl = P._solve_inversion(A3_joint_w, QB_joint, d_joint_w, use_oblique=True, lam_rel=0.05)
            u_3ax_ortho = P._solve_inversion(A3_joint_w, QB_joint, d_joint_w, use_oblique=False, lam_rel=0.05)

            # P0 sequential two-layer AdaBN: update m1 stats first, then recompute m2 input stats
            # under the updated m1 running statistics (order-dependent coupling baseline).
            P._restore_bn(model, ckpt_bn)
            d1_std = d_ckpt_phys["model.1.bn"]
            P._apply_state_delta(model, ckpt_bn, {"model.1.bn": d1_std})
            seq_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, OBS_LAYERS, batch_size=batch_size)
            seq_state = P._stats_to_state(seq_stats, OBS_LAYERS)
            d2_seq = seq_state["model.2.cv1.bn"] - ckpt_bn["model.2.cv1.bn"][2]
            P._restore_bn(model, ckpt_bn)

            print(f"    R^2(d): A={r2_A:.3f} | B={r2_B:.3f} | [A,B]={r2_AB:.3f} | res={1.0-r2_AB:.3f}", flush=True)
            print(f"    LOLO cos: " + " | ".join(f"{ln}={lolo[ln]['cos_pred_vs_obs']:+.3f}" for ln in OBS_LAYERS)
                  + f" | min={min_lolo_cos:+.3f} -> gate={'APPLY' if gate_active else 'ABSTAIN'}", flush=True)
            print(f"    u_3ax_obl: exp={u_3ax_obl[0]:+.3f}, wb_rb={u_3ax_obl[1]:+.3f}, wb_gm={u_3ax_obl[2]:+.3f}", flush=True)
            print(f"    u_3ax_ortho: exp={u_3ax_ortho[0]:+.3f}, wb_rb={u_3ax_ortho[1]:+.3f}, wb_gm={u_3ax_ortho[2]:+.3f}", flush=True)

            t_dispatch = time.time()
            futs = {}
            cur_pred_dir = os.path.join(pred_root, tname)
            os.makedirs(cur_pred_dir, exist_ok=True)
            def _submit(ek, pack, vk, imap, pred_dir=None):
                arr = P._predict_dets_compact(model, pack, imap, R, nc, device)
                if pred_dir is not None:
                    np.savez_compressed(os.path.join(pred_dir, f"{ek}.npz"), dets=arr.astype(np.float64))
                futs[ek] = coco_pool.submit(P._eval_compact_worker, (ek, vk, arr))

            P._restore_bn(model, ckpt_bn)
            _submit("base__tgt", tgt_eval_pack, vkey, t_id_map, cur_pred_dir)

            meta_by_layer = {}
            for act_ln in ["model.1.bn", "model.2.cv1.bn"]:
                W_l = W_fisher[act_ln]
                d_std_l = d_ckpt_phys[act_ln]
                norm_std = float(np.linalg.norm(W_l * d_std_l))
                delta_3ax_obl = A3_phys[act_ln] @ u_3ax_obl
                cap3 = min(1.0, norm_std / max(float(np.linalg.norm(W_l * delta_3ax_obl)), 1e-12))
                delta_3ax_capped = cap3 * delta_3ax_obl
                norm_3ax_cap = float(np.linalg.norm(W_l * delta_3ax_capped))
                alpha_eq_3ax = float(norm_3ax_cap / max(norm_std, 1e-12))
                delta_matched_scalar_3ax = alpha_eq_3ax * d_std_l

                delta_3ax_ortho = A3_phys[act_ln] @ u_3ax_ortho
                cap3o = min(1.0, norm_std / max(float(np.linalg.norm(W_l * delta_3ax_ortho)), 1e-12))
                delta_3ax_ortho_capped = cap3o * delta_3ax_ortho

                iv_deltas = [
                    ("std_bn_a100", d_std_l),
                    ("prbn_v2_3axis_obl", delta_3ax_capped),
                    # None => true abstain: restore original checkpoint BN buffers, no update.
                    ("prbn_v2_3axis_obl_lolo_gated", delta_3ax_capped if gate_active else None),
                    ("prbn_v2_3axis_ortho", delta_3ax_ortho_capped),
                    ("ctrl_matched_scalar_3ax", delta_matched_scalar_3ax),
                ]
                fnorms = {}
                for iv_name, d_vec in iv_deltas:
                    if d_vec is None:
                        P._restore_bn(model, ckpt_bn)
                        fnorms[iv_name] = 0.0
                    else:
                        fnorms[iv_name] = round(float(np.linalg.norm(W_l * d_vec)), 4)
                        P._apply_state_delta(model, ckpt_bn, {act_ln: d_vec})
                    _submit(f"{act_ln}__{iv_name}__tgt", tgt_eval_pack, vkey, t_id_map, cur_pred_dir)
                    _submit(f"{act_ln}__{iv_name}__src", src_eval_pack, "src", src_id_map, cur_pred_dir)
                meta_by_layer[act_ln] = {
                    "cap3": round(cap3, 4),
                    "cap3_ortho": round(cap3o, 4),
                    "alpha_eq_3ax": round(alpha_eq_3ax, 4),
                    "fnorms": fnorms,
                    "iv_names": [x[0] for x in iv_deltas],
                }

            def _w_norm_multi(dd: dict) -> float:
                return float(np.sqrt(sum(float(np.linalg.norm(W_fisher[ln] * dd[ln])) ** 2 for ln in dd)))

            d_std_m1 = d_ckpt_phys["model.1.bn"]
            d_std_m2 = d_ckpt_phys["model.2.cv1.bn"]
            d_std_multi = {"model.1.bn": d_std_m1, "model.2.cv1.bn": d_std_m2}
            ml_prbn = {"model.1.bn": A3_phys["model.1.bn"] @ u_3ax_obl,
                       "model.2.cv1.bn": A3_phys["model.2.cv1.bn"] @ u_3ax_obl}
            ml_ortho = {"model.1.bn": A3_phys["model.1.bn"] @ u_3ax_ortho,
                        "model.2.cv1.bn": A3_phys["model.2.cv1.bn"] @ u_3ax_ortho}
            ml_gated = ml_prbn if gate_active else None
            delta_seq = {"model.1.bn": d1_std, "model.2.cv1.bn": d2_seq}
            norm_std_multi = _w_norm_multi(d_std_multi)
            norm_prbn_multi = _w_norm_multi(ml_prbn)
            alpha_global_matched = float(norm_prbn_multi / max(norm_std_multi, 1e-12))
            delta_global = {ln: alpha_global_matched * d_std_multi[ln] for ln in d_std_multi}
            delta_layerwise = {ln: meta_by_layer[ln]["alpha_eq_3ax"] * d_std_multi[ln] for ln in d_std_multi}
            multi_deltas = [
                ("std_bn_m1_m2", d_std_multi),
                ("std_bn_m1_m2_seq", delta_seq),
                ("std_interp_m1_m2_a025", {ln: 0.25 * d_std_multi[ln] for ln in d_std_multi}),
                ("std_interp_m1_m2_a050", {ln: 0.50 * d_std_multi[ln] for ln in d_std_multi}),
                ("std_interp_m1_m2_a075", {ln: 0.75 * d_std_multi[ln] for ln in d_std_multi}),
                ("prbn_v2_3axis_m1_m2", ml_prbn),
                ("prbn_v2_3axis_m1_m2_lolo_gated", ml_gated),
                ("prbn_v2_3axis_ortho_m1_m2", ml_ortho),
                ("ctrl_matched_scalar_m1_m2_layerwise", delta_layerwise),
                ("ctrl_matched_scalar_m1_m2_global", delta_global),
            ]
            multi_fnorms = {}
            for mname, d_dict in multi_deltas:
                if d_dict is None:
                    P._restore_bn(model, ckpt_bn)
                    multi_fnorms[mname] = 0.0
                else:
                    multi_fnorms[mname] = round(_w_norm_multi(d_dict), 4)
                    P._apply_state_delta(model, ckpt_bn, d_dict)
                _submit(f"multi__{mname}__tgt", tgt_eval_pack, vkey, t_id_map, cur_pred_dir)
                _submit(f"multi__{mname}__src", src_eval_pack, "src", src_id_map, cur_pred_dir)

            t_gpu_done = time.time() - t_dispatch
            ev_map = {}
            for ek, fu in futs.items():
                _, val = fu.result()
                ev_map[ek] = val
            print(f"    Dispatched & evaluated {len(futs)} jobs (GPU+submit={t_gpu_done:.1f}s, total={time.time()-t_dispatch:.1f}s)", flush=True)
            tgt_base_ap = ev_map["base__tgt"]
            print(f"    Target `{tname}` baseline primary AP = {tgt_base_ap['primary_ap']:.2f}%", flush=True)

            layer_evals = {}
            for act_ln in ["model.1.bn", "model.2.cv1.bn"]:
                ml = meta_by_layer[act_ln]
                iv_res = {"baseline": {"target": tgt_base_ap, "source": src_base_ap, "fisher_norm": 0.0}}
                for iv_name in ml["iv_names"]:
                    t_ap = ev_map[f"{act_ln}__{iv_name}__tgt"]
                    s_ap = ev_map[f"{act_ln}__{iv_name}__src"]
                    iv_res[iv_name] = {
                        "target": t_ap, "source": s_ap,
                        "d_tgt_pp": round(t_ap["primary_ap"] - tgt_base_ap["primary_ap"], 3),
                        "d_src_pp": round(s_ap["primary_ap"] - src_base_ap["primary_ap"], 3),
                        "fisher_norm": ml["fnorms"][iv_name],
                    }
                layer_evals[act_ln] = iv_res

            multi_evals = {}
            for mname, _ in multi_deltas:
                t_ap = ev_map[f"multi__{mname}__tgt"]
                s_ap = ev_map[f"multi__{mname}__src"]
                multi_evals[mname] = {
                    "target": t_ap, "source": s_ap,
                    "d_tgt_pp": round(t_ap["primary_ap"] - tgt_base_ap["primary_ap"], 3),
                    "d_src_pp": round(s_ap["primary_ap"] - src_base_ap["primary_ap"], 3),
                    "fisher_norm": multi_fnorms[mname],
                }
            print(f"    [m1] std={layer_evals['model.1.bn']['std_bn_a100']['d_tgt_pp']:+.2f}/{layer_evals['model.1.bn']['std_bn_a100']['d_src_pp']:+.2f}"
                  f" | prbn3ax={layer_evals['model.1.bn']['prbn_v2_3axis_obl']['d_tgt_pp']:+.2f}/{layer_evals['model.1.bn']['prbn_v2_3axis_obl']['d_src_pp']:+.2f}"
                  f" | gate={layer_evals['model.1.bn']['prbn_v2_3axis_obl_lolo_gated']['d_tgt_pp']:+.2f}/{layer_evals['model.1.bn']['prbn_v2_3axis_obl_lolo_gated']['d_src_pp']:+.2f}", flush=True)
            print(f"    [m2] std={layer_evals['model.2.cv1.bn']['std_bn_a100']['d_tgt_pp']:+.2f}/{layer_evals['model.2.cv1.bn']['std_bn_a100']['d_src_pp']:+.2f}"
                  f" | prbn3ax={layer_evals['model.2.cv1.bn']['prbn_v2_3axis_obl']['d_tgt_pp']:+.2f}/{layer_evals['model.2.cv1.bn']['prbn_v2_3axis_obl']['d_src_pp']:+.2f}"
                  f" | gate={layer_evals['model.2.cv1.bn']['prbn_v2_3axis_obl_lolo_gated']['d_tgt_pp']:+.2f}/{layer_evals['model.2.cv1.bn']['prbn_v2_3axis_obl_lolo_gated']['d_src_pp']:+.2f}", flush=True)
            print(f"    [m1+m2] std={multi_evals['std_bn_m1_m2']['d_tgt_pp']:+.2f}/{multi_evals['std_bn_m1_m2']['d_src_pp']:+.2f}"
                  f" | prbn3ax={multi_evals['prbn_v2_3axis_m1_m2']['d_tgt_pp']:+.2f}/{multi_evals['prbn_v2_3axis_m1_m2']['d_src_pp']:+.2f}"
                  f" | gate={multi_evals['prbn_v2_3axis_m1_m2_lolo_gated']['d_tgt_pp']:+.2f}/{multi_evals['prbn_v2_3axis_m1_m2_lolo_gated']['d_src_pp']:+.2f}", flush=True)
            print(f"    [P0-baselines] seq={multi_evals['std_bn_m1_m2_seq']['d_tgt_pp']:+.2f}/{multi_evals['std_bn_m1_m2_seq']['d_src_pp']:+.2f}"
                  f" | interp_a050={multi_evals['std_interp_m1_m2_a050']['d_tgt_pp']:+.2f}/{multi_evals['std_interp_m1_m2_a050']['d_src_pp']:+.2f}"
                  f" | 3ax_ortho={multi_evals['prbn_v2_3axis_ortho_m1_m2']['d_tgt_pp']:+.2f}/{multi_evals['prbn_v2_3axis_ortho_m1_m2']['d_src_pp']:+.2f}"
                  f" | match(glob)={multi_evals['ctrl_matched_scalar_m1_m2_global']['d_tgt_pp']:+.2f}/{multi_evals['ctrl_matched_scalar_m1_m2_global']['d_src_pp']:+.2f}", flush=True)

            target_results[tname] = {
                "n_calib": int(k_cal),
                "n_eval": int(len(tgt_eval_rows)),
                "lolo_gate_threshold": LOLO_GATE_THRESHOLD,
                "min_lolo_cos": round(min_lolo_cos, 4),
                "lolo_gate_applied": gate_active,
                "drift_r2_decomposition": {
                    "r2_A": round(r2_A, 4),
                    "r2_B_luma_matched": round(r2_B, 4),
                    "r2_AB": round(r2_AB, 4),
                    "r2_residual": round(max(0.0, 1.0 - r2_AB), 4),
                    "drift_fisher_norm": round(float(np.linalg.norm(d_joint_w)), 4),
                },
                "h5_lolo_consistency": lolo,
                "u_hat_3ax_obl_lrel05": {PHOTO_NAMES[AX3[k]]: round(float(u_3ax_obl[k]), 4) for k in range(3)},
                "u_hat_3ax_ortho_lrel05": {PHOTO_NAMES[AX3[k]]: round(float(u_3ax_ortho[k]), 4) for k in range(3)},
                "multi_layer_meta": {
                    "norm_std_multi_fisher": round(norm_std_multi, 4),
                    "norm_prbn_multi_fisher": round(norm_prbn_multi, 4),
                    "alpha_global_matched": round(alpha_global_matched, 4),
                    "d2_seq_fisher_norm": round(float(np.linalg.norm(W_fisher["model.2.cv1.bn"] * d2_seq)), 4),
                    "d2_std_fisher_norm": round(float(np.linalg.norm(W_fisher["model.2.cv1.bn"] * d_std_m2)), 4),
                    "cos_d2_seq_vs_std": round(float(
                        np.dot(W_fisher["model.2.cv1.bn"] * d2_seq, W_fisher["model.2.cv1.bn"] * d_std_m2) /
                        max(float(np.linalg.norm(W_fisher["model.2.cv1.bn"] * d2_seq) *
                                  np.linalg.norm(W_fisher["model.2.cv1.bn"] * d_std_m2)), 1e-12)
                    ), 4),
                    "multi_fnorms": multi_fnorms,
                },
                "layer_meta": meta_by_layer,
                "actuator_evals": layer_evals,
                "multilayer_evals": multi_evals,
            }

    P._restore_bn(model, ckpt_bn)
    del src_eval_pack, prepared_targets, ds_ref, ds_ho, x_ref
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "domain_tag": domain_tag,
        "model_seed": model_seed,
        "dataset": dataset_name,
        "run_dir": run_dir,
        "R": R,
        "n_src_ref": len(src_ref_rows),
        "n_tgt_calib": n_tgt_calib,
        "ckpt_sha256": ckpt_sha256,
        "split_sha256": split_sha256,
        "protocol_version": PROTOCOL_VERSION,
        "b_luminance_balance_audit": b_luma_audit,
        "confounder_columns": b_col_names,
        "source_eval_split": source_eval_split,
        "source_baseline": src_base_ap,
        "targets": target_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="antmoving,tirod,bdd100k_none,bdd100k_bright")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--n_src_ref", type=int, default=192)
    ap.add_argument("--n_tgt_calib", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261218, help="protocol sampling seed (source/target subset selection)")
    ap.add_argument("--coco_workers", type=int, default=10)
    ap.add_argument("--out", default="runs/prbn_v2_confirm/confirm_p0_results.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected_domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    selected_seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(f"PR-BN v2 3-seed P0-baseline confirmation on {device} | domains={selected_domains} seeds={selected_seeds}", flush=True)

    script_sha = _file_sha256(os.path.abspath(__file__))

    def _fingerprint(dtag: str, s: int, run_dir: str) -> str:
        dcfg = DOMAINS[dtag]
        ds_cfg = X.resolve_dataset(dcfg["dataset_name"], ROOT)
        ck_path = os.path.join(ROOT, run_dir, "best.pt") if not os.path.isabs(run_dir) else os.path.join(run_dir, "best.pt")
        raw = "|".join([
            PROTOCOL_VERSION, script_sha, run_dir,
            _file_sha256(ck_path), _file_sha256(ds_cfg["split_csv"]),
            str(args.seed), str(args.n_src_ref), str(args.n_tgt_calib), str(LOLO_GATE_THRESHOLD),
        ])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload = {
        "version": PROTOCOL_VERSION,
        "protocol_seed": args.seed,
        "n_src_ref": args.n_src_ref,
        "n_tgt_calib": args.n_tgt_calib,
        "lolo_gate_threshold": LOLO_GATE_THRESHOLD,
        "script_sha256": script_sha,
        "results": {},
    }
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out, encoding="utf-8"))
            if isinstance(old.get("results"), dict):
                payload["results"].update(old["results"])
        except Exception:
            pass

    def _save():
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, args.out)

    t_all = time.time()
    for dtag in selected_domains:
        dcfg = DOMAINS[dtag]
        for s in selected_seeds:
            key = f"{dtag}_s{s}"
            run_dir = dcfg["run_dirs"][s]
            fp = _fingerprint(dtag, s, run_dir)
            existing = payload["results"].get(key)
            if existing and existing.get("targets") and existing.get("fingerprint") == fp:
                print(f"  [SKIP] {key} already done (fingerprint={fp})", flush=True)
                continue
            if existing and existing.get("targets"):
                print(f"  [STALE] {key} fingerprint mismatch (have={existing.get('fingerprint')}, want={fp}); recomputing", flush=True)
            res = run_one_model(
                dtag, s, run_dir, dcfg["dataset_name"], dcfg["target_specs"],
                dcfg["source_ref_split"], dcfg["source_eval_split"],
                n_src_ref=args.n_src_ref, n_tgt_calib=args.n_tgt_calib,
                seed=args.seed, device=device, coco_workers=args.coco_workers,
            )
            res["fingerprint"] = fp
            payload["results"][key] = res
            _save()
            print(f"  [SAVED] {key} -> {args.out} (elapsed={res['elapsed_sec']}s, fingerprint={fp})", flush=True)

    print(f"\nALL SELECTED CONFIRMATION RUNS DONE in {time.time()-t_all:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
