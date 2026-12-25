# -*- coding: utf-8 -*-
"""Exp 5: Frozen POFA-v1 Blind Validation & Equal-Budget (N=64) Control Suite.

Zero retraining. Evaluates the FROZEN Physics-Guided Constrained Output-Feedback Adaptation
rule (`POFA-v1`, locked from Exp 4 3-fold LODO BEFORE inspecting any Exp 5 targets) across
four strictly isolated validation suites:

  Suite A — Cross-Architecture Blind Test (YOLOv8n pretrained, 5 seeds s42..s46, AntMoving R=160)
  Suite B — Unseen Real Weather Regimes (TiROD YOLO11n, 3 seeds s42..s44 x 4 unseen conditions:
            High_Fog, High_Rain, Low_Fog, Low_Rain = 12 instances)
  Suite C — BDD100K Unseen Stress & Stratified Weather Regimes (YOLO11n none & brightness,
            3 seeds s42..s44 x 4 regimes):
              * day_rainy    (real weather shift: calib_day rainy -> id_test rainy, 396 imgs)
              * night_rainy  (real night+rain shift: calib_night rainy -> venue_night rainy, 286 imgs)
              * synth_dark035_warm       (unseen pure photometric: x0.35 + warm WB on id_test)
              * synth_dark055_blur_noise (unseen non-photometric: x0.55 + blur sigma=1.5 + noise 0.05)
  Suite D — Strict Equal-Total-Budget (N_cal = 64) Baseline Control on the Original 7 Exp 4
            Regimes (all 12 checkpoints = 21 instances), using the EXACT same 64 unlabeled target
            images (x_tcal concat x_tfb) seen by POFA-v1 in Exp 4.

FROZEN POFA-v1 RULE (LOCKED PRIOR TO EXP 5 EXECUTION — DO NOT TUNE ON EXP 5):
  - Candidate action pool A_5 = [keep, m1_m2_interp_a025, m1_m2_interp_a050, m1_m2_std_seq, m1_m2_prbn_3ax_obl]
  - Input-side physics gate (on N_cal=32):
      abstain ("keep") if min_lolo_cos < 0.45 OR lvr_m1_signed > 0.10 OR u_exp_abs < 0.05
  - Output-side safety constraints (on disjoint N_fb=32 target + N_sfb=32 source unlabeled images):
      feasible iff tgt_ret_eff >= 0.80 AND src_ret_025 >= 0.90 AND det_ratio_005 <= 1.35
  - Selection among feasible actions: argmax uncond_score_delta (tie-break: min fisher_norm)
"""
from __future__ import annotations
import os, sys, gc, csv, json, time, math, argparse, collections
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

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
from bdd100k_eval_suite import CachedTensorViewDataset, apply_content_brightness_scale
import prbn_gate0 as P
import prbn_v2_confirm as C
import exp4_output_feedback as E4

OBS_LAYERS = P.OBS_LAYERS
AX3 = P.AX3
PROTOCOL_VERSION = "exp5_pofa_v1_frozen_blind_v1"

# FROZEN POFA-v1 HYPERPARAMETERS (exact Exp 4 3-fold LODO 2/3 majority & full-Exp4 winner, locked prior to Exp 5)
POFA_V1_CFG = {
    "lolo_thr": 0.45,
    "lvr_max": 0.10,
    "u_exp_min": 0.05,
    "tret_min": 0.80,
    "sret_min": 0.92,
    "det05_max": 1.35,
    "score_key": "max_uncond_score",
}
COMPACT_POOL = ["keep", "m1_m2_interp_a025", "m1_m2_interp_a050", "m1_m2_std_seq", "m1_m2_prbn_3ax_obl"]
EVAL_ACTIONS = ["keep", "m1_m2_interp_a025", "m1_m2_interp_a050", "m1_m2_std_seq", "m1_m2_std_bn", "m1_m2_prbn_3ax_obl"]


# =============================================================================
# Deterministic synthetic stress transforms (content-only, bit-identical calib/eval)
# =============================================================================

def apply_compound_stress_u8_to_u8(arr_u8: torch.Tensor, cbox: tuple[int, int, int, int],
                                   mode: str, base_seed: int = 20261225, workers: int = 8) -> torch.Tensor:
    """Apply deterministic content-only synthetic shift to (N, 3, R, R) uint8 RGB tensor,
    returning uint8 (N, 3, R, R) for memory-efficient pre-materialization (avoids repeated CPU blur).
    """
    oy0, oy1, ox0, ox1 = cbox
    if mode == "dark035_warm":
        out = arr_u8.clone()
        content = out[:, :, oy0:oy1, ox0:ox1].to(torch.float32) / 255.0
        u_exp, u_rb, u_gm = math.log(0.35), 0.20, -0.05
        gains = torch.tensor([
            math.exp(u_exp + u_rb - 0.5 * u_gm),
            math.exp(u_exp + u_gm),
            math.exp(u_exp - u_rb - 0.5 * u_gm),
        ], dtype=torch.float32).view(1, 3, 1, 1)
        y = torch.clamp(torch.round(torch.clamp(content * gains, 0.0, 1.0) * 255.0), 0.0, 255.0).to(torch.uint8)
        out[:, :, oy0:oy1, ox0:ox1] = y
        return out
    elif mode == "dark055_blur_noise":
        from concurrent.futures import ThreadPoolExecutor
        out = arr_u8.clone()
        N = arr_u8.shape[0]
        src_np = arr_u8[:, :, oy0:oy1, ox0:ox1].numpy()
        dst_np = out[:, :, oy0:oy1, ox0:ox1].numpy()

        def _proc_chunk(i0: int, i1: int):
            for i in range(i0, i1):
                img = np.transpose(src_np[i], (1, 2, 0)).astype(np.float32) * (0.55 / 255.0)
                img = cv2.GaussianBlur(img, (7, 7), sigmaX=1.5, sigmaY=1.5)
                rng_i = np.random.default_rng(base_seed + i * 31)
                noise = rng_i.normal(0.0, 0.05, size=img.shape).astype(np.float32)
                img_u8 = np.clip(np.round((img + noise) * 255.0), 0.0, 255.0).astype(np.uint8)
                dst_np[i] = np.transpose(img_u8, (2, 0, 1))

        if workers > 1 and N >= 32:
            step = max(1, (N + workers - 1) // workers)
            with ThreadPoolExecutor(max_workers=workers) as tp:
                futs = [tp.submit(_proc_chunk, i, min(N, i + step)) for i in range(0, N, step)]
                for f in futs:
                    f.result()
        else:
            _proc_chunk(0, N)
        return out
    raise ValueError(f"Unknown stress mode: {mode}")


def apply_compound_stress_u8(arr_u8: torch.Tensor, cbox: tuple[int, int, int, int],
                             mode: str, base_seed: int = 20261225, workers: int = 8) -> torch.Tensor:
    """Apply deterministic content-only synthetic shift to (N, 3, R, R) uint8 RGB tensor.
    Returns float32 (N, 3, R, R) in [0, 1].
    """
    return apply_compound_stress_u8_to_u8(arr_u8, cbox, mode, base_seed=base_seed, workers=workers).to(torch.float32) / 255.0


class CompoundStressViewDataset(Dataset):
    """Dataset wrapper for deterministic compound shifts.
    For CPU-heavy modes (dark055_blur_noise), pre-materializes uint8 tensor ONCE in parallel
    (~7s instead of ~60s x 11 passes per model).
    """
    def __init__(self, base_ds: CachedTensorViewDataset, cbox: tuple[int, int, int, int],
                 mode: str, base_seed: int = 20261225, workers: int = 8):
        self.base_ds = base_ds
        self.cbox = cbox
        self.mode = mode
        self.base_seed = int(base_seed)
        if mode == "dark055_blur_noise":
            self.arr_u8 = apply_compound_stress_u8_to_u8(base_ds.arr, cbox, mode, base_seed=self.base_seed, workers=workers)
        else:
            self.arr_u8 = None

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx: int):
        img_id = self.base_ds.rows[idx]["image_id"]
        if self.arr_u8 is not None:
            return {"img": self.arr_u8[idx].to(torch.float32) / 255.0, "image_id": img_id}
        u8 = self.base_ds.arr[idx:idx + 1]
        img = apply_compound_stress_u8(u8, self.cbox, self.mode, base_seed=self.base_seed + idx * 31, workers=1)[0]
        return {"img": img, "image_id": img_id}


# =============================================================================
# Frozen POFA-v1 selector & action delta builder
# =============================================================================

def select_pofa_v1(physics: dict, feedback_by_action: dict[str, dict],
                   mode: str = "pofa_v1") -> str:
    """Apply frozen POFA-v1 (or its two ablations: phys_only_a050, out_only_uncond)."""
    cfg = POFA_V1_CFG
    if mode == "phys_only_a050":
        if (physics["min_lolo_cos"] < cfg["lolo_thr"] or
            physics["lvr_m1_signed"] > cfg["lvr_max"] or
            physics["u_exp_abs"] < cfg["u_exp_min"]):
            return "keep"
        return "m1_m2_interp_a050"

    if mode == "pofa_v1":
        if (physics["min_lolo_cos"] < cfg["lolo_thr"] or
            physics["lvr_m1_signed"] > cfg["lvr_max"] or
            physics["u_exp_abs"] < cfg["u_exp_min"]):
            return "keep"
    elif mode != "out_only_uncond":
        raise ValueError(mode)

    feasible = ["keep"]
    for a in COMPACT_POOL:
        if a == "keep":
            continue
        fb = feedback_by_action[a]
        if (fb["tgt_ret_eff"] >= cfg["tret_min"] and
            fb["src_ret_025"] >= cfg["sret_min"] and
            fb["det_ratio_005"] <= cfg["det05_max"]):
            feasible.append(a)
    return max(
        feasible,
        key=lambda a: (feedback_by_action[a]["uncond_score_delta"], -feedback_by_action[a]["fisher_norm"]),
    )


def build_action_deltas_and_physics(model, ckpt_bn: dict, x_tcal: torch.Tensor,
                                    src_state: dict, W_fisher: dict, W_joint: np.ndarray,
                                    A_phys: dict, A3_phys: dict, A3_joint_w: np.ndarray,
                                    B_raw_phys: dict, QB_joint: np.ndarray,
                                    device, batch_size: int = 32) -> tuple[dict[str, dict], dict]:
    """Compute exact physics diagnostics (LOLO, lvr, u_3ax_obl) and BN deltas for all 6 EVAL_ACTIONS."""
    P._restore_bn(model, ckpt_bn)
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

    # Sequential two-layer AdaBN
    P._apply_state_delta(model, ckpt_bn, {"model.1.bn": d_ckpt_phys["model.1.bn"]})
    seq_stats = exact_stats_multi_layer_single_pass(model, x_tcal, device, OBS_LAYERS, batch_size=batch_size)
    seq_state = P._stats_to_state(seq_stats, OBS_LAYERS)
    d2_seq = seq_state["model.2.cv1.bn"] - ckpt_bn["model.2.cv1.bn"][2]
    P._restore_bn(model, ckpt_bn)

    d_std_multi = {"model.1.bn": d_ckpt_phys["model.1.bn"], "model.2.cv1.bn": d_ckpt_phys["model.2.cv1.bn"]}
    ml_prbn = {"model.1.bn": A3_phys["model.1.bn"] @ u_3ax_obl,
               "model.2.cv1.bn": A3_phys["model.2.cv1.bn"] @ u_3ax_obl}

    action_deltas = {
        "keep": {},
        "m1_m2_interp_a025": {ln: 0.25 * d_std_multi[ln] for ln in d_std_multi},
        "m1_m2_interp_a050": {ln: 0.50 * d_std_multi[ln] for ln in d_std_multi},
        "m1_m2_std_seq": {"model.1.bn": d_ckpt_phys["model.1.bn"], "model.2.cv1.bn": d2_seq},
        "m1_m2_std_bn": d_std_multi,
        "m1_m2_prbn_3ax_obl": ml_prbn,
    }
    C_m1 = ckpt_bn["model.1.bn"][0].shape[0]
    physics = {
        "min_lolo_cos": round(min_lolo_cos, 4),
        "lolo_by_layer": lolo,
        "lvr_m1_signed": round(float(d_ckpt_phys["model.1.bn"][C_m1:].mean()), 4),
        "u_3ax_obl": [round(float(v), 4) for v in u_3ax_obl.tolist()],
        "u_exp_abs": round(float(abs(u_3ax_obl[0])), 4),
    }
    return action_deltas, physics


def _worst_cls_delta(base_pc: dict, act_pc: dict, dataset_name: str) -> float:
    deltas = []
    for c, bval in base_pc.items():
        if dataset_name == "bdd100k" and c == "train":
            continue
        v = act_pc.get(c)
        if bval is None or v is None:
            continue
        deltas.append(float(v) - float(bval))
    return round(min(deltas), 4) if deltas else 0.0


def _load_manifest_rows_filtered(manifest_csv: str, split_csv: str, split_value: str,
                                 col_filter: tuple[str, str] | None = None) -> list[dict]:
    rows = D.load_split_manifest(manifest_csv, split_csv, split_value=split_value)
    if col_filter is None:
        return sorted(rows, key=lambda r: r["image_id"])
    col, val = col_filter
    return sorted([r for r in rows if r.get(col) == val], key=lambda r: r["image_id"])


def run_model_blind_eval(model_tag: str, run_dir: str, dataset_name: str,
                         source_ref_split: str, source_eval_split: str,
                         target_specs: list[dict],
                         eval_n32: bool, eval_n64: bool,
                         n_src_ref: int, n_tgt_calib: int, n_tgt_fb: int,
                         seed: int, device, batch_size: int = 32, coco_workers: int = 10) -> dict:
    t0 = time.time()
    print(f"\n================ EXP 5 BLIND EVAL: {model_tag} ({dataset_name}) | n32={eval_n32} n64={eval_n64} ================", flush=True)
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
    ckpt_bn = P._ckpt_bn_state(model, OBS_LAYERS)

    # Source ref & held-out pool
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

    P._restore_bn(model, ckpt_bn)
    src_base_dets_fb = E4.infer_dets_list(model, x_sfb, R, nc, device, batch_size=batch_size) if eval_n32 else None

    # Cache source eval view
    src_eval_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=source_eval_split),
                           key=lambda r: r["image_id"])
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
    src_eval_pack = {
        "loader": DataLoader(src_eval_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
        "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds,
    }
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}

    def _homogeneous_cbox(rows_a: list[dict], rows_b: list[dict]) -> tuple[int, int, int, int]:
        dims = {(int(float(r["width"])), int(float(r["height"]))) for r in rows_a} | {
            (int(float(r["width"])), int(float(r["height"]))) for r in rows_b
        }
        if len(dims) != 1:
            raise ValueError(f"Non-homogeneous image dimensions for single-cbox synthetic transform: {dims}")
        W0, H0 = next(iter(dims))
        g0 = S.letterbox_geometry(W0, H0, R)
        return (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    prepared_targets = []
    views_meta = {"src": (src_eval_imgs, src_eval_gts)}
    for tspec in target_specs:
        tname = tspec["name"]
        if tspec.get("synthetic_scale") is not None:
            sc_val = float(tspec["synthetic_scale"])
            cbox = _homogeneous_cbox(src_eval_rows, src_ho_rows)
            x_tpool = apply_content_brightness_scale(ds_ho.arr, sc_val, cbox)
            tpool_rows = src_ho_rows
            from bdd100k_eval_suite import ScaledContentViewDataset
            tgt_ds = ScaledContentViewDataset(src_eval_ds, sc_val, *cbox)
            tgt_eval_pack = {
                "loader": DataLoader(tgt_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": tgt_ds,
            }
            vkey, t_id_map = "src", src_id_map
        elif tspec.get("stress_mode") is not None:
            smode = tspec["stress_mode"]
            cbox = _homogeneous_cbox(src_eval_rows, src_ho_rows)
            x_tpool = apply_compound_stress_u8(ds_ho.arr, cbox, smode, base_seed=20261225, workers=8)
            tpool_rows = src_ho_rows
            tgt_ds = CompoundStressViewDataset(src_eval_ds, cbox, smode, base_seed=20261299, workers=8)
            tgt_eval_pack = {
                "loader": DataLoader(tgt_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": tgt_ds,
            }
            vkey, t_id_map = "src", src_id_map
        else:
            cfilt = tspec.get("col_filter")
            if tspec.get("calib_split") is not None:
                cal_rows_all = _load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["calib_split"], cfilt)
                cal_rows_pool = P._sample_deterministic(cal_rows_all, min(256, len(cal_rows_all)), seed)
                tgt_eval_rows = _load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
            else:
                full_t = _load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["eval_split"], cfilt)
                cal_rows_pool, tgt_eval_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=seed, calib_frac=0.5)
                cal_rows_pool = P._sample_deterministic(cal_rows_pool, min(256, len(cal_rows_pool)), seed)
                tgt_eval_rows = sorted(tgt_eval_rows, key=lambda r: r["image_id"])
            ds_tpool = CachedTensorViewDataset(cal_rows_pool, ds_root, condition, R, brightness_scale=1.0, workers=8)
            x_tpool = ds_tpool.arr.to(torch.float32) / 255.0
            tpool_rows = cal_rows_pool
            t_imgs, t_gts = ground_truth_for(tgt_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
            t_ds = CachedTensorViewDataset(tgt_eval_rows, ds_root, condition, R, brightness_scale=1.0, workers=8)
            tgt_eval_pack = {
                "loader": DataLoader(t_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True),
                "imgs": t_imgs, "gts": t_gts, "ds": t_ds,
            }
            vkey = f"tgt_{tname}"
            views_meta[vkey] = (t_imgs, t_gts)
            t_id_map = {im["image_id"]: i + 1 for i, im in enumerate(t_imgs)}
        prepared_targets.append((tspec, x_tpool, tpool_rows, tgt_eval_pack, vkey, t_id_map))

    target_results = {}
    with ProcessPoolExecutor(
        max_workers=max(1, coco_workers),
        initializer=P._init_coco_worker,
        initargs=(views_meta, classes, dataset_name),
    ) as coco_pool:
        P._restore_bn(model, ckpt_bn)
        dt_src_base = P._predict_dets_compact(model, src_eval_pack, src_id_map, R, nc, device)
        _, src_base_ap = coco_pool.submit(P._eval_compact_worker, ("src_base", "src", dt_src_base)).result()
        print(f"  Source `{source_eval_split}` baseline = {src_base_ap['primary_ap']:.2f}%", flush=True)

        for tspec, x_tpool, tpool_rows, tgt_eval_pack, vkey, t_id_map in prepared_targets:
            tname = tspec["name"]
            print(f"\n  --- Target `{tname}` (pool={x_tpool.shape[0]}, eval={len(tgt_eval_pack['imgs'])}) ---", flush=True)
            P._restore_bn(model, ckpt_bn)

            n_pool = x_tpool.shape[0]
            k_cal = min(n_tgt_calib, n_pool)
            main_idx = sorted(np.random.default_rng(seed + 13).choice(n_pool, size=k_cal, replace=False).tolist())
            fb_idx, n_sh_grp, fb_gdisj = E4.select_disjoint_feedback_indices(
                tpool_rows, main_idx, group_map, n_tgt_fb, np.random.default_rng(seed + 713)
            )
            assert set(main_idx).isdisjoint(set(fb_idx))
            idx_64 = sorted(main_idx + fb_idx)

            x_tcal_32 = x_tpool[main_idx]
            x_tfb = x_tpool[fb_idx]
            x_tcal_64 = x_tpool[idx_64]
            if eval_n32:
                fb_rows = [tpool_rows[i] for i in fb_idx]
                m_tfb = P._build_content_mask(fb_rows, R)
                x_tfb_hf = torch.flip(x_tfb, dims=[3])
                x_tfb_br = P._apply_photometric_u(x_tfb, m_tfb, np.array([math.log(1.10), 0.0, 0.0, 0.0, 0.0]))

            # Target baseline COCOeval
            dt_tbase = P._predict_dets_compact(model, tgt_eval_pack, t_id_map, R, nc, device)
            _, tgt_base_ap = coco_pool.submit(P._eval_compact_worker, ("tgt_base", vkey, dt_tbase)).result()
            base_pc = tgt_base_ap["per_class_ap50_95_pct"]

            t_entry = {
                "n_pool": int(n_pool),
                "n_calib": int(k_cal),
                "n_fb": int(len(fb_idx)),
                "n_eval": int(len(tgt_eval_pack["imgs"])),
                "n_shared_groups_cal_fb": int(n_sh_grp),
                "fb_group_disjoint": bool(fb_gdisj),
                "target_base": tgt_base_ap,
                "source_base": src_base_ap,
            }

            # --- N_cal = 32 actions + Frozen POFA-v1 feedback selection ---
            if eval_n32:
                deltas_32, phys_32 = build_action_deltas_and_physics(
                    model, ckpt_bn, x_tcal_32, src_state, W_fisher, W_joint,
                    A_phys, A3_phys, A3_joint_w, B_raw_phys, QB_joint, device, batch_size=batch_size,
                )
                P._restore_bn(model, ckpt_bn)
                base_fb = E4.infer_dets_list(model, x_tfb, R, nc, device, batch_size=batch_size)
                base_hf = E4.infer_dets_list(model, x_tfb_hf, R, nc, device, batch_size=batch_size)
                base_br = E4.infer_dets_list(model, x_tfb_br, R, nc, device, batch_size=batch_size)
                base_fb_m = E4.compute_feedback_metrics(base_fb, base_fb, base_hf, base_br, src_base_dets_fb, src_base_dets_fb, R)
                base_fb_m["fisher_norm"] = 0.0

                fb_by_action = {"keep": base_fb_m}
                futs_32 = {}
                for aname in EVAL_ACTIONS:
                    if aname == "keep":
                        continue
                    bn_d = deltas_32[aname]
                    P._apply_state_delta(model, ckpt_bn, bn_d)
                    fnorm = math.sqrt(sum(float(np.sum((W_fisher[ln] * bn_d[ln]) ** 2)) for ln in bn_d))
                    if aname in COMPACT_POOL:
                        act_fb = E4.infer_dets_list(model, x_tfb, R, nc, device, batch_size=batch_size)
                        act_hf = E4.infer_dets_list(model, x_tfb_hf, R, nc, device, batch_size=batch_size)
                        act_br = E4.infer_dets_list(model, x_tfb_br, R, nc, device, batch_size=batch_size)
                        src_act = E4.infer_dets_list(model, x_sfb, R, nc, device, batch_size=batch_size)
                        fm = E4.compute_feedback_metrics(base_fb, act_fb, act_hf, act_br, src_base_dets_fb, src_act, R)
                        fm["fisher_norm"] = round(float(fnorm), 4)
                        fb_by_action[aname] = fm
                    dt_t = P._predict_dets_compact(model, tgt_eval_pack, t_id_map, R, nc, device)
                    dt_s = P._predict_dets_compact(model, src_eval_pack, src_id_map, R, nc, device)
                    futs_32[(aname, "tgt")] = coco_pool.submit(P._eval_compact_worker, (f"n32:{aname}:tgt", vkey, dt_t))
                    futs_32[(aname, "src")] = coco_pool.submit(P._eval_compact_worker, (f"n32:{aname}:src", "src", dt_s))
                P._restore_bn(model, ckpt_bn)

                # Run FROZEN selector decisions strictly from (phys_32, fb_by_action) — zero eval labels!
                chosen_pofa = select_pofa_v1(phys_32, fb_by_action, mode="pofa_v1")
                chosen_phys = select_pofa_v1(phys_32, fb_by_action, mode="phys_only_a050")
                chosen_out = select_pofa_v1(phys_32, fb_by_action, mode="out_only_uncond")

                evals_32 = {
                    "keep": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0, "target": tgt_base_ap, "source": src_base_ap}
                }
                for aname in EVAL_ACTIONS:
                    if aname == "keep":
                        continue
                    _, mt = futs_32[(aname, "tgt")].result()
                    _, ms = futs_32[(aname, "src")].result()
                    evals_32[aname] = {
                        "d_tgt_pp": round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4),
                        "d_src_pp": round(ms["primary_ap"] - src_base_ap["primary_ap"], 4),
                        "worst_cls_delta_pp": _worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name),
                        "target": mt, "source": ms,
                    }

                t_entry["n32_physics"] = phys_32
                t_entry["n32_feedback"] = fb_by_action
                t_entry["n32_evals"] = evals_32
                t_entry["frozen_decisions"] = {
                    "pofa_v1": {"chosen": chosen_pofa, **{k: evals_32[chosen_pofa][k] for k in ("d_tgt_pp", "d_src_pp", "worst_cls_delta_pp")}},
                    "phys_only_a050": {"chosen": chosen_phys, **{k: evals_32[chosen_phys][k] for k in ("d_tgt_pp", "d_src_pp", "worst_cls_delta_pp")}},
                    "out_only_uncond": {"chosen": chosen_out, **{k: evals_32[chosen_out][k] for k in ("d_tgt_pp", "d_src_pp", "worst_cls_delta_pp")}},
                }
                p_res = t_entry["frozen_decisions"]["pofa_v1"]
                print(f"    base={tgt_base_ap['primary_ap']:.2f}% | lolo={phys_32['min_lolo_cos']:.3f} lvr={phys_32['lvr_m1_signed']:+.3f} |u|={phys_32['u_exp_abs']:.3f}", flush=True)
                print(f"    [POFA-v1 -> {chosen_pofa:19s}]: dt={p_res['d_tgt_pp']:+6.2f} ds={p_res['d_src_pp']:+6.2f} wc={p_res['worst_cls_delta_pp']:+6.2f} | "
                      f"a025={evals_32['m1_m2_interp_a025']['d_tgt_pp']:+5.2f}/{evals_32['m1_m2_interp_a025']['d_src_pp']:+5.2f} "
                      f"a050={evals_32['m1_m2_interp_a050']['d_tgt_pp']:+5.2f}/{evals_32['m1_m2_interp_a050']['d_src_pp']:+5.2f} "
                      f"std={evals_32['m1_m2_std_bn']['d_tgt_pp']:+5.2f}/{evals_32['m1_m2_std_bn']['d_src_pp']:+5.2f} "
                      f"prbn={evals_32['m1_m2_prbn_3ax_obl']['d_tgt_pp']:+5.2f}/{evals_32['m1_m2_prbn_3ax_obl']['d_src_pp']:+5.2f}", flush=True)

            # --- Equal Total Unlabeled Budget (N_cal = 64) Baseline Control ---
            if eval_n64:
                deltas_64, phys_64 = build_action_deltas_and_physics(
                    model, ckpt_bn, x_tcal_64, src_state, W_fisher, W_joint,
                    A_phys, A3_phys, A3_joint_w, B_raw_phys, QB_joint, device, batch_size=batch_size,
                )
                futs_64 = {}
                for aname in EVAL_ACTIONS:
                    if aname == "keep":
                        continue
                    P._apply_state_delta(model, ckpt_bn, deltas_64[aname])
                    dt_t = P._predict_dets_compact(model, tgt_eval_pack, t_id_map, R, nc, device)
                    dt_s = P._predict_dets_compact(model, src_eval_pack, src_id_map, R, nc, device)
                    futs_64[(aname, "tgt")] = coco_pool.submit(P._eval_compact_worker, (f"n64:{aname}:tgt", vkey, dt_t))
                    futs_64[(aname, "src")] = coco_pool.submit(P._eval_compact_worker, (f"n64:{aname}:src", "src", dt_s))
                P._restore_bn(model, ckpt_bn)

                evals_64 = {
                    "keep": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0, "target": tgt_base_ap, "source": src_base_ap}
                }
                for aname in EVAL_ACTIONS:
                    if aname == "keep":
                        continue
                    _, mt = futs_64[(aname, "tgt")].result()
                    _, ms = futs_64[(aname, "src")].result()
                    evals_64[aname] = {
                        "d_tgt_pp": round(mt["primary_ap"] - tgt_base_ap["primary_ap"], 4),
                        "d_src_pp": round(ms["primary_ap"] - src_base_ap["primary_ap"], 4),
                        "worst_cls_delta_pp": _worst_cls_delta(base_pc, mt["per_class_ap50_95_pct"], dataset_name),
                        "target": mt, "source": ms,
                    }
                t_entry["n64_physics"] = phys_64
                t_entry["n64_evals"] = evals_64
                print(f"    [N=64 eq-budget] a025={evals_64['m1_m2_interp_a025']['d_tgt_pp']:+5.2f}/{evals_64['m1_m2_interp_a025']['d_src_pp']:+5.2f} "
                      f"a050={evals_64['m1_m2_interp_a050']['d_tgt_pp']:+5.2f}/{evals_64['m1_m2_interp_a050']['d_src_pp']:+5.2f} "
                      f"seq={evals_64['m1_m2_std_seq']['d_tgt_pp']:+5.2f}/{evals_64['m1_m2_std_seq']['d_src_pp']:+5.2f} "
                      f"std={evals_64['m1_m2_std_bn']['d_tgt_pp']:+5.2f}/{evals_64['m1_m2_std_bn']['d_src_pp']:+5.2f} "
                      f"prbn={evals_64['m1_m2_prbn_3ax_obl']['d_tgt_pp']:+5.2f}/{evals_64['m1_m2_prbn_3ax_obl']['d_src_pp']:+5.2f}", flush=True)

            target_results[tname] = t_entry

    P._restore_bn(model, ckpt_bn)
    del model, src_eval_ds, src_eval_pack, prepared_targets, ds_ref, x_ref, ds_ho, x_ho
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_tag": model_tag,
        "dataset": dataset_name,
        "run_dir": run_dir,
        "imgsz": R,
        "elapsed_sec": round(time.time() - t0, 1),
        "targets": target_results,
    }


def _save_atomic(path: str, payload: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="A,B,C,D", help="Comma-separated suites: A,B,C,D")
    ap.add_argument("--n_src_ref", type=int, default=192)
    ap.add_argument("--n_tgt_calib", type=int, default=32)
    ap.add_argument("--n_tgt_fb", type=int, default=32)
    ap.add_argument("--protocol_seed", type=int, default=20261218)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--coco_workers", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "exp5_blind_validation", "exp5_results.json"))
    args = ap.parse_args()

    suites = {x.strip().upper() for x in args.suites.split(",") if x.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            master = json.load(f)
        for k, expected in [
            ("protocol_version", PROTOCOL_VERSION),
            ("pofa_v1_cfg", POFA_V1_CFG),
            ("protocol_seed", args.protocol_seed),
            ("n_src_ref", args.n_src_ref),
            ("n_tgt_calib", args.n_tgt_calib),
            ("n_tgt_fb", args.n_tgt_fb),
        ]:
            if master.get(k) != expected:
                raise ValueError(f"Existing Exp 5 JSON mismatch on `{k}`: {master.get(k)!r} vs {expected!r}")
    else:
        master = {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_seed": args.protocol_seed,
            "n_src_ref": args.n_src_ref,
            "n_tgt_calib": args.n_tgt_calib,
            "n_tgt_fb": args.n_tgt_fb,
            "pofa_v1_cfg": POFA_V1_CFG,
            "suites": {},
        }

    # --- Suite A: Cross-Architecture YOLOv8n (5 seeds s42..s46, AntMoving) ---
    if "A" in suites:
        sa = master["suites"].setdefault("A_yolov8n_cross_arch", {})
        for s in (42, 43, 44, 45, 46):
            mtag = f"yolov8n_antmoving_s{s}"
            if mtag in sa:
                print(f"[Suite A] skipping completed {mtag}", flush=True)
                continue
            sa[mtag] = run_model_blind_eval(
                mtag, f"runs/p2_yolov8n_antmoving/rgb_full_s{s}", "antmoving",
                "val", "id_test",
                [{"name": "venue_exploratory", "eval_split": "venue_exploratory"}],
                eval_n32=True, eval_n64=True,
                n_src_ref=args.n_src_ref, n_tgt_calib=args.n_tgt_calib, n_tgt_fb=args.n_tgt_fb,
                seed=args.protocol_seed, device=device, batch_size=args.batch_size, coco_workers=args.coco_workers,
            )
            _save_atomic(args.out, master)

    # --- Suite B: Unseen TiROD Real Weather Regimes (3 seeds x 4 conditions = 12 instances) ---
    if "B" in suites:
        sb = master["suites"].setdefault("B_tirod_unseen_weather", {})
        tirod_weather_specs = [
            {"name": "High_Fog", "eval_split": "venue_fog", "col_filter": ("condition", "High_Fog")},
            {"name": "High_Rain", "eval_split": "venue_rain", "col_filter": ("condition", "High_Rain")},
            {"name": "Low_Fog", "eval_split": "venue_fog", "col_filter": ("condition", "Low_Fog")},
            {"name": "Low_Rain", "eval_split": "venue_rain", "col_filter": ("condition", "Low_Rain")},
        ]
        for s in (42, 43, 44):
            mtag = f"tirod_s{s}"
            if mtag in sb:
                print(f"[Suite B] skipping completed {mtag}", flush=True)
                continue
            sb[mtag] = run_model_blind_eval(
                mtag, C.DOMAINS["tirod"]["run_dirs"][s], "tirod",
                "val", "id_test", tirod_weather_specs,
                eval_n32=True, eval_n64=True,
                n_src_ref=args.n_src_ref, n_tgt_calib=args.n_tgt_calib, n_tgt_fb=args.n_tgt_fb,
                seed=args.protocol_seed, device=device, batch_size=args.batch_size, coco_workers=args.coco_workers,
            )
            _save_atomic(args.out, master)

    # --- Suite C: BDD100K Unseen Stress & Stratified Weather Regimes (6 models x 4 regimes = 24 instances) ---
    if "C" in suites:
        sc = master["suites"].setdefault("C_bdd100k_unseen_regimes", {})
        bdd_unseen_specs = [
            {"name": "day_rainy", "calib_split": "calib_day", "eval_split": "id_test", "col_filter": ("weather", "rainy")},
            {"name": "night_rainy", "calib_split": "calib_night", "eval_split": "venue_night", "col_filter": ("weather", "rainy")},
            {"name": "synth_dark035_warm", "stress_mode": "dark035_warm"},
            {"name": "synth_dark055_blur_noise", "stress_mode": "dark055_blur_noise"},
        ]
        for dtag in ("bdd100k_none", "bdd100k_bright"):
            for s in (42, 43, 44):
                mtag = f"{dtag}_s{s}"
                if mtag in sc:
                    print(f"[Suite C] skipping completed {mtag}", flush=True)
                    continue
                sc[mtag] = run_model_blind_eval(
                    mtag, C.DOMAINS[dtag]["run_dirs"][s], "bdd100k",
                    "calib_day", "id_test", bdd_unseen_specs,
                    eval_n32=True, eval_n64=True,
                    n_src_ref=args.n_src_ref, n_tgt_calib=args.n_tgt_calib, n_tgt_fb=args.n_tgt_fb,
                    seed=args.protocol_seed, device=device, batch_size=args.batch_size, coco_workers=args.coco_workers,
                )
                _save_atomic(args.out, master)

    # --- Suite D: Strict Equal-Total-Budget (N_cal = 64) Control on Original 7 Exp 4 Regimes ---
    if "D" in suites:
        sd = master["suites"].setdefault("D_equal_budget_n64_orig7", {})
        for dtag in ("antmoving", "tirod", "bdd100k_none", "bdd100k_bright"):
            dcfg = C.DOMAINS[dtag]
            for s in (42, 43, 44):
                mtag = f"{dtag}_s{s}"
                if mtag in sd:
                    print(f"[Suite D] skipping completed {mtag}", flush=True)
                    continue
                sd[mtag] = run_model_blind_eval(
                    mtag, dcfg["run_dirs"][s], dcfg["dataset_name"],
                    dcfg["source_ref_split"], dcfg["source_eval_split"], dcfg["target_specs"],
                    eval_n32=False, eval_n64=True,
                    n_src_ref=args.n_src_ref, n_tgt_calib=args.n_tgt_calib, n_tgt_fb=args.n_tgt_fb,
                    seed=args.protocol_seed, device=device, batch_size=args.batch_size, coco_workers=args.coco_workers,
                )
                _save_atomic(args.out, master)

    print(f"\n================ EXP 5 COMPLETE -> {args.out} ================", flush=True)


if __name__ == "__main__":
    main()
