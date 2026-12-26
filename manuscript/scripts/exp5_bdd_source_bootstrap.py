#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0-2 Desktop Script: Exact 2,000-Replicate Paired Group-Level COCO AP Bootstrap
for BDD100K Suite C (24 Unseen Extension Instances: POFA-v1 vs. phys_only_a050 vs. phys_only_a025).

Directly closes Round-4 Major 5 (validating whether the 0.365 pp / 74.9% source-domain
degradation reduction on BDD100K Suite C exceeds evaluation-set sampling uncertainty under
the exact shared-checkpoint, shared-`id_test` group-bootstrap structure).

Protocol discipline:
  - Zero retraining; uses the 6 existing frozen BDD100K checkpoints (`pre640_none_s42..44`,
    `pre640_bright_s42..44`) and exact frozen actions/calibration protocol from
    `runs/exp5_blind_validation/exp5_results.json`.
  - Deduplicates `keep` (runs `id_test` ONCE per checkpoint for baseline) and only runs GPU
    inference for unique non-`keep` actions chosen by {POFA-v1, phys_only_a050, phys_only_a025}.
  - Uses IEEE-754-exact fast COCO AP recomputation (`scripts/prbn_p0_group_bootstrap.py`)
    with identical 8-hex clip-prefix group draws shared across all 6 checkpoints & all 24
    instances on `id_test` (3,451 groups).
"""
from __future__ import annotations
import argparse
import collections
import gc
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pred_provenance(
    mtag: str,
    tname: str,
    aname: str,
    ckpt_sha256: str,
    split_sha256: str,
    exp5_sha256: str,
    eval_ids_sha256: str,
    protocol_seed: int,
    n_src_ref: int,
    n_tgt_calib: int,
    n_eval_imgs: int,
    imgsz: int = 640,
    conf_thres: float = 0.001,
) -> dict:
    return {
        "schema_version": 2,
        "mtag": mtag,
        "tname": tname,
        "aname": aname,
        "ckpt_sha256": ckpt_sha256,
        "split_sha256": split_sha256,
        "exp5_sha256": exp5_sha256,
        "eval_ids_sha256": eval_ids_sha256,
        "protocol_seed": int(protocol_seed),
        "n_src_ref": int(n_src_ref),
        "n_tgt_calib": int(n_tgt_calib),
        "n_eval_imgs": int(n_eval_imgs),
        "imgsz": int(imgsz),
        "conf_thres": float(conf_thres),
    }


def is_pred_cache_valid(npz_path: str, expected_prov: dict) -> bool:
    """Return True iff cached .npz AND provenance sidecar exist, match expected provenance,
    match the recorded .npz SHA-256 digest, and contain a valid (N, 7) `dets` array."""
    prov_path = npz_path + ".prov.json"
    if not (os.path.exists(npz_path) and os.path.exists(prov_path)):
        return False
    try:
        stored = json.load(open(prov_path, "r", encoding="utf-8"))
        npz_sha_stored = stored.pop("npz_sha256", None)
        if stored != expected_prov:
            return False
        if not npz_sha_stored or _file_sha256(npz_path) != npz_sha_stored:
            return False
        with np.load(npz_path) as z:
            if "dets" not in z:
                return False
            arr = z["dets"]
            if arr.ndim != 2 or arr.shape[1] != 7:
                return False
        return True
    except Exception:
        return False


def save_pred_cache_atomic(npz_path: str, dets: np.ndarray, expected_prov: dict) -> None:
    """Atomically write compact prediction .npz and matching provenance sidecar with .npz SHA-256."""
    tmp_npz = npz_path + ".tmp.npz"
    np.savez_compressed(tmp_npz, dets=dets.astype(np.float32))
    os.replace(tmp_npz, npz_path)
    prov = dict(expected_prov)
    prov["npz_sha256"] = _file_sha256(npz_path)
    tmp_prov = npz_path + ".prov.tmp.json"
    with open(tmp_prov, "w", encoding="utf-8", newline="\n") as pf:
        json.dump(prov, pf, indent=2)
    os.replace(tmp_prov, npz_path + ".prov.json")


def _compute_ci_summary(diffs_pp: np.ndarray) -> dict:
    """Summarize paired bootstrap differences (in percentage points) with 95% percentile CI
    and exact sign-reversal count (no extrapolated tiny p-values)."""
    pt = float(np.mean(diffs_pp))
    lo, hi = np.percentile(diffs_pp, [2.5, 97.5])
    if pt >= 0:
        n_rev = int(np.sum(diffs_pp <= 0.0))
    else:
        n_rev = int(np.sum(diffs_pp >= 0.0))
    return {
        "boot_mean_pp": round(pt, 4),
        "ci95_lo_pp": round(float(lo), 4),
        "ci95_hi_pp": round(float(hi), 4),
        "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
        "n_sign_reversals": n_rev,
        "n_reps": int(len(diffs_pp)),
    }


def main():
    ap = argparse.ArgumentParser(description="BDD100K Suite C (24 inst) exact paired group-bootstrap CI.")
    ap.add_argument("--exp5-json", default=os.path.join(ROOT, "runs", "exp5_blind_validation", "exp5_results.json"))
    ap.add_argument("--preds-dir", default=os.path.join(ROOT, "runs", "exp5_blind_validation", "suite_c_preds"))
    ap.add_argument("--n-reps", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=20261226)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "manuscript", "data", "bdd_suite_c_bootstrap_2000.json"))
    args = ap.parse_args()

    if not os.path.exists(args.exp5_json):
        print(f"ERROR: Exp 5 JSON not found: {args.exp5_json}", file=sys.stderr)
        sys.exit(1)

    import torch
    from torch.utils.data import DataLoader
    from visage import data as D, external as X, sampling as S
    from train_pilot import build_model, ground_truth_for
    from bdd100k_eval_suite import CachedTensorViewDataset
    from bn_safety_observables import exact_stats_multi_layer_single_pass
    import prbn_gate0 as P
    import prbn_v2_confirm as C
    import prbn_p0_group_bootstrap as B
    import exp4_output_feedback as E4
    import exp5_blind_validation as E5

    t0 = time.time()
    exp5 = json.load(open(args.exp5_json, "r", encoding="utf-8"))
    sc_data = exp5["suites"]["C_bdd100k_unseen_regimes"]
    protocol_seed = int(exp5.get("protocol_seed", 20261218))
    n_src_ref = int(exp5.get("n_src_ref", 192))
    n_tgt_calib = int(exp5.get("n_tgt_calib", 32))
    n_tgt_fb = int(exp5.get("n_tgt_fb", 32))
    cfg = exp5["pofa_v1_cfg"]

    ds_cfg = X.resolve_dataset("bdd100k", ROOT)
    classes = ds_cfg["classes"]
    nc = len(classes)
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    group_map = E4._load_group_map(ds_cfg["split_csv"])
    eval_cat_ids = [i + 1 for i, c in enumerate(classes) if c != "train"]  # 9 supported classes

    bdd_unseen_specs = {
        "day_rainy": {"name": "day_rainy", "calib_split": "calib_day", "eval_split": "id_test", "col_filter": ("weather", "rainy")},
        "night_rainy": {"name": "night_rainy", "calib_split": "calib_night", "eval_split": "venue_night", "col_filter": ("weather", "rainy")},
        "synth_dark035_warm": {"name": "synth_dark035_warm", "stress_mode": "dark035_warm"},
        "synth_dark055_blur_noise": {"name": "synth_dark055_blur_noise", "stress_mode": "dark055_blur_noise"},
    }

    # Load shared `id_test` source view ONCE
    src_eval_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="id_test"),
                           key=lambda r: r["image_id"])
    src_eval_imgs, src_eval_gts = ground_truth_for(src_eval_rows, "rgb_full", ds_root, R=640, classes=classes, annotation_loader=ann_loader)
    src_eval_ds = CachedTensorViewDataset(src_eval_rows, ds_root, "rgb_full", 640, brightness_scale=1.0, workers=8)
    src_eval_loader = DataLoader(src_eval_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval, pin_memory=True)
    src_eval_pack = {"loader": src_eval_loader, "imgs": src_eval_imgs, "gts": src_eval_gts, "ds": src_eval_ds}
    src_id_map = {im["image_id"]: i + 1 for i, im in enumerate(src_eval_imgs)}

    all_src_ref = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="calib_day"),
                         key=lambda r: r["image_id"])
    perm_s = np.random.default_rng(protocol_seed).permutation(len(all_src_ref))
    n_ref = min(n_src_ref, max(64, len(all_src_ref) - 64))
    n_ho = min(128, len(all_src_ref) - n_ref)
    src_ref_rows = sorted([all_src_ref[i] for i in perm_s[:n_ref]], key=lambda r: r["image_id"])
    src_ho_rows = sorted([all_src_ref[i] for i in perm_s[n_ref:n_ref + n_ho]], key=lambda r: r["image_id"])

    ds_ref = CachedTensorViewDataset(src_ref_rows, ds_root, "rgb_full", 640, brightness_scale=1.0, workers=8)
    x_ref = ds_ref.arr.to(torch.float32) / 255.0
    m_ref = P._build_content_mask(src_ref_rows, 640)
    _, gts_ref = ground_truth_for(src_ref_rows, "rgb_full", ds_root, R=640, classes=classes, annotation_loader=ann_loader)
    ds_ho = CachedTensorViewDataset(src_ho_rows, ds_root, "rgb_full", 640, brightness_scale=1.0, workers=8)

    W0, H0 = int(float(src_eval_rows[0]["width"])), int(float(src_eval_rows[0]["height"]))
    g0 = S.letterbox_geometry(W0, H0, 640)
    cbox = (g0["oy"], g0["oy"] + g0["nh"], g0["ox"], g0["ox"] + g0["nw"])

    # Pre-build target calibration pools for all 4 unseen BDD regimes
    tpools = {}
    for tname, tspec in bdd_unseen_specs.items():
        if tspec.get("stress_mode") is not None:
            x_tp = E5.apply_compound_stress_u8(ds_ho.arr, cbox, tspec["stress_mode"], base_seed=20261225, workers=8)
        else:
            cal_all = E5._load_manifest_rows_filtered(ds_cfg["manifest_csv"], ds_cfg["split_csv"], tspec["calib_split"], tspec.get("col_filter"))
            cal_pool = P._sample_deterministic(cal_all, min(256, len(cal_all)), protocol_seed)
            x_tp = CachedTensorViewDataset(cal_pool, ds_root, "rgb_full", 640, brightness_scale=1.0, workers=8).arr.to(torch.float32) / 255.0
        n_p = x_tp.shape[0]
        main_idx = sorted(np.random.default_rng(protocol_seed + 13).choice(n_p, size=min(n_tgt_calib, n_p), replace=False).tolist())
        tpools[tname] = x_tp[main_idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.preds_dir, exist_ok=True)

    # Phase 1: Generate compact `id_test` prediction .npz files ONLY for unique (model, target, action)
    # needed by {keep, pofa_v1, phys_only_a050, phys_only_a025}, validating provenance BEFORE skipping.
    policy_choices = {}  # (mtag, tname) -> {policy: action_name}
    needed_npz = {}      # key -> npz_path
    split_sha = _file_sha256(ds_cfg["split_csv"])
    exp5_sha = _file_sha256(args.exp5_json)
    eval_ids_sha = hashlib.sha256("\n".join(im["image_id"] for im in src_eval_imgs).encode("utf-8")).hexdigest()

    for dtag in ("bdd100k_none", "bdd100k_bright"):
        for s in (42, 43, 44):
            mtag = f"{dtag}_s{s}"
            m_entry = sc_data[mtag]
            run_dir = C.DOMAINS[dtag]["run_dirs"][s]
            ck_path = os.path.join(ROOT, run_dir, "best.pt")
            ckpt_sha = _file_sha256(ck_path)

            # Determine unique needed (target, action) pairs for this checkpoint
            unique_nonkeep = set()
            for tname in bdd_unseen_specs:
                td = m_entry["targets"][tname]
                phys = td["n32_physics"]
                phys_ok = not (
                    phys["min_lolo_cos"] < cfg["lolo_thr"]
                    or phys["lvr_m1_signed"] > cfg["lvr_max"]
                    or phys["u_exp_abs"] < cfg["u_exp_min"]
                )
                a_pofa = td["frozen_decisions"]["pofa_v1"]["chosen"]
                a_p50 = td["frozen_decisions"]["phys_only_a050"]["chosen"]
                a_p25 = "m1_m2_interp_a025" if phys_ok else "keep"
                policy_choices[(mtag, tname)] = {
                    "keep": "keep",
                    "pofa_v1": a_pofa,
                    "phys_only_a050": a_p50,
                    "phys_only_a025": a_p25,
                }
                for a in (a_pofa, a_p50, a_p25):
                    if a != "keep":
                        unique_nonkeep.add((tname, a))

            # Validate BOTH .npz existence AND exact provenance sidecar before reusing any cache
            candidate_jobs = [("keep", "keep", os.path.join(args.preds_dir, f"{mtag}__keep__src.npz"))]
            for tname, aname in sorted(unique_nonkeep):
                candidate_jobs.append((tname, aname, os.path.join(args.preds_dir, f"{mtag}__{tname}__{aname}__src.npz")))

            missing_jobs = []
            for tname, aname, p_npz in candidate_jobs:
                needed_npz[(mtag, tname, aname)] = p_npz
                expected_prov = build_pred_provenance(
                    mtag=mtag, tname=tname, aname=aname,
                    ckpt_sha256=ckpt_sha, split_sha256=split_sha,
                    exp5_sha256=exp5_sha, eval_ids_sha256=eval_ids_sha,
                    protocol_seed=protocol_seed, n_src_ref=n_src_ref,
                    n_tgt_calib=n_tgt_calib, n_eval_imgs=len(src_eval_imgs),
                )
                if not is_pred_cache_valid(p_npz, expected_prov):
                    missing_jobs.append((tname, aname, p_npz, expected_prov))

            if not missing_jobs:
                print(f"[{mtag}] all {len(candidate_jobs)} .npz caches verified via provenance, skipping GPU inference.", flush=True)
                continue

            print(f"[{mtag}] running GPU inference for {len(missing_jobs)} missing/stale id_test views...", flush=True)
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            model = build_model(nc, (ck.get("args") or {}).get("model_yaml", "yolo11n.yaml")).to(device)
            model.load_state_dict(ck["model"])
            model.eval()
            ckpt_bn = P._ckpt_bn_state(model, E5.OBS_LAYERS)

            src_stats = exact_stats_multi_layer_single_pass(model, x_ref, device, E5.OBS_LAYERS, batch_size=args.batch_size)
            src_state = P._stats_to_state(src_stats, E5.OBS_LAYERS)
            W_fisher = P._fisher_weights(src_stats, E5.OBS_LAYERS, "fisher")
            W_joint = P._stack_layers(W_fisher, E5.OBS_LAYERS)
            A_phys = P._compute_photometric_jacobian(model, x_ref, m_ref, device, E5.OBS_LAYERS, batch_size=args.batch_size)
            B_raw_phys, _, _ = P._compute_semantic_confounder_raw(model, x_ref, m_ref, src_ref_rows, gts_ref, classes, device, E5.OBS_LAYERS, batch_size=args.batch_size)
            A3_phys = {ln: A_phys[ln][:, E5.AX3] for ln in E5.OBS_LAYERS}
            A3_joint_w = W_joint[:, None] * P._stack_layers(A3_phys, E5.OBS_LAYERS)
            QB_joint, _ = P._orthonormal_basis(W_joint[:, None] * P._stack_layers(B_raw_phys, E5.OBS_LAYERS), energy=0.90, max_rank=8)

            deltas_cache = {}
            for tname, aname, out_npz, expected_prov in missing_jobs:
                if aname == "keep":
                    P._restore_bn(model, ckpt_bn)
                else:
                    if tname not in deltas_cache:
                        deltas_cache[tname], _ = E5.build_action_deltas_and_physics(
                            model, ckpt_bn, tpools[tname], src_state, W_fisher, W_joint,
                            A_phys, A3_phys, A3_joint_w, B_raw_phys, QB_joint, device, batch_size=args.batch_size,
                        )
                    P._apply_state_delta(model, ckpt_bn, deltas_cache[tname][aname])
                dt = P._predict_dets_compact(model, src_eval_pack, src_id_map, 640, nc, device)
                save_pred_cache_atomic(out_npz, dt, expected_prov)
                P._restore_bn(model, ckpt_bn)

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Phase 2: Extract exact fast COCO AP caches in parallel on CPU
    print(f"Extracting exact COCOeval caches for {len(needed_npz)} unique id_test .npz files...", flush=True)
    cache_by_key = {}
    ref_ap_by_key = {}
    max_err = 0.0
    jobs = [(k, p) for k, p in needed_npz.items()]
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        initializer=B._init_extract_worker,
        initargs=(src_eval_imgs, src_eval_gts, classes, eval_cat_ids),
    ) as ex:
        for key, per_cat, ref_ap, err in ex.map(B._extract_from_npz, jobs):
            cache_by_key[key] = per_cat
            ref_ap_by_key[key] = ref_ap * 100.0
            max_err = max(max_err, err)
    print(f"Exact COCOeval verification complete: max_err = {max_err:.2e}", flush=True)

    # Phase 3: Build shared 8-hex clip-prefix group bootstrap weights on `id_test` (3,451 groups)
    n_imgs = len(src_eval_imgs)
    grp_to_idxs = collections.defaultdict(list)
    for ii, im in enumerate(src_eval_imgs):
        gid = group_map.get(im["image_id"], im["image_id"].split("-")[0])
        grp_to_idxs[gid].append(ii)
    groups = [np.asarray(idxs, dtype=np.int32) for _, idxs in sorted(grp_to_idxs.items())]
    n_groups = len(groups)
    rng = np.random.default_rng(args.boot_seed)
    boot_weights = np.zeros((args.n_reps, n_imgs), dtype=np.int32)
    for r in range(args.n_reps):
        drawn = rng.integers(0, n_groups, size=n_groups)
        counts = np.bincount(drawn, minlength=n_groups)
        for g_idx, cnt in enumerate(counts):
            if cnt:
                boot_weights[r, groups[g_idx]] = cnt

    # Compute exact bootstrap AP vectors for every unique (mtag, tname, aname) ONCE
    boot_ap_by_key = {}
    for key, per_cat in cache_by_key.items():
        aps = np.empty(args.n_reps, dtype=np.float64)
        for r in range(args.n_reps):
            aps[r] = B._compute_ap_from_weights(per_cat, boot_weights[r], eval_cat_ids) * 100.0
        boot_ap_by_key[key] = aps

    def _pol_delta_vec(mtag: str, tname: str, pol: str) -> tuple[float, np.ndarray]:
        a = policy_choices[(mtag, tname)][pol]
        base_k = (mtag, "keep", "keep")
        act_k = base_k if a == "keep" else (mtag, tname, a)
        pt = ref_ap_by_key[act_k] - ref_ap_by_key[base_k]
        vec = boot_ap_by_key[act_k] - boot_ap_by_key[base_k]
        return pt, vec

    # Aggregate across all 24 Suite C instances (preserving exact shared id_test draws!)
    all_inst_keys = sorted(policy_choices.keys())
    pol_vecs = {p: np.zeros(args.n_reps, dtype=np.float64) for p in ("pofa_v1", "phys_only_a050", "phys_only_a025")}
    pol_pts = {p: 0.0 for p in ("pofa_v1", "phys_only_a050", "phys_only_a025")}
    per_regime_out = {}

    for dtag in ("bdd100k_none", "bdd100k_bright"):
        for tname in bdd_unseen_specs:
            rkey = f"{dtag}__{tname}"
            r_vecs = {p: np.zeros(args.n_reps, dtype=np.float64) for p in pol_vecs}
            r_pts = {p: 0.0 for p in pol_pts}
            for s in (42, 43, 44):
                mtag = f"{dtag}_s{s}"
                for p in pol_vecs:
                    pt, vec = _pol_delta_vec(mtag, tname, p)
                    r_pts[p] += pt / 3.0
                    r_vecs[p] += vec / 3.0
                    pol_pts[p] += pt / len(all_inst_keys)
                    pol_vecs[p] += vec / len(all_inst_keys)
            per_regime_out[rkey] = {
                "pofa_d_src_pt": round(r_pts["pofa_v1"], 4),
                "phys_a050_d_src_pt": round(r_pts["phys_only_a050"], 4),
                "phys_a025_d_src_pt": round(r_pts["phys_only_a025"], 4),
                "pofa_minus_phys_a050": {
                    "point_diff_pp": round(r_pts["pofa_v1"] - r_pts["phys_only_a050"], 4),
                    **_compute_ci_summary(r_vecs["pofa_v1"] - r_vecs["phys_only_a050"]),
                },
                "pofa_minus_phys_a025": {
                    "point_diff_pp": round(r_pts["pofa_v1"] - r_pts["phys_only_a025"], 4),
                    **_compute_ci_summary(r_vecs["pofa_v1"] - r_vecs["phys_only_a025"]),
                },
            }

    out_payload = {
        "scope": "BDD100K Suite C (24 instances: 6 checkpoints x 4 unseen regimes), shared id_test (5,258 imgs, 3,451 groups)",
        "interpretation_caveat": (
            "Conditional on the 6 fixed checkpoints, fixed calibration subsets, and fixed frozen action choices; "
            "quantifies evaluation-set sampling uncertainty under shared-group paired resampling."
        ),
        "n_reps": args.n_reps,
        "boot_seed": args.boot_seed,
        "n_id_test_groups": n_groups,
        "max_cocoeval_parity_err": float(max_err),
        "elapsed_sec": round(time.time() - t0, 1),
        "suite_c_24_aggregate_source": {
            "pofa_v1_mean_d_src_pp": round(pol_pts["pofa_v1"], 4),
            "phys_only_a050_mean_d_src_pp": round(pol_pts["phys_only_a050"], 4),
            "phys_only_a025_mean_d_src_pp": round(pol_pts["phys_only_a025"], 4),
            "pofa_minus_phys_a050": {
                "point_diff_pp": round(pol_pts["pofa_v1"] - pol_pts["phys_only_a050"], 4),
                **_compute_ci_summary(pol_vecs["pofa_v1"] - pol_vecs["phys_only_a050"]),
            },
            "pofa_minus_phys_a025": {
                "point_diff_pp": round(pol_pts["pofa_v1"] - pol_pts["phys_only_a025"], 4),
                **_compute_ci_summary(pol_vecs["pofa_v1"] - pol_vecs["phys_only_a025"]),
            },
            "pofa_minus_keep": {
                "point_diff_pp": round(pol_pts["pofa_v1"], 4),
                **_compute_ci_summary(pol_vecs["pofa_v1"]),
            },
        },
        "per_regime_source": per_regime_out,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"Saved BDD100K Suite C 2,000-rep paired bootstrap -> {args.out}")
    print(json.dumps(out_payload["suite_c_24_aggregate_source"], indent=2))


if __name__ == "__main__":
    main()
