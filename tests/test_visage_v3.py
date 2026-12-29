# -*- coding: utf-8 -*-
"""Unit tests for VISAGE v3 core mathematics & primitives (E1 Tomography, E2 Posterior, E3 Reachability)."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from visage.v3_tomography import (
    apply_image_intervention_tensor,
    build_36_interventions,
    build_unified_trajectories_and_diagnostics,
    effective_rank_2d,
    run_unsupervised_oed_analysis,
)
from v3_e2_vfm_matrix import _match_label_to_cls_id, build_trichannel_correlated_posterior
from v3_e3_reachability import analyze_subspace_reachability


def test_e1_36_interventions_and_pixel_transforms():
    specs = build_36_interventions()
    assert len(specs) == 36
    assert len({s.name for s in specs}) == 36
    x = torch.rand(2, 3, 64, 64)
    for sp in specs:
        if sp.kind in ("native_scale", "tile_2x2"):
            continue
        y = apply_image_intervention_tensor(x, sp)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
        assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0


def test_e1_effective_rank_monotonicity():
    # Rank-1 spatially varying feature map should have effective rank ~1; isotropic noise has high effective rank
    v = torch.randn(1, 32, 1, 1)
    s_map = torch.randn(1, 1, 16, 16)
    f_low = s_map * v + 1e-4 * torch.randn(1, 32, 16, 16)
    f_high = torch.randn(1, 32, 16, 16)
    r_low = effective_rank_2d(f_low)
    r_high = effective_rank_2d(f_high)
    assert r_low < 2.0
    assert r_high > r_low * 10.0


def test_e1_trajectory_h1_h2_synthetic_separation():
    specs = build_36_interventions()
    # 2 synthetic images, 1 recoverable FN (corroborated across many axes) + 1 narrow-spike FP (only 1 intervention)
    post_by_spec = {}
    prenms_by_spec = {}
    for ki, sp in enumerate(specs):
        p_list, pn_list = [], []
        for _ in range(2):
            boxes, scores, clss = [], [], []
            # Stable orig TP at [10,10,50,50]
            boxes.append([10, 10, 50, 50]); scores.append(0.82); clss.append(0)
            # Recoverable FN at [100,100,150,150]: low in orig (0.08), high across 25 interventions (0.55)
            s_fn = 0.08 if ki == 0 else (0.55 if ki % 3 != 0 else 0.15)
            boxes.append([100, 100, 150, 150]); scores.append(s_fn); clss.append(1)
            # Narrow-spike induced FP at [200,200,240,240]: only fires on ki == 7
            if ki == 7:
                boxes.append([200, 200, 240, 240]); scores.append(0.50); clss.append(2)
            b_arr = np.array(boxes, dtype=np.float32)
            s_arr = np.array(scores, dtype=np.float32)
            c_arr = np.array(clss, dtype=np.int16)
            arr6 = np.concatenate([b_arr, s_arr[:, None], c_arr[:, None].astype(np.float32)], axis=1)
            p_list.append(arr6[arr6[:, 4] >= 0.12])
            probs = np.zeros((len(boxes), 5), dtype=np.float16)
            probs[np.arange(len(boxes)), c_arr] = s_arr.astype(np.float16)
            pn_list.append({"boxes": b_arr, "probs": probs, "max_prob": s_arr, "cls_id": c_arr})
        post_by_spec[sp.name] = p_list
        prenms_by_spec[sp.name] = pn_list

    gts = [[(0, [10, 10, 50, 50]), (1, [100, 100, 150, 150])] for _ in range(2)]
    res = build_unified_trajectories_and_diagnostics(specs, post_by_spec, prenms_by_spec, gts, nc=5, R_base=320)
    h1 = res["h1_identifiability"]
    assert h1["gt_coverage"]["orig_recall_pct"] == 50.0
    assert h1["gt_coverage"]["oracle36_recall_pct"] == 100.0
    # Unsupervised IDSI trajectory score MUST cleanly separate the corroborated FN from narrow-spike FP (AUROC = 1.0!)
    assert h1["fn_recov_vs_induced_fp_auroc"]["idsi_traj_unsup"] == 1.0


def test_e2_label_mapping_and_correlated_posterior():
    assert _match_label_to_cls_id("bicycle", "tirod", []) == 11  # maps correctly to TiROD misspelled 'bycicle'
    assert _match_label_to_cls_id("person", "bdd100k", []) == 0
    assert _match_label_to_cls_id("traffic sign", "bdd100k", []) == 9

    # Test Shared-FP Rejection and Exogenous FN Rescue!
    R = 640
    # Candidate 1: homogeneous false positive (sc=0.45), NOT seen by VFM, low DINO saliency
    # Candidate 2: homogeneous + VFM agree (sc=0.60, vfm=0.75), high DINO saliency
    # Candidate 3: Exogenous FN rescue (missed by homog, VFM=0.75, high DINO saliency + matching prototype)
    homog_dts = {1: np.array([[10, 10, 80, 80, 0.45, 0], [200, 200, 280, 280, 0.60, 1]], dtype=np.float32)}
    keep_dts = {1: np.array([[200, 200, 280, 280, 0.55, 1]], dtype=np.float32)}
    vfm_list = [np.array([[200, 200, 280, 280, 0.75, 1], [400, 400, 500, 500, 0.80, 2]], dtype=np.float32)]

    sal = np.full((1, 32, 32), 0.10, dtype=np.float16)
    sal[0, 10:15, 10:15] = 0.90   # matches [200..280]
    sal[0, 20:26, 20:26] = 0.92   # matches [400..500]
    f16 = np.zeros((1, 16, 16, 8), dtype=np.float16)
    f16[0, :, :, 0] = 0.1
    f16[0, 5:8, 5:8, :] = np.eye(8)[1]
    f16[0, 10:13, 10:13, :] = np.eye(8)[2]
    protos = np.eye(8, dtype=np.float32)[:3]

    out = build_trichannel_correlated_posterior(
        homog_dts, keep_dts, vfm_list, sal, f16, protos, [1], R=R, use_vfm=True, use_dino=True,
    )
    assert out["diag"]["n_shared_fp_rejected"] >= 1
    assert out["diag"]["n_exo_fn_rescued"] >= 1


def test_e3_reachability_orthogonal_vs_collinear():
    rng = np.random.default_rng(7)
    P = 200
    # Case A: Orthogonal Recovery & Preservation subspaces -> FRI(eps=0.05) MUST be ~1.0, cos_mean ~0.0!
    G_r = np.zeros((12, P)); G_r[:, :20] = rng.standard_normal((12, 20))
    G_p = np.zeros((16, P)); G_p[:, 20:40] = rng.standard_normal((16, 20))
    r_vals = np.ones(12) * 2.0
    res_orth = analyze_subspace_reachability(G_r, G_p, r_vals, k_max=32)
    assert res_orth["valid"]
    assert res_orth["principal_angles_cos_mean"] < 0.05
    assert res_orth["fri_by_eps"]["eps_0.05"]["fri"] > 0.95

    # Case B: Collinear Recovery & Preservation subspaces (same active coordinates) -> high conflict & tight eps slashes FRI!
    G_p_col = G_r.copy()
    G_p_col[:, :20] += 0.02 * rng.standard_normal((12, 20))
    res_col = analyze_subspace_reachability(G_r, G_p_col, r_vals, k_max=32)
    assert res_col["valid"]
    assert res_col["principal_angles_cos_mean"] > 0.95
    assert res_col["fri_by_eps"]["eps_0.05"]["fri"] < 0.25
