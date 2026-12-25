# -*- coding: utf-8 -*-
"""Unit tests for scripts/bc_gate0_probes.py (Exp 1-3 math, masking, and edge-case invariants)."""
import os, sys
import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import bc_gate0_probes as B


def test_global_logit_shift_preserves_intra_class_ranking_and_deep_background():
    torch.manual_seed(0)
    # Include deep-background probabilities well below 1e-6 (logits around -16..-18)
    raw_z = torch.linspace(-18.0, 2.0, steps=100).view(1, 1, 100).repeat(2, 5, 1)
    probs = torch.sigmoid(raw_z)
    z_rec = B.probs_to_logits(probs)
    assert torch.allclose(z_rec, raw_z, atol=1e-3), "Asymmetric clamp must preserve deep-background logits!"

    delta_b = torch.tensor([0.8, -0.5, 1.2, 0.0, 2.0])
    out = B.apply_global_logit_shift(raw_z, delta_b, gamma=1.0, is_logits=True)
    assert out.shape == probs.shape
    for b in range(2):
        for k in range(5):
            ord_before = torch.argsort(raw_z[b, k], descending=True)
            ord_after = torch.argsort(out[b, k], descending=True)
            assert torch.equal(ord_before, ord_after), "Constant per-class logit shift must preserve intra-class rank!"


def test_local_cfar_fpn_sub_and_norm_change_ranking_on_glare_vs_clean_spot():
    R = 160
    probs = torch.full((1, 2, 525), 0.02)
    p3 = probs[0, 0, :400].view(20, 20)
    p3[2:9, 2:9] = 0.30
    p3[5, 5] = 0.45   # clutter-embedded peak (high raw score, low local contrast)
    p3[15, 15] = 0.40  # isolated peak on dark 0.02 background (higher local contrast)
    probs[0, 0, :400] = p3.reshape(-1)

    for mode in ("sub", "norm"):
        out = B.apply_local_cfar_fpn(probs, R=R, mode=mode, gamma=1.0)
        assert torch.isfinite(out).all()
        out_p3 = out[0, 0, :400].view(20, 20)
        assert float(out_p3[15, 15]) > float(out_p3[5, 5]), f"Local CFAR ({mode}) should boost isolated peak over clutter peak"


def test_build_gt_fg_masks_does_not_flood_empty_images():
    R = 64
    rows = [{"image_id": "img_obj"}, {"image_id": "img_empty"}]
    gts = [{"image_id": "img_obj", "bbox_xyxy": [10.0, 10.0, 20.0, 20.0], "class_name": "a"}]
    content = torch.ones((2, 1, R, R), dtype=torch.bool)
    fg, n_empty = B.build_gt_fg_masks(rows, gts, content, R)
    assert n_empty == 1
    assert float(fg[0].sum()) == 100.0
    assert float(fg[1].sum()) == 0.0, "Empty-GT image must NOT get 100% content weight when other images have boxes!"

    # Fallback ONLY when entire pool has zero boxes
    fg_all_empty, n_empty2 = B.build_gt_fg_masks(rows, [], content, R)
    assert n_empty2 == 2
    assert float(fg_all_empty.sum()) == float(2 * R * R)


def test_weighted_and_trimmed_bn_stats_exactness_and_edge_cases():
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm2d(3)
        def forward(self, x):
            return self.bn(x)

    net = TinyNet().eval()
    torch.manual_seed(42)
    x = torch.randn(5, 3, 16, 16)  # 5 images -> unequal batches when batch_size=3
    x[:, :, 0, 0] = 100.0
    mask = torch.ones(5, 1, 16, 16)

    st_u = B.weighted_or_trimmed_bn_stats(net, x, torch.device("cpu"), ["bn"], spatial_weights=mask, trim_frac=0.0, batch_size=3)
    mu_ref = x.double().mean(dim=(0, 2, 3)).float()
    var_ref = x.double().var(dim=(0, 2, 3), unbiased=False).float()
    assert torch.allclose(st_u["bn"][0], mu_ref, atol=1e-5)
    assert torch.allclose(st_u["bn"][1], var_ref, atol=1e-4)

    mask_clean = mask.clone()
    mask_clean[:, :, 0, 0] = 0.0
    st_clean = B.weighted_or_trimmed_bn_stats(net, x, torch.device("cpu"), ["bn"], spatial_weights=mask_clean, trim_frac=0.0, batch_size=3)
    assert float(st_clean["bn"][0].abs().max()) < 0.5
    assert float(st_clean["bn"][1].max()) < 2.0

    # Trimmed with quota < H*W triggers per-image random subsampling across unequal batches
    st_trim = B.weighted_or_trimmed_bn_stats(net, x, torch.device("cpu"), ["bn"], spatial_weights=mask,
                                             trim_frac=0.05, max_samples_per_img=128, batch_size=3)
    assert float(st_trim["bn"][0].abs().max()) < 0.5
    assert float(st_trim["bn"][1].max()) < 2.0

    # Empty mask raises ValueError instead of silent NaN
    with pytest.raises(ValueError):
        B.weighted_or_trimmed_bn_stats(net, x, torch.device("cpu"), ["bn"], spatial_weights=torch.zeros_like(mask), trim_frac=0.05)


def test_channel_abn_weights_and_matched_norm_edge_cases():
    C = 8
    rng = np.random.default_rng(7)
    A = np.zeros((2 * C, 3))
    B_mat = np.zeros((2 * C, 4))
    N_mat = np.full((2 * C, 5), 0.1)
    A[:4, :] = 2.0; A[C:C + 4, :] = 2.0
    B_mat[4:8, :] = 3.0; B_mat[C + 4:2 * C, :] = 3.0
    w_f = np.ones(2 * C)
    en = B.compute_channel_abn_energies(A, B_mat, N_mat, w_f)
    w_c = B.channel_purity_weights(en["E_A"], en["E_B"], en["E_N"], beta=1.0, lam=0.5)
    assert float(w_c[:4].mean()) > 0.7
    assert float(w_c[4:].mean()) < 0.05

    d_ref = {"m1": rng.normal(size=2 * C)}
    d_abn = {"m1": B.apply_channel_weights_to_delta(d_ref["m1"], w_c)}
    W_map = {"m1": rng.uniform(0.5, 2.0, size=2 * C)}
    d_match, a_eq = B.matched_norm_scalar_delta(d_abn, d_ref, W_map, ["m1"])
    n1 = float(np.linalg.norm(W_map["m1"] * d_abn["m1"]))
    n2 = float(np.linalg.norm(W_map["m1"] * d_match["m1"]))
    assert abs(n1 - n2) < 1e-10
    assert 0.0 <= a_eq <= 1.0 + 1e-9

    # Zero d_ref must return zeros and alpha_eq == 0.0 (no 1e13 blowup)
    d_zero_out, a_zero = B.matched_norm_scalar_delta(d_abn, {"m1": np.zeros(2 * C)}, W_map, ["m1"])
    assert a_zero == 0.0
    assert float(np.linalg.norm(d_zero_out["m1"])) == 0.0
