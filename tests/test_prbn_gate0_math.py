# -*- coding: utf-8 -*-
"""Unit tests for PR-BN v2 Gate 0 mathematical invariants (luminance matching, scale-invariant ridge, oblique deconfounding)."""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import prbn_gate0 as P


def test_oblique_inversion_eliminates_modeled_confounder():
    rng = np.random.default_rng(42)
    A = rng.standard_normal((60, 3))
    B = rng.standard_normal((60, 4))
    Q_B, _ = P._orthonormal_basis(B, energy=1.0, max_rank=4)
    u_true = np.array([-0.5, 0.2, -0.1])
    w_true = np.array([3.0, -2.5, 1.8, -4.0])
    d = A @ u_true + B @ w_true

    u_obl = P._solve_inversion(A, Q_B, d, use_oblique=True, lam_rel=0.0)
    u_ols = P._solve_inversion(A, Q_B, d, use_oblique=False, lam_rel=0.0)
    assert np.allclose(u_obl, u_true, atol=1e-8)
    assert np.linalg.norm(u_ols - u_true) > 0.5


def test_scale_invariant_ridge_is_invariant_to_global_metric_scaling():
    rng = np.random.default_rng(7)
    A = rng.standard_normal((50, 4))
    B = rng.standard_normal((50, 3))
    Q_B, _ = P._orthonormal_basis(B, energy=0.95, max_rank=3)
    d = A @ np.array([-0.4, 0.1, 0.2, -0.05]) + 0.1 * rng.standard_normal(50)

    u1 = P._solve_inversion(A, Q_B, d, use_oblique=True, lam_rel=0.05)
    u2 = P._solve_inversion(10.0 * A, Q_B, 10.0 * d, use_oblique=True, lam_rel=0.05)
    assert np.allclose(u1, u2, atol=1e-10)


def test_luminance_matched_contrasts_preserve_mean_luminance():
    rng = np.random.default_rng(123)
    luma = rng.uniform(0.1, 0.9, size=200)
    # Correlated feature (heavily correlated with luma, mimicking urban density)
    feat = -2.0 * luma + rng.normal(0.0, 0.3, size=200)
    hi, lo = P._within_luma_quartile_split(feat, luma, n_strata=4)
    assert len(hi) == len(lo) and len(hi) >= 80
    assert abs(luma[hi].mean() - luma[lo].mean()) < 0.04
    assert feat[hi].mean() > feat[lo].mean() + 0.3

    pos = np.where(feat > np.median(feat))[0].tolist()
    neg = np.where(feat <= np.median(feat))[0].tolist()
    pm, nm = P._luminance_matched_contrast(pos, neg, luma, max_luma_gap=0.05)
    # Greedy 1-to-1 matching with max_luma_gap=0.05 retains ~29% of pairs on this
    # heavily luma-correlated feature; require a substantial matched subset.
    assert len(pm) == len(nm) and len(pm) >= 25
    assert abs(luma[pm].mean() - luma[nm].mean()) < 0.02
