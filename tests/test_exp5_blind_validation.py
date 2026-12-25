# -*- coding: utf-8 -*-
"""Unit tests for scripts/exp5_blind_validation.py (frozen POFA-v1 rule & compound stress transforms)."""
import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import exp4_output_feedback as E4
import exp5_blind_validation as E5


class _DummyCachedDS:
    def __init__(self, arr_u8: torch.Tensor):
        self.arr = arr_u8
        self.rows = [{"image_id": f"img_{i}"} for i in range(arr_u8.shape[0])]

    def __len__(self):
        return self.arr.shape[0]


def test_apply_compound_stress_and_dataset_wrapper_parity():
    arr = torch.full((4, 3, 64, 64), 128, dtype=torch.uint8)
    arr[:, :, 16:48, :] = 200
    cbox = (16, 48, 0, 64)
    base_ds = _DummyCachedDS(arr)
    for mode in ("dark035_warm", "dark055_blur_noise"):
        out1 = E5.apply_compound_stress_u8(arr, cbox, mode, base_seed=123, workers=2)
        out2 = E5.apply_compound_stress_u8(arr, cbox, mode, base_seed=123, workers=1)
        assert torch.equal(out1, out2), f"{mode} must be deterministic across worker counts"
        pad_val = 128.0 / 255.0
        assert torch.allclose(out1[:, :, :16, :], torch.full_like(out1[:, :, :16, :], pad_val))
        assert torch.allclose(out1[:, :, 48:, :], torch.full_like(out1[:, :, 48:, :], pad_val))
        assert float(out1.min()) >= 0.0 and float(out1.max()) <= 1.0

        wrap = E5.CompoundStressViewDataset(base_ds, cbox, mode, base_seed=123, workers=2)
        assert len(wrap) == 4
        for idx in range(4):
            item = wrap[idx]
            assert item["image_id"] == f"img_{idx}"
            assert torch.equal(item["img"], out1[idx])


def test_select_pofa_v1_gates_tiebreak_and_exp4_parity():
    fb_ok = {
        "keep": {"tgt_ret_eff": 1.0, "src_ret_025": 1.0, "det_ratio_005": 1.0, "uncond_score_delta": 0.0, "fisher_norm": 0.0},
        "m1_m2_interp_a025": {"tgt_ret_eff": 0.95, "src_ret_025": 0.96, "det_ratio_005": 1.10, "uncond_score_delta": 0.12, "fisher_norm": 1.0},
        "m1_m2_interp_a050": {"tgt_ret_eff": 0.90, "src_ret_025": 0.93, "det_ratio_005": 1.20, "uncond_score_delta": 0.12, "fisher_norm": 2.0},
        "m1_m2_std_seq": {"tgt_ret_eff": 0.70, "src_ret_025": 0.80, "det_ratio_005": 1.50, "uncond_score_delta": 0.30, "fisher_norm": 4.0},
        "m1_m2_prbn_3ax_obl": {"tgt_ret_eff": 0.92, "src_ret_025": 0.94, "det_ratio_005": 1.15, "uncond_score_delta": 0.09, "fisher_norm": 1.8},
    }
    phys_good = {"min_lolo_cos": 0.85, "lvr_m1_signed": -0.50, "u_exp_abs": 0.35}
    # Tie on uncond_score_delta=0.12 must break in favor of smaller fisher_norm (a025 < a050)
    assert E5.select_pofa_v1(phys_good, fb_ok, mode="pofa_v1") == "m1_m2_interp_a025"

    # Exact parity with E4._make_selector(**POFA_V1_CFG, allowed_actions=COMPACT_POOL)
    e4_fn = E4._make_selector(**E5.POFA_V1_CFG, allowed_actions=E5.COMPACT_POOL)
    for phys in [
        phys_good,
        {"min_lolo_cos": 0.35, "lvr_m1_signed": -0.50, "u_exp_abs": 0.35},
        {"min_lolo_cos": 0.85, "lvr_m1_signed": +0.60, "u_exp_abs": 0.35},
        {"min_lolo_cos": 0.85, "lvr_m1_signed": -0.10, "u_exp_abs": 0.01},
    ]:
        inst = {"physics": phys, "actions": {k: {"feedback": v} for k, v in fb_ok.items()}}
        assert E5.select_pofa_v1(phys, fb_ok, mode="pofa_v1") == e4_fn(inst)

    # phys_only_a050
    assert E5.select_pofa_v1(phys_good, fb_ok, mode="phys_only_a050") == "m1_m2_interp_a050"
    assert E5.select_pofa_v1({"min_lolo_cos": 0.35, "lvr_m1_signed": -0.50, "u_exp_abs": 0.35}, fb_ok, mode="phys_only_a050") == "keep"

    # All non-keep actions unsafe -> falls back to keep
    fb_unsafe = {k: dict(v, src_ret_025=0.50) if k != "keep" else v for k, v in fb_ok.items()}
    assert E5.select_pofa_v1(phys_good, fb_unsafe, mode="pofa_v1") == "keep"
