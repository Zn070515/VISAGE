#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for manuscript verification & figure rendering scripts (runs without private data/GPU)."""
from __future__ import annotations
import json
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "manuscript", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import render_fig2a_desktop as R2A  # noqa: E402
import audit_desktop_raw as ADR  # noqa: E402


def test_fig2a_strict_counterfactual_modifies_pixels():
    rng = np.random.default_rng(123)
    bgr = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)
    # Ensure vivid chroma so desaturation produces strong pixel diff
    bgr[:, :, 0] = 20
    bgr[:, :, 2] = 230
    gt_boxes = [(40.0, 40.0, 90.0, 90.0)]
    for v in R2A.VARIANTS:
        out, diff = R2A.apply_counterfactual_strict(bgr, gt_boxes, v, image_id="unit_test_001")
        assert out.shape == bgr.shape
        if v == "none":
            assert diff == 0.0
        else:
            assert diff > 1.0, f"Variant {v} failed to modify image (diff={diff})"


def test_audit_desktop_raw_stage_split_and_exit_codes():
    # Verify Stage-1 phys_reject vs Stage-2 fb_abstain vs active classification
    fb_ok = {
        "keep": {"tgt_ret_eff": 1.0, "src_ret_025": 1.0, "det_ratio_005": 1.0, "uncond_score_delta": 0.0, "fisher_norm": 0.0},
        "m1_m2_interp_a025": {"tgt_ret_eff": 0.90, "src_ret_025": 0.95, "det_ratio_005": 1.10, "uncond_score_delta": 0.08, "fisher_norm": 1.0},
        "m1_m2_interp_a050": {"tgt_ret_eff": 0.85, "src_ret_025": 0.93, "det_ratio_005": 1.20, "uncond_score_delta": 0.12, "fisher_norm": 2.0},
        "m1_m2_std_seq": {"tgt_ret_eff": 0.60, "src_ret_025": 0.70, "det_ratio_005": 1.50, "uncond_score_delta": 0.20, "fisher_norm": 4.0},
        "m1_m2_prbn_3ax_obl": {"tgt_ret_eff": 0.88, "src_ret_025": 0.94, "det_ratio_005": 1.05, "uncond_score_delta": 0.05, "fisher_norm": 0.8},
    }
    fb_all_blocked = {k: dict(v, src_ret_025=0.80 if k != "keep" else 1.0) for k, v in fb_ok.items()}

    act1, st1 = ADR._select_pofa_from_records({"min_lolo_cos": 0.30, "lvr_m1_signed": -0.2, "u_exp_abs": 0.2}, fb_ok)
    assert (act1, st1) == ("keep", "phys_reject")

    act2, st2 = ADR._select_pofa_from_records({"min_lolo_cos": 0.80, "lvr_m1_signed": -0.2, "u_exp_abs": 0.2}, fb_all_blocked)
    assert (act2, st2) == ("keep", "fb_abstain")

    act3, st3 = ADR._select_pofa_from_records({"min_lolo_cos": 0.80, "lvr_m1_signed": -0.2, "u_exp_abs": 0.2}, fb_ok)
    assert (act3, st3) == ("m1_m2_interp_a050", "active")

    # Verify --strict exits non-zero when raw files are absent in an empty temp root
    with tempfile.TemporaryDirectory() as tmp:
        out_p = os.path.join(tmp, "audit.json")
        rep, code_loose = ADR.run_audit(root_dir=tmp, out_path=out_p, strict=False)
        assert code_loose == 0
        assert rep["summary"]["checks_missing"] > 0
        _, code_strict = ADR.run_audit(root_dir=tmp, out_path=out_p, strict=True)
        assert code_strict == 1


if __name__ == "__main__":
    test_fig2a_strict_counterfactual_modifies_pixels()
    test_audit_desktop_raw_stage_split_and_exit_codes()
    print("ALL MANUSCRIPT AUDIT UNIT TESTS PASSED")
