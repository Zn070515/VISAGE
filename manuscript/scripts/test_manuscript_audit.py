#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adversarial & Regression Unit Tests for VISAGE Manuscript Verification Scripts.

Explicitly tests BOTH Round-3 adversarial counterexamples:
  1. Strict-audit counterexample: all 21 files exist and POFA matches, but Suite D / N=64
     are missing, AntMoving has duplicate/cross-split IDs, and BDD train/val share a clip
     prefix -> MUST return non-zero exit code with explicit FAIL/MISSING checks!
  2. Safe-oracle counterexample: keep=(0,0), a025=(+1.0, -3.0 unsafe), a050=(+0.5, 0.0 safe),
     POFA chooses unsafe a025 -> MUST classify as `unsafe_intervention` (NOT safe capture!)
     and MUST NOT produce negative safe-subset regret (-0.5 pp)!
  3. Conditional Stage-1, policy-disagreement, and physics-gate confusion matrix verification.
  4. Fig. 2(a) strict counterfactual pixel-modification check (zero silent fallback).
"""
from __future__ import annotations
import csv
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


def test_safe_oracle_adversarial_counterexample():
    """Round-3 P0-2 counterexample: unsafe positive action MUST NOT count as safe capture
    and MUST NOT yield negative safe-oracle regret.
    """
    fb = {
        "keep": {"tgt_ret_eff": 1.0, "src_ret_025": 1.0, "det_ratio_005": 1.0, "uncond_score_delta": 0.0, "fisher_norm": 0.0},
        "m1_m2_interp_a025": {"tgt_ret_eff": 0.90, "src_ret_025": 0.95, "det_ratio_005": 1.0, "uncond_score_delta": 0.25, "fisher_norm": 1.0},
        "m1_m2_interp_a050": {"tgt_ret_eff": 0.90, "src_ret_025": 0.95, "det_ratio_005": 1.0, "uncond_score_delta": 0.10, "fisher_norm": 2.0},
        "m1_m2_std_seq": {"tgt_ret_eff": 0.50, "src_ret_025": 0.50, "det_ratio_005": 2.0, "uncond_score_delta": 0.0, "fisher_norm": 4.0},
        "m1_m2_prbn_3ax_obl": {"tgt_ret_eff": 0.50, "src_ret_025": 0.50, "det_ratio_005": 2.0, "uncond_score_delta": 0.0, "fisher_norm": 3.0},
    }
    phys_pass = {"min_lolo_cos": 0.85, "lvr_m1_signed": -0.2, "u_exp_abs": 0.2}
    phys_fail = {"min_lolo_cos": 0.20, "lvr_m1_signed": 0.5, "u_exp_abs": 0.01}

    inst_unsafe = {
        "key": "counterexample_unsafe",
        "physics": phys_pass,
        "feedback": fb,
        "evals": {
            "keep": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
            "m1_m2_interp_a025": {"d_tgt_pp": 1.0, "d_src_pp": -3.0, "worst_cls_delta_pp": 0.0},  # UNSAFE!
            "m1_m2_interp_a050": {"d_tgt_pp": 0.5, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},   # SAFE ORACLE!
            "m1_m2_std_seq": {"d_tgt_pp": -1.0, "d_src_pp": -4.0, "worst_cls_delta_pp": -4.0},
            "m1_m2_prbn_3ax_obl": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
        },
    }
    # Second instance: safe capture with regret 0.2 pp
    inst_safe_cap = {
        "key": "safe_capture_with_regret",
        "physics": phys_pass,
        "feedback": fb,
        "evals": {
            "keep": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
            "m1_m2_interp_a025": {"d_tgt_pp": 0.3, "d_src_pp": -0.1, "worst_cls_delta_pp": -0.1},  # POFA picks a025 (safe!)
            "m1_m2_interp_a050": {"d_tgt_pp": 0.5, "d_src_pp": -0.2, "worst_cls_delta_pp": -0.2},  # Oracle picks a050
            "m1_m2_std_seq": {"d_tgt_pp": -1.0, "d_src_pp": -4.0, "worst_cls_delta_pp": -4.0},
            "m1_m2_prbn_3ax_obl": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
        },
    }
    # Third instance: physics gate rejects, but safe positive exists -> missed safe opportunity
    inst_missed = {
        "key": "phys_reject_missed",
        "physics": phys_fail,
        "feedback": fb,
        "evals": {
            "keep": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
            "m1_m2_interp_a025": {"d_tgt_pp": 0.8, "d_src_pp": -0.1, "worst_cls_delta_pp": -0.1},
            "m1_m2_interp_a050": {"d_tgt_pp": 0.4, "d_src_pp": -0.2, "worst_cls_delta_pp": -0.2},
            "m1_m2_std_seq": {"d_tgt_pp": -1.0, "d_src_pp": -4.0, "worst_cls_delta_pp": -4.0},
            "m1_m2_prbn_3ax_obl": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
        },
    }

    res = ADR._compute_decision_analysis([inst_unsafe, inst_safe_cap, inst_missed])
    tax = res["decision_taxonomy"]
    assert tax["unsafe_intervention"] == 1, f"Expected 1 unsafe intervention, got {tax}"
    assert tax["safe_opportunity_captured"] == 1, f"Unsafe action wrongly counted as safe capture: {tax}"
    assert tax["safe_opportunity_missed"] == 1, f"Expected 1 missed opportunity: {tax}"
    # Safe regret over {inst_safe_cap (0.2), inst_missed (0.8)} must be +0.50 (strictly >= 0, NEVER negative!)
    sr = res["safe_subset_regret"]
    assert sr["n_safe_instances"] == 2
    assert sr["n_unsafe_excluded"] == 1
    assert abs(sr["mean_regret_pp"] - 0.5) < 1e-6, f"Unexpected safe regret: {sr}"
    # Physics gate confusion matrix: 2 pass & safe_pos, 1 reject & safe_pos
    cm = res["physics_gate_confusion_vs_safe_pos"]
    assert cm["pass_and_safe_pos_exists"] == 2
    assert cm["reject_and_safe_pos_exists"] == 1
    # Disagreement vs phys_only_a050: 2 disagreements (inst_unsafe and inst_safe_cap)
    assert res["disagreement_vs_phys_a050"]["n_disagree"] == 2
    assert res["stage1_passed_subset"]["n_stage1_passed"] == 2


def test_strict_audit_adversarial_counterexample_fails():
    """Round-3 P0-1 counterexample: all 21 files exist, but Suite D & N=64 are missing,
    AntMoving has duplicate/cross-split IDs, and BDD train/val share a clip prefix.
    Strict audit MUST exit non-zero and flag exact FAIL/MISSING checks!
    """
    with tempfile.TemporaryDirectory() as tmp:
        # Create all 21 expected artifact files
        for rel in ADR.KEY_ARTIFACTS:
            p = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if rel.endswith(".json"):
                json.dump({"stub": True}, open(p, "w", encoding="utf-8"))
            else:
                with open(p, "w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["image_id", "split", "group_id"])
                    w.writerow(["img1", "train", "g1"])

        # Corrupt AntMoving manifest/split with duplicates & cross-split ID
        with open(os.path.join(tmp, "deliverables", "data_manifest.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "relative_image_path"])
            w.writerow(["dup_img", "a.jpg"])
            w.writerow(["dup_img", "a.jpg"])
        with open(os.path.join(tmp, "deliverables", "split_candidate.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "split"])
            w.writerow(["dup_img", "train"])
            w.writerow(["dup_img", "val"])

        # Corrupt BDD100K split with train/val shared prefix
        with open(os.path.join(tmp, "deliverables", "bdd100k_split.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "split", "group_id"])
            w.writerow(["leak1111-a", "train", "leak1111"])
            w.writerow(["leak1111-b", "val", "leak1111"])
            w.writerow(["cday0001-a", "calib_day", "cday0001"])
            w.writerow(["cnig0001-a", "calib_night", "cnig0001"])

        # Write minimal exp5_results.json WITHOUT Suite D and WITHOUT n64_evals
        fb_zero = {
            a: {"tgt_ret_eff": 1.0, "src_ret_025": 1.0, "det_ratio_005": 1.0,
                "uncond_score_delta": 0.0, "fisher_norm": 0.0, "low_support_025": False, "n_base_025": 10}
            for a in ADR.COMPACT_POOL
        }
        ev_zero = {a: {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0} for a in ADR.COMPACT_POOL + ["m1_m2_std_bn"]}
        exp5_stub = {
            "pofa_v1_cfg": ADR.POFA_V1_CFG,
            "suites": {
                "A_v8n": {
                    "m1": {
                        "targets": {
                            "t1": {
                                "n32_physics": {"min_lolo_cos": 0.2, "lvr_m1_signed": 0.5, "u_exp_abs": 0.01},
                                "n32_feedback": fb_zero,
                                "n32_evals": ev_zero,
                                "frozen_decisions": {
                                    "pofa_v1": {"chosen": "keep", "d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
                                    "phys_only_a050": {"chosen": "keep", "d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
                                    "out_only_uncond": {"chosen": "keep", "d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
                                },
                            }
                        }
                    }
                }
            },
        }
        json.dump(exp5_stub, open(os.path.join(tmp, "runs", "exp5_blind_validation", "exp5_results.json"), "w", encoding="utf-8"))
        json.dump({"models": {}}, open(os.path.join(tmp, "runs", "exp4_output_feedback", "exp4_results.json"), "w", encoding="utf-8"))

        out_p = os.path.join(tmp, "audit_out.json")
        rep, code = ADR.run_audit(root_dir=tmp, out_path=out_p, strict=True)
        assert code != 0, f"Strict audit wrongly passed adversarial counterexample (code={code})!"
        by_id = {c["claim_id"]: c["status"] for c in rep["checks"]}
        assert by_id.get("C31_suiteD_presence") == "MISSING", f"Missing Suite D not flagged: {by_id}"
        assert by_id.get("C32_blind41_n64_a025_presence") == "MISSING", f"Missing N=64 baseline not flagged: {by_id}"
        assert by_id.get("DATA_ANTM_MANIFEST_DUPLICATES") == "FAIL", f"AntMoving duplicate ID not flagged: {by_id}"
        assert by_id.get("DATA_ANTM_CROSS_SPLIT_IDS") == "FAIL", f"AntMoving cross-split ID not flagged: {by_id}"
        assert by_id.get("DATA_BDD_DISJOINT_train_val") == "FAIL", f"BDD train/val prefix leak not flagged: {by_id}"


if __name__ == "__main__":
    test_fig2a_strict_counterfactual_modifies_pixels()
    test_safe_oracle_adversarial_counterexample()
    test_strict_audit_adversarial_counterexample_fails()
    print("ALL ROUND-3 ADVERSARIAL & REGRESSION MANUSCRIPT UNIT TESTS PASSED")
