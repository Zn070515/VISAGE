#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adversarial & Regression Unit Tests for ALL VISAGE Manuscript Verification & Closure Scripts.

Covers:
  1. Fig. 2(a) strict counterfactual pixel modification (zero silent fallback).
  2. Round-3 P0-2 safe-oracle counterexample + simple proxy baselines (`phys_score_only`, `phys_ret_only`).
  3. Round-3 P0-1 strict-audit counterexample + `pofa_v1_cfg` parity + BDD 0.365 pp check + Suite size checks.
  4. Round-4 DUA (`adapt_dua_one_shot`) mathematical test: weights frozen bit-exact, decaying momentum exact,
     BN running stats updated & restored bit-exact.
  5. Round-4 Runtime Benchmark & BDD Bootstrap import/AST verification (no broken module imports!).
  6. BDD paired bootstrap `_compute_ci_summary` sign-reversal and CI coverage checks.
"""
from __future__ import annotations
import ast
import csv
import json
import os
import sys
import tempfile
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "manuscript", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import render_fig2a_desktop as R2A  # noqa: E402
import audit_desktop_raw as ADR  # noqa: E402
import exp5_dua_baseline as DUA  # noqa: E402
import exp5_bdd_source_bootstrap as BSB  # noqa: E402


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


def test_safe_oracle_and_simple_proxy_baselines():
    fb = {
        "keep": {"tgt_ret_eff": 1.0, "src_ret_025": 1.0, "det_ratio_005": 1.0, "uncond_score_delta": 0.0, "fisher_norm": 0.0},
        "m1_m2_interp_a025": {"tgt_ret_eff": 0.90, "src_ret_025": 0.95, "det_ratio_005": 1.0, "uncond_score_delta": 0.25, "fisher_norm": 1.0},
        "m1_m2_interp_a050": {"tgt_ret_eff": 0.90, "src_ret_025": 0.95, "det_ratio_005": 1.0, "uncond_score_delta": 0.10, "fisher_norm": 2.0},
        "m1_m2_std_seq": {"tgt_ret_eff": 0.50, "src_ret_025": 0.50, "det_ratio_005": 2.0, "uncond_score_delta": 0.40, "fisher_norm": 4.0},
        "m1_m2_prbn_3ax_obl": {"tgt_ret_eff": 0.50, "src_ret_025": 0.50, "det_ratio_005": 2.0, "uncond_score_delta": 0.0, "fisher_norm": 3.0},
    }
    phys_pass = {"min_lolo_cos": 0.85, "lvr_m1_signed": -0.2, "u_exp_abs": 0.2}
    phys_fail = {"min_lolo_cos": 0.20, "lvr_m1_signed": 0.5, "u_exp_abs": 0.01}

    # Verify simple proxy baselines differ from POFA as intended:
    # - phys_score_only ignores retention/det constraints -> picks std_seq (0.40)
    # - phys_ret_only ignores score ranking -> picks largest feasible fisher_norm -> a050 (2.0)
    sp = ADR._select_simple_proxy_baselines(phys_pass, fb)
    assert sp["phys_score_only"] == "m1_m2_std_seq"
    assert sp["phys_ret_only"] == "m1_m2_interp_a050"
    assert ADR._select_simple_proxy_baselines(phys_fail, fb) == {"phys_score_only": "keep", "phys_ret_only": "keep"}

    inst_unsafe = {
        "key": "counterexample_unsafe",
        "physics": phys_pass,
        "feedback": fb,
        "evals": {
            "keep": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
            "m1_m2_interp_a025": {"d_tgt_pp": 1.0, "d_src_pp": -3.0, "worst_cls_delta_pp": 0.0},
            "m1_m2_interp_a050": {"d_tgt_pp": 0.5, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
            "m1_m2_std_seq": {"d_tgt_pp": -1.0, "d_src_pp": -4.0, "worst_cls_delta_pp": -4.0},
            "m1_m2_prbn_3ax_obl": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
        },
    }
    inst_safe_cap = {
        "key": "safe_capture_with_regret",
        "physics": phys_pass,
        "feedback": fb,
        "evals": {
            "keep": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
            "m1_m2_interp_a025": {"d_tgt_pp": 0.3, "d_src_pp": -0.1, "worst_cls_delta_pp": -0.1},
            "m1_m2_interp_a050": {"d_tgt_pp": 0.5, "d_src_pp": -0.2, "worst_cls_delta_pp": -0.2},
            "m1_m2_std_seq": {"d_tgt_pp": -1.0, "d_src_pp": -4.0, "worst_cls_delta_pp": -4.0},
            "m1_m2_prbn_3ax_obl": {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0},
        },
    }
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
    assert tax["unsafe_intervention"] == 1
    assert tax["safe_opportunity_captured"] == 1
    assert tax["safe_opportunity_missed"] == 1
    assert abs(res["safe_subset_regret"]["mean_regret_pp"] - 0.5) < 1e-6
    assert "posthoc_phys_score_only" in res["all_instances"]
    assert "posthoc_phys_ret_only" in res["stage1_passed_subset"]


def test_strict_audit_adversarial_counterexample_fails():
    with tempfile.TemporaryDirectory() as tmp:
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

        with open(os.path.join(tmp, "deliverables", "bdd100k_split.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "split", "group_id"])
            w.writerow(["leak1111-a", "train", "leak1111"])
            w.writerow(["leak1111-b", "val", "leak1111"])
            w.writerow(["cday0001-a", "calib_day", "cday0001"])
            w.writerow(["cnig0001-a", "calib_night", "cnig0001"])

        fb_zero = {
            a: {"tgt_ret_eff": 1.0, "src_ret_025": 1.0, "det_ratio_005": 1.0,
                "uncond_score_delta": 0.0, "fisher_norm": 0.0, "low_support_025": False, "n_base_025": 10}
            for a in ADR.COMPACT_POOL
        }
        ev_zero = {a: {"d_tgt_pp": 0.0, "d_src_pp": 0.0, "worst_cls_delta_pp": 0.0} for a in ADR.COMPACT_POOL + ["m1_m2_std_bn"]}
        bad_cfg = dict(ADR.POFA_V1_CFG, sret_min=0.90)  # Deliberate stale 0.90 mismatch!
        exp5_stub = {
            "pofa_v1_cfg": bad_cfg,
            "suites": {
                "A_yolov8n_cross_arch": {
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
        assert code != 0
        by_id = {c["claim_id"]: c["status"] for c in rep["checks"]}
        assert by_id.get("C30_exp5_pofa_v1_cfg_parity") == "FAIL"
        assert by_id.get("C32_bdd24_src_diff_0365") == "MISSING"
        assert by_id.get("C31_suiteD_presence") == "MISSING"
        assert by_id.get("C32_blind41_n64_a025_presence") == "MISSING"
        assert by_id.get("DATA_ANTM_MANIFEST_DUPLICATES") == "FAIL"
        assert by_id.get("DATA_ANTM_CROSS_SPLIT_IDS") == "FAIL"
        assert by_id.get("DATA_BDD_RAW_PREFIX_DISJOINT_train_val") == "FAIL"


def test_bdd_raw_prefix_overlap_catches_namespaced_group_id_bug():
    """Exact Round-5/6 P0 regression tests:
      (1) namespaced group_id ('train/abcd1234' vs 'val/daytime/abcd1234') MUST FAIL;
      (2) CSV missing eval splits ('id_test'/'venue_night') MUST NOT pass cleanly;
      (3) conflicting prefix column masking real overlap MUST trigger hard FAIL!"""
    with tempfile.TemporaryDirectory() as tmp:
        # Case 1: train vs id_test shared raw prefix + official val day/night shared raw prefix
        sp1 = os.path.join(tmp, "bdd1.csv")
        with open(sp1, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "split", "group_id", "prefix"])
            w.writerow(["bdd_train_abcd1234-0001", "train", "train/abcd1234", "abcd1234"])
            w.writerow(["bdd_val_abcd1234-0002", "id_test", "val/daytime/abcd1234", "abcd1234"])
            w.writerow(["bdd_train_aa000001-0001", "val", "train/aa000001", "aa000001"])
            w.writerow(["bdd_train_bb000001-0001", "calib_day", "train/bb000001", "bb000001"])
            w.writerow(["bdd_train_cc000001-0001", "calib_night", "train/cc000001", "cc000001"])
            w.writerow(["bdd_val_ef005678-0001", "id_test", "val/daytime/ef005678", "ef005678"])
            w.writerow(["bdd_val_ef005678-0002", "venue_night", "val/night/ef005678", "ef005678"])
        res1, checks1 = ADR.audit_bdd_all_splits_overlap(sp1, expected_counts=None, expected_val_day_night_shared=None)
        by_id1 = {c["claim_id"]: c["status"] for c in checks1}
        assert by_id1["DATA_BDD_RAW_PREFIX_TR_EV_train_id_test"] == "FAIL"
        assert res1["pairwise_raw_prefix_overlap"]["id_test__vs__train"]["n_shared_raw_prefixes"] == 1
        assert res1["disclosed_official_val_day_night_shared_raw_prefixes"] == 1

        # Case 2: missing both eval splits -> MUST emit MISSING
        sp2 = os.path.join(tmp, "bdd2.csv")
        with open(sp2, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "split", "group_id", "prefix"])
            w.writerow(["bdd_train_aa000001-0001", "train", "train/aa000001", "aa000001"])
            w.writerow(["bdd_train_bb000001-0001", "val", "train/bb000001", "bb000001"])
            w.writerow(["bdd_train_cc000001-0001", "calib_day", "train/cc000001", "cc000001"])
            w.writerow(["bdd_train_dd000001-0001", "calib_night", "train/dd000001", "dd000001"])
        _, checks2 = ADR.audit_bdd_all_splits_overlap(sp2, expected_counts=None, expected_val_day_night_shared=None)
        by_id2 = {c["claim_id"]: c["status"] for c in checks2}
        assert by_id2["DATA_BDD_REQUIRED_SPLIT_id_test"] == "MISSING"
        assert by_id2["DATA_BDD_REQUIRED_SPLIT_venue_night"] == "MISSING"

        # Case 3: forged prefix column disagreeing with image_id/group_id -> MUST FAIL!
        sp3 = os.path.join(tmp, "bdd3.csv")
        with open(sp3, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "split", "group_id", "prefix"])
            w.writerow(["bdd_train_abcd1234-0001", "train", "train/abcd1234", "abcd1234"])
            w.writerow(["bdd_val_abcd1234-0002", "id_test", "val/daytime/abcd1234", "deadbeef"])
            w.writerow(["bdd_train_aa000001-0001", "val", "train/aa000001", "aa000001"])
            w.writerow(["bdd_train_bb000001-0001", "calib_day", "train/bb000001", "bb000001"])
            w.writerow(["bdd_train_cc000001-0001", "calib_night", "train/cc000001", "cc000001"])
            w.writerow(["bdd_val_ef005678-0002", "venue_night", "val/night/ef005678", "ef005678"])
        _, checks3 = ADR.audit_bdd_all_splits_overlap(sp3, expected_counts=None, expected_val_day_night_shared=None)
        by_id3 = {c["claim_id"]: c["status"] for c in checks3}
        assert by_id3["DATA_BDD_PREFIX_FIELD_CONFLICTS"] == "FAIL"
        assert by_id3["DATA_BDD_RAW_PREFIX_TR_EV_train_id_test"] == "FAIL"

        # Case 4 (Round-7 P1-2): 6-row toy CSV with disjoint prefixes MUST FAIL full locked-split count check!
        sp4 = os.path.join(tmp, "bdd4_toy6.csv")
        with open(sp4, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "split", "group_id", "prefix"])
            w.writerow(["bdd_train_11111111-0001", "train", "train/11111111", "11111111"])
            w.writerow(["bdd_train_22222222-0001", "val", "train/22222222", "22222222"])
            w.writerow(["bdd_train_33333333-0001", "calib_day", "train/33333333", "33333333"])
            w.writerow(["bdd_train_44444444-0001", "calib_night", "train/44444444", "44444444"])
            w.writerow(["bdd_val_55555555-0001", "id_test", "val/daytime/55555555", "55555555"])
            w.writerow(["bdd_val_66666666-0001", "venue_night", "val/night/66666666", "66666666"])
        _, checks4 = ADR.audit_bdd_all_splits_overlap(sp4)
        by_id4 = {c["claim_id"]: c["status"] for c in checks4}
        assert by_id4["DATA_BDD_LOCKED_TOTAL_ROWS"] == "FAIL"
        assert by_id4["DATA_BDD_LOCKED_SPLIT_COUNT_train"] == "FAIL"
        # Also verify failure formatter NEVER raises KeyError (Round-7 P1-1)
        fail_lines = ADR.format_failed_checks(checks4)
        assert len(fail_lines) > 0 and all("[FAIL]" in ln for ln in fail_lines)


def test_bootstrap_stale_cache_must_recompute():
    """P1-1 / P2 regression test: existing .npz without matching provenance OR with corrupted payload MUST fail."""
    with tempfile.TemporaryDirectory() as tmp:
        npz_p = os.path.join(tmp, "m__t__a__src.npz")
        prov = BSB.build_pred_provenance(
            mtag="m", tname="t", aname="a",
            ckpt_sha256="ck1", split_sha256="sp1", exp5_sha256="e51", eval_ids_sha256="ev1",
            protocol_seed=20261218, n_src_ref=192, n_tgt_calib=32, n_eval_imgs=5258,
        )
        # 1. Raw npz without sidecar -> stale
        np.savez_compressed(npz_p, dets=np.zeros((1, 7), dtype=np.float32))
        assert BSB.is_pred_cache_valid(npz_p, prov) is False
        # 2. Atomic write with matching sidecar + npz_sha256 -> valid
        BSB.save_pred_cache_atomic(npz_p, np.zeros((2, 7), dtype=np.float32), prov)
        assert BSB.is_pred_cache_valid(npz_p, prov) is True
        # 3. Changed checkpoint hash -> stale
        assert BSB.is_pred_cache_valid(npz_p, dict(prov, ckpt_sha256="ck2_updated")) is False
        # 4. Corrupted .npz bytes with untouched sidecar -> MUST fail SHA/payload validation!
        with open(npz_p, "wb") as f:
            f.write(b"CORRUPTED_NOT_A_ZIP")
        assert BSB.is_pred_cache_valid(npz_p, prov) is False


def test_cross_platform_lf_sha256_invariance():
    with tempfile.TemporaryDirectory() as tmp:
        p_lf = os.path.join(tmp, "a.json")
        p_crlf = os.path.join(tmp, "b.json")
        open(p_lf, "wb").write(b'{"a": 1}\n{"b": 2}\n')
        open(p_crlf, "wb").write(b'{"a": 1}\r\n{"b": 2}\r\n')
        assert ADR.sha256_canonical(p_lf) == ADR.sha256_canonical(p_crlf)


def test_closure_artifacts_local_verification():
    res, code = ADR.verify_closure_artifacts(os.path.join(ROOT, "manuscript"))
    assert code == 0, f"Local closure verification failed: {[c for c in res['checks'] if c['status'] != 'PASS']}"
    assert res["summary"]["fail"] == 0 and res["summary"]["missing"] == 0


def test_dua_adaptation_freezes_weights_and_decays_momentum():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
    net.eval()
    w_before = net[0].weight.detach().clone()
    g_before = net[1].weight.detach().clone()
    b_before = net[1].bias.detach().clone()
    snap = DUA.snapshot_all_bn(net)

    # Shifted 64-image target batch (mean ~ +5.0)
    x_tgt = torch.randn(64, 3, 16, 16) + 5.0
    meta = DUA.adapt_dua_one_shot(net, x_tgt, torch.device("cpu"), mom_init=0.1, decay_factor=0.94, min_momentum_constant=0.005, dua_batch_size=4)

    assert meta["n_steps"] == 16
    expected_final_mom = 0.1 * (0.94 ** 16) + 0.005
    assert abs(meta["final_momentum"] - expected_final_mom) < 1e-5
    # Learned weights & BN affine MUST remain bit-exact frozen
    assert torch.equal(net[0].weight, w_before)
    assert torch.equal(net[1].weight, g_before)
    assert torch.equal(net[1].bias, b_before)
    # BN running stats MUST have moved toward target
    assert not torch.allclose(net[1].running_mean, snap["1"][0])
    # Restore MUST be bit-exact
    DUA.restore_all_bn(net, snap)
    assert torch.equal(net[1].running_mean, snap["1"][0])
    assert torch.equal(net[1].running_var, snap["1"][1])


def test_desktop_script_imports_and_bootstrap_ci_math():
    # Confirm Round-4 fixed imports actually exist in repo scripts (prevents broken desktop imports!)
    import bdd100k_eval_suite as BES
    import bn_safety_observables as BSO
    assert hasattr(BES, "CachedTensorViewDataset")
    assert hasattr(BSO, "exact_stats_multi_layer_single_pass")

    # Verify AST cleanliness of all desktop scripts
    for fn in ("benchmark_pofa_runtime_desktop.py", "exp5_bdd_source_bootstrap.py", "exp5_dua_baseline.py", "run_desktop_closure.py"):
        p = os.path.join(ROOT, "manuscript", "scripts", fn)
        if os.path.exists(p):
            src = open(p, "r", encoding="utf-8").read()
            ast.parse(src, filename=fn)
            assert "from bn_recalib_eval import" not in src, f"Broken import still in {fn}"

    # Verify bootstrap CI summary helper
    diffs = np.linspace(0.10, 0.60, 2000)
    ci = BSB._compute_ci_summary(diffs)
    assert ci["excludes_zero"] is True
    assert ci["n_sign_reversals"] == 0
    assert abs(ci["boot_mean_pp"] - 0.35) < 1e-3


if __name__ == "__main__":
    test_fig2a_strict_counterfactual_modifies_pixels()
    test_safe_oracle_and_simple_proxy_baselines()
    test_strict_audit_adversarial_counterexample_fails()
    test_bdd_raw_prefix_overlap_catches_namespaced_group_id_bug()
    test_bootstrap_stale_cache_must_recompute()
    test_cross_platform_lf_sha256_invariance()
    test_closure_artifacts_local_verification()
    test_dua_adaptation_freezes_weights_and_decays_momentum()
    test_desktop_script_imports_and_bootstrap_ci_math()
    print("ALL ROUND-7 ADVERSARIAL, BDD-V4, CACHE-SHA, LF-HASH, CLOSURE, DUA & IMPORT UNIT TESTS PASSED")
