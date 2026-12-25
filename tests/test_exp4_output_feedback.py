# -*- coding: utf-8 -*-
"""Unit tests for scripts/exp4_output_feedback.py (matching, hflip, low-support, LODO, regret)."""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import exp4_output_feedback as E4


def test_flip_boxes_h_involution():
    R = 640
    boxes = np.array([
        [10.0, 20.0, 110.0, 120.0, 0.85, 2.0],
        [500.0, 50.0, 640.0, 200.0, 0.40, 0.0],
    ])
    flipped = E4.flip_boxes_h(boxes, R)
    assert np.allclose(flipped[0, :4], [530.0, 20.0, 630.0, 120.0])
    assert np.allclose(flipped[1, :4], [0.0, 50.0, 140.0, 200.0])
    assert np.allclose(E4.flip_boxes_h(flipped, R), boxes)


def test_greedy_match_tie_breaking_and_class_isolation():
    ref = np.array([[10.0, 10.0, 50.0, 50.0, 0.90, 1.0]])
    # Two identical boxes of same class with different scores + one wrong-class box
    cand = np.array([
        [10.0, 10.0, 50.0, 50.0, 0.95, 0.0],  # wrong class
        [10.0, 10.0, 50.0, 50.0, 0.40, 1.0],  # lower score
        [10.0, 10.0, 50.0, 50.0, 0.85, 1.0],  # higher score -> must win tie!
    ])
    pairs, used = E4.greedy_match_same_class(ref, cand, iou_thr=0.5)
    assert len(pairs) == 1
    assert pairs[0][1] == 2, "Equal-IoU tie must pick highest-scoring candidate"
    assert used == {2}


def test_feedback_metrics_and_low_support_and_survivorship():
    R = 160
    # Case 1: Normal detection + 1 HFlip-verified new box + 1 killed conf=0.15 box
    base = [np.array([
        [20.0, 20.0, 60.0, 60.0, 0.50, 0.0],
        [70.0, 70.0, 90.0, 90.0, 0.15, 0.0],  # killed by action
    ])]
    act = [np.array([
        [20.0, 20.0, 60.0, 60.0, 0.70, 0.0],
        [90.0, 40.0, 130.0, 80.0, 0.60, 1.0],  # new detection
    ])]
    act_hf = [E4.flip_boxes_h(act[0], R)]
    act_br = [act[0].copy()]
    src_base = [np.array([[10.0, 10.0, 40.0, 40.0, 0.80, 0.0]])]
    src_act = [np.array([[10.0, 10.0, 40.0, 40.0, 0.75, 0.0]])]

    m = E4.compute_feedback_metrics(base, act, act_hf, act_br, src_base, src_act, R)
    assert m["low_support_025"] is True  # only 1 baseline >=0.25 box
    assert m["tgt_ret_025"] == 1.0
    assert m["tgt_ret_010"] == 0.5
    assert m["tgt_ret_eff"] == 0.5  # falls back to tgt_ret_010 under low support
    assert m["matched_score_delta"] == 0.2
    # Unconditional score delta includes killed box (-0.15) and kept box (+0.20) -> median = +0.025
    assert abs(m["uncond_score_delta"] - 0.025) < 1e-4

    # Case 2: Zero baseline >=0.25 boxes (TiROD venue_high edge case)
    empty = [np.zeros((0, 6), dtype=np.float64)]
    m0 = E4.compute_feedback_metrics(empty, act, act_hf, act_br, src_base, src_act, R)
    assert m0["n_base_025"] == 0
    assert m0["low_support_025"] is True


def test_select_disjoint_feedback_prefers_group_disjoint():
    rows = [{"image_id": f"i{k}"} for k in range(10)]
    gmap = {f"i{k}": f"g{k // 2}" for k in range(10)}  # 5 groups of 2 images
    main_idx = [0, 2]  # groups g0, g1
    fb_idx, n_sh, gdisj = E4.select_disjoint_feedback_indices(rows, main_idx, gmap, 4, np.random.default_rng(0))
    assert set(main_idx).isdisjoint(set(fb_idx))
    assert n_sh == 0 and gdisj is True  # picks strictly from g2, g3, g4 (6 available)


def test_spearman_kendall_nan_and_ties():
    x = np.array([1.0, 2.0, 2.0, 4.0, np.nan])
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert E4.spearman_corr(x, y) > 0.9
    assert E4.kendall_tau(x, y) > 0.8
    assert E4.spearman_corr(np.ones(5), y[:5]) == 0.0
    assert E4.kendall_tau(np.ones(5), y[:5]) == 0.0


def test_analyze_exp4_lodo_and_nonnegative_regret():
    # Build minimal synthetic 2-domain results_by_model to verify LODO runs and regret >= 0
    def _mk_action(dt, ds, wc, fn, tret=0.95, sret=0.95, hf_g=0.0):
        return {
            "truth": {"d_tgt_pp": dt, "d_src_pp": ds, "worst_cls_delta_pp": wc, "fisher_norm_p0": fn},
            "feedback": {
                "tgt_ret_025": tret, "tgt_ret_010": tret, "tgt_ret_eff": tret, "src_ret_025": sret,
                "det_ratio_005": 1.05, "det_ratio_025": 1.05, "snr_exp_ratio": 1.0,
                "matched_score_delta": dt * 0.01, "uncond_score_delta": dt * 0.01,
                "hflip_f1": 0.8, "hflip_f1_gain": hf_g, "hflip_tp_gain_smooth": hf_g,
                "hflip_tp_gain_per_img": hf_g, "new_ver_gain_smooth": max(0.0, hf_g),
                "new_det_hflip_prec": 0.5, "micro_photo_f1": 0.9, "fisher_norm": fn,
            },
        }

    acts_good = {a: _mk_action(0.0, 0.0, 0.0, 0.0) for a in E4.ACTION_NAMES}
    acts_good["m1_m2_interp_a050"] = _mk_action(5.0, -0.5, 0.0, 2.0, hf_g=0.5)
    acts_bad = {a: _mk_action(-2.0, -3.0, -5.0, 3.0, tret=0.5, sret=0.6, hf_g=-0.3) for a in E4.ACTION_NAMES}
    acts_bad["keep"] = _mk_action(0.0, 0.0, 0.0, 0.0, tret=1.0, sret=1.0, hf_g=0.0)

    mock = {
        "d1_s42": {"domain_tag": "d1", "dataset": "antmoving", "targets": {
            "t1": {"input_physics": {"min_lolo_cos": 0.85, "lvr_m1_signed": -0.5, "u_exp_abs": 0.4}, "actions": acts_good}
        }},
        "d2_s42": {"domain_tag": "d2", "dataset": "tirod", "targets": {
            "t1": {"input_physics": {"min_lolo_cos": 0.70, "lvr_m1_signed": +0.9, "u_exp_abs": 0.01}, "actions": acts_bad}
        }},
    }
    summ = E4.analyze_exp4_results(mock)
    assert "lodo_cv__joint_compact" in summ["policies"]
    for pv in summ["policies"].values():
        assert pv["mean_regret_vs_max_tgt"] >= 0.0
