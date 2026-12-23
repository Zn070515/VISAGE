# -*- coding: utf-8 -*-
"""Lightweight unit tests for helper functions added to BN diagnostic scripts."""
import os, sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import bn_calib_stability as CS
import bn_recalib_prenms as PN
import bn_recalibration_oof as OOF

BNS = [("model.0.bn", 0), ("model.1.bn", 1), ("model.2.cv1.bn", 2),
       ("model.2.cv2.bn", 3), ("model.3.bn", 4), ("model.9.cv2.bn", 5)]


def test_resolve_layers():
    assert CS.resolve_layers(BNS, "model2_cv1_exact") == ["model.2.cv1.bn"]
    assert CS.resolve_layers(BNS, "model0_exact") == ["model.0.bn"]
    assert CS.resolve_layers(BNS, "model1_exact") == ["model.1.bn"]
    assert len(CS.resolve_layers(BNS, "all_exact")) == len(BNS)
    with pytest.raises(ValueError):
        CS.resolve_layers(BNS, "nope_exact")


def test_resolve_layer_names_prenms_and_oof():
    assert PN.resolve_layer_names(BNS, "model2_cv1") == ["model.2.cv1.bn"]
    assert PN.resolve_layer_names(BNS, "bn:model.3.bn") == ["model.3.bn"]
    assert PN.resolve_layer_names(BNS, "model1") == ["model.1.bn"]
    assert OOF.resolve_layer_names(BNS, "model2_cv1") == ["model.2.cv1.bn"]
    assert OOF.resolve_layer_names(BNS, "bn:model.0.bn") == ["model.0.bn"]
    with pytest.raises(ValueError):
        PN.resolve_layer_names(BNS, "bn:missing.bn")
    with pytest.raises(ValueError):
        OOF.resolve_layer_names(BNS, "missing")


def test_draw_subsets_group_stratified():
    pool = [{"image_id": i} for i in range(10)]
    group_of = {i: str(i % 5) for i in range(10)}  # 5 groups x 2 images
    subs = CS.draw_subsets(pool, group_of, size=3, draws=4, draw_seed_base=123, sampling="group_stratified")
    assert len(subs) == 4
    for d, rows, idx, gids, mode in subs:
        assert mode == "group_stratified"
        assert len(rows) == 3 and len(set(gids)) == 3 and len(idx) == 3
        # at most one image per group
        assert len({group_of[r["image_id"]] for r in rows}) == 3


def test_draw_subsets_image_mode_backward_compatible():
    pool = [{"image_id": i} for i in range(10)]
    group_of = {i: str(i % 5) for i in range(10)}
    subs = CS.draw_subsets(pool, group_of, size=4, draws=2, draw_seed_base=10000, sampling="image")
    assert len(subs) == 2
    for _, rows, idx, gids, mode in subs:
        assert mode == "image" and len(rows) == 4 and len(set(idx)) == 4
        assert len(gids) >= 1
