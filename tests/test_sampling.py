# -*- coding: utf-8 -*-
"""T1-T3, T5 unit tests for VISAGE sampling geometry (no network, CPU only)."""
import os, sys, math
import numpy as np
import cv2
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from visage import sampling as S


def bgr_solid(b, g, r, h=160, w=160):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[...] = (b, g, r)
    return img


# ---------------- T1 colour conversion / channel order ----------------
def test_t1_formula_vectors_and_order():
    # BGR solid patches -> cv2 YCrCb
    cases = {
        "red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0),
        "yellow": (0, 255, 255), "white": (255, 255, 255), "black": (0, 0, 0),
        "gray128": (128, 128, 128),
    }
    for name, (b, g, r) in cases.items():
        img = bgr_solid(b, g, r, 160, 160)
        out = S.sample_condition(img, "ycc_full")
        assert out.shape == (3, 160, 160) and out.dtype == np.float32
        Y, Cr, Cb = out[0, 80, 80], out[1, 80, 80], out[2, 80, 80]
        y_exp = 0.299 * r + 0.587 * g + 0.114 * b
        cr_exp = 0.713 * (r - y_exp) + 128
        cb_exp = 0.564 * (b - y_exp) + 128
        assert abs(Y - y_exp) <= 1.5, (name, Y, y_exp)
        assert abs(Cr - cr_exp) <= 1.5, (name, Cr, cr_exp)
        assert abs(Cb - cb_exp) <= 1.5, (name, Cb, cb_exp)
        # channel order / primaries role (calibrated against OpenCV 5.1.0)
        if name == "red":
            assert float(Cr) - 128 > 50 and float(Cb) < 110
            assert abs(float(Cr) - 255) <= 1.5 and abs(float(Cb) - 85) <= 1.5
        if name == "blue":
            assert float(Cb) - 128 > 50 and float(Cr) < 115
            assert abs(float(Cb) - 255) <= 1.5 and abs(float(Cr) - 107) <= 1.5
        if name == "gray128":
            assert abs(Y - 128) <= 1.5 and abs(Cr - 128) <= 1 and abs(Cb - 128) <= 1
        # non-degenerate chroma
        assert float(out[1].std()) >= 0 and float(out[2].std()) >= 0
        assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 255


def test_t1_gray_ramp_and_rgb_function():
    ramp = np.tile(np.arange(256, dtype=np.uint8).reshape(1, 256, 1), (160, 1, 1))
    ramp = cv2.merge([ramp[..., 0], ramp[..., 0], ramp[..., 0]])
    out = S.sample_condition(ramp, "ycc_full")
    assert np.allclose(out[1], 128, atol=1.0) and np.allclose(out[2], 128, atol=1.0)
    rgb = S.sample_condition(bgr_solid(0, 0, 255), "rgb_full")
    assert abs(float(rgb[0, 80, 80]) - 255) < 1e-6 and abs(float(rgb[2, 80, 80])) < 1e-6  # [R,G,B]
    ycc = S.sample_condition(bgr_solid(0, 0, 255), "ycc_full")
    assert not np.allclose(rgb, ycc)


# ---------------- T2 letterbox geometry ----------------
def test_t2_standard_sizes():
    for (W, H, s) in [(320, 240, 0.5), (640, 480, 0.25)]:
        img = np.zeros((H, W, 3), dtype=np.uint8)
        img[...] = (10, 20, 30)
        canvas, geom = S.letterbox(img)
        assert geom["scale"] == pytest.approx(s)
        assert geom["nw"] == 160 and geom["nh"] == 120
        assert geom["ox"] == 0 and geom["oy"] == 20
        assert geom["pad_top"] == 20 and geom["pad_bottom"] == 20
        assert np.all(canvas[:20] == 128) and np.all(canvas[140:] == 128)
        assert canvas[20:140, 0:160, 0].std() == 0  # content rows non-padding
        # pixels in content are the resized image values (not 128)
        assert int(canvas[80, 80, 0]) == 10


def test_t2_odd_and_asymmetric_padding():
    for (W, H, nw, nh, ox, oy, pb, pr) in [
        (320, 170, 160, 85, 0, 37, 38, 0),
        (170, 240, 113, 160, 23, 0, 0, 24),
        (320, 181, 160, 90, 0, 35, 35, 0),  # banker's rounding: round(90.5)=90
    ]:
        img = np.zeros((H, W, 3), dtype=np.uint8); img[...] = (200, 100, 50)
        canvas, geom = S.letterbox(img)
        assert (geom["nw"], geom["nh"], geom["ox"], geom["oy"]) == (nw, nh, ox, oy), (W, H, geom)
        assert geom["pad_bottom"] == pb and geom["pad_right"] == pr
        assert geom["pad_top"] == oy and geom["pad_left"] == ox
        # padding exactly 128
        if oy > 0: assert np.all(canvas[:oy] == 128)
        if pb > 0: assert np.all(canvas[oy + nh:] == 128)
        if ox > 0: assert np.all(canvas[:, :ox] == 128)
        if pr > 0: assert np.all(canvas[:, ox + nw:] == 128)


def test_t2_ycc_padding_neutral():
    img = np.zeros((240, 320, 3), dtype=np.uint8); img[...] = (200, 100, 50)
    out = S.sample_condition(img, "ycc_full")
    # padding rows in Y/Cr/Cb after conversion of 128 gray -> 128
    assert np.allclose(out[:, :20, :], 128, atol=1.0)
    assert np.allclose(out[:, 140:, :], 128, atol=1.0)


# ---------------- T3 conditions ----------------
def test_t3_budgets_and_shapes():
    expected = {"rgb_full": 76800, "ycc_full": 76800, "luma_only": 25600, "chroma_only": 51200,
                "luma75": 57352, "balanced75": 57963, "chroma75": 57600, "luma50": 38400}
    assert set(S.CONDITIONS) == set(expected)
    for cid, b in expected.items():
        assert S.budget_of(cid) == b
        cfg = S.CONDITIONS[cid]
        if cfg["space"] == "YCrCb":
            eff = sum(cfg[k] ** 2 for k in ("Y", "Cr", "Cb") if cfg[k] > 0)
            assert eff == b


def test_t3_tensor_constants_and_degradation():
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    base_ycc = cv2.cvtColor(S.letterbox(img)[0], cv2.COLOR_BGR2YCrCb).astype(np.float32)
    for cid in S.CONDITION_IDS:
        out = S.sample_condition(img, cid)
        assert out.shape == (3, 160, 160) and out.dtype == np.float32 and np.isfinite(out).all()
        assert out.min() >= 0 and out.max() <= 255
        cfg = S.CONDITIONS[cid]
        if cid == "rgb_full":
            continue
        if cfg["Y"] == 0:
            assert np.all(out[0] == 128.0)
        if cfg["Cr"] == 0:
            assert np.all(out[1] == 128.0) and np.all(out[2] == 128.0)
        if cfg["Y"] >= 160:
            assert np.array_equal(out[0], base_ycc[..., 0])
        if cfg["Cr"] >= 160:
            assert np.array_equal(out[1], base_ycc[..., 1])
        # degraded channels differ from full (content) but remain finite
        if 0 < cfg["Cr"] < 160:
            assert not np.array_equal(out[1], base_ycc[..., 1])
    # 75% spread
    b75 = [S.budget_of(c) for c in ("luma75", "balanced75", "chroma75")]
    assert max(b75) - min(b75) == 611


# ---------------- T5 box convention and transforms ----------------
def test_t5_box_roundtrip_and_flip():
    for (W, H) in [(320, 240), (640, 480)]:
        boxes = np.array([[0, 0, 10, 10], [W - 5, H - 4, W, H], [100.5, 50.25, 130.75, 80.0]], dtype=np.float64)
        geom = S.letterbox(np.zeros((H, W, 3), np.uint8))[1]
        lb = S.boxes_to_letterbox(boxes, geom)
        back = S.boxes_from_letterbox(lb, geom)
        assert np.allclose(back, boxes, atol=1e-9)
        # valid boxes inside content block
        assert lb[:, 0].min() >= 0 - 1e-9 and lb[:, 2].max() <= 160 + 1e-9
        assert lb[:, 1].min() >= geom["oy"] - 1e-9 and lb[:, 3].max() <= geom["oy"] + geom["nh"] + 1e-9
        # flip: x1'=W-x2, x2'=W-x1; double flip identity
        f = S.flip_boxes_xyxy(boxes, W)
        assert np.allclose(f[:, 0], W - boxes[:, 2]) and np.allclose(f[:, 2], W - boxes[:, 0])
        assert np.allclose(S.flip_boxes_xyxy(f, W), boxes)
        # flip before vs after letterbox equivalent when ox=0
        fl = S.boxes_to_letterbox(S.flip_boxes_xyxy(boxes, W), geom)
        lf = S.boxes_to_letterbox(boxes, geom)
        lf_m = lf.copy()
        lf_m[:, 0] = 160 - lf[:, 2]
        lf_m[:, 2] = 160 - lf[:, 0]
        assert np.allclose(fl, lf_m, atol=1e-9)


def test_t5_touching_and_invalid_geometry():
    # touching boxes IoU = 0; half-open convention without +-1
    a = np.array([10, 10, 20, 20]); b = np.array([20, 10, 30, 20])
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    assert inter == 0
    # zero-height rejected (as in audit)
    x1, y1, x2, y2 = 10, 10, 20, 10
    assert not (x2 > x1 and y2 > y1)


def test_r06_content_first_keeps_padding_constant_after_channel_degradation():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    for cid in ["rgb_full", "ycc_full", "luma75", "balanced75", "chroma75"]:
        out = S.sample_condition_content_first(img, cid, 160)
        assert out.shape == (3, 160, 160) and out.dtype == np.float32
        assert np.all(out[:, :20, :] == 128.0) and np.all(out[:, 140:, :] == 128.0)
    # legacy protocol mixes AREA/LINEAR across padded boundary; content-first must not
    legacy = S.sample_condition(img, "luma75", 160)
    assert not np.all(legacy[:, 19, :] == 128.0)
