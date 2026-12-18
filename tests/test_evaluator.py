# -*- coding: utf-8 -*-
"""E1-E13 synthetic evaluator tests (COCO-style; pycocotools)."""
import os, sys, math
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from visage import evaluator as EV

CLASSES = EV.CLASSES


def imgs(n=1):
    return [{"image_id": i + 1, "width": 160, "height": 160} for i in range(n)]


def g(img, cls, xyxy, difficult=0):
    return {"image_id": img, "class_name": cls, "bbox_xyxy": list(xyxy), "difficult": difficult}


def d(img, cls, xyxy, score=0.9):
    return {"image_id": img, "class_name": cls, "bbox_xyxy": list(xyxy), "score": score}


def test_perfect_all_classes():
    gt = [g(1, c, [10, 10, 30, 30]) for c in CLASSES]
    dt = [d(1, c, [10, 10, 30, 30]) for c in CLASSES]
    r = EV.evaluate_coco(imgs(1), gt, dt)
    assert r["AP50_95_macro"] == pytest.approx(1.0, abs=1e-9)
    assert r["AP50_macro"] == pytest.approx(1.0, abs=1e-9)
    assert all(abs(r["per_class"][c]["AP50_95"] - 1.0) < 1e-9 for c in CLASSES)


def test_missing_class_prediction_gives_zero():
    gt = [g(1, "baseball", [10, 10, 30, 30]), g(1, "baseball", [40, 40, 60, 60]), g(1, "bear_brown", [80, 80, 100, 100])]
    dt = [d(1, "baseball", [10, 10, 30, 30]), d(1, "baseball", [40, 40, 60, 60])]
    r = EV.evaluate_coco(imgs(1), gt, dt)
    assert r["per_class"]["baseball"]["AP50_95"] == pytest.approx(1.0)
    assert r["per_class"]["bear_brown"]["AP50_95"] == 0.0
    # macro over classes with GT support: (1 + 0)/2
    assert r["AP50_95_macro"] == pytest.approx(0.5)


def test_wrong_class_never_matches():
    gt = [g(1, "baseball", [10, 10, 30, 30])]
    dt = [d(1, "bear_brown", [10, 10, 30, 30], 0.99)]
    r = EV.evaluate_coco(imgs(1), gt, dt)
    assert r["per_class"]["baseball"]["AP50_95"] == 0.0
    assert math.isnan(r["per_class"]["bear_brown"]["AP50_95"])  # no GT support -> N/A
    assert r["AP50_95_macro"] == pytest.approx(0.0)


def test_false_positive_in_empty_image_lowers_ap():
    gt = [g(1, "baseball", [10, 10, 30, 30])]
    dt = [d(2, "baseball", [10, 10, 30, 30], 0.99), d(1, "baseball", [10, 10, 30, 30], 0.5)]
    r = EV.evaluate_coco(imgs(2), gt, dt)
    assert 0.0 <= r["per_class"]["baseball"]["AP50_95"] < 1.0
    assert r["n_dt"] == 2


def test_duplicates_do_not_break_eval():
    # two GT; high-score duplicate FP between two TPs must lower AP below 1
    gt = [g(1, "baseball", [10, 10, 30, 30]), g(1, "baseball", [50, 50, 70, 70])]
    dt = [d(1, "baseball", [10, 10, 30, 30], 0.95), d(1, "baseball", [10, 10, 30, 30], 0.90), d(1, "baseball", [50, 50, 70, 70], 0.5)]
    r, E = EV.evaluate_coco(imgs(1), gt, dt, return_raw=True)
    assert math.isfinite(r["per_class"]["baseball"]["AP50_95"])
    assert 0.5 < r["per_class"]["baseball"]["AP50_95"] < 1.0
    prec = E.eval["precision"][0, :, 0, 0, 2]
    assert np_min_valid(prec) <= 0.7 + 1e-9


def np_min_valid(a):
    import numpy as np
    v = a[a > -1]
    return float(v.min()) if len(v) else float("nan")


def test_confidence_ties_deterministic():
    gt = [g(1, "baseball", [10, 10, 30, 30])]
    dt = [d(1, "baseball", [10, 10, 30, 30], 0.5), d(1, "baseball", [50, 50, 70, 70], 0.5)]
    r1 = EV.evaluate_coco(imgs(1), gt, dt)
    r2 = EV.evaluate_coco(imgs(1), gt, list(reversed(dt)))
    assert r1["per_class"]["baseball"]["AP50_95"] == pytest.approx(r2["per_class"]["baseball"]["AP50_95"])


def test_empty_images_and_zero_area():
    gt = [g(1, "baseball", [10, 10, 30, 30])]
    dt = [d(1, "baseball", [10, 10, 30, 30])]
    r = EV.evaluate_coco(imgs(3), gt, dt)  # two extra images with no GT / no dt
    assert r["AP50_95_macro"] == pytest.approx(1.0)


def test_area_bins_and_nan():
    # tiny 4x4 (area16 -> <8px), 12x12(144 -> 8-16), 24x24(576 ->16-32), 40x40(1600 -> >=32)
    gt = [g(1, "baseball", [10, 10, 14, 14]), g(1, "bear_brown", [20, 20, 32, 32]), g(1, "bear_white", [40, 40, 64, 64]), g(1, "sandbag_red", [80, 80, 120, 120])]
    dt = [d(1, x["class_name"], x["bbox_xyxy"]) for x in gt]
    r = EV.evaluate_coco(imgs(1), gt, dt)
    assert r["per_class_area"]["baseball"]["<8px"] == pytest.approx(1.0)
    assert r["per_class_area"]["baseball"]["8-16px"] != r["per_class_area"]["baseball"]["8-16px"]  # NaN (no samples)
    assert r["per_class_area"]["bear_brown"]["8-16px"] == pytest.approx(1.0)
    assert r["per_class_area"]["bear_white"]["16-32px"] == pytest.approx(1.0)
    assert r["per_class_area"]["sandbag_red"][">=32px"] == pytest.approx(1.0)


def test_difficult_ignore_sensitivity():
    gt = [g(1, "baseball", [10, 10, 30, 30], difficult=1), g(1, "baseball", [40, 40, 60, 60], difficult=0)]
    dt = [d(1, "baseball", [10, 10, 30, 30], 0.95), d(1, "baseball", [40, 40, 60, 60], 0.9)]
    r_primary = EV.evaluate_coco(imgs(1), gt, dt, difficult_ignore=False)
    r_ignore = EV.evaluate_coco(imgs(1), gt, dt, difficult_ignore=True)
    assert r_primary["per_class"]["baseball"]["AP50_95"] == pytest.approx(1.0)
    assert r_ignore["per_class"]["baseball"]["AP50_95"] == pytest.approx(1.0)
    assert r_ignore["per_class"]["baseball"]["n_gt"] == 1
    assert r_primary["per_class"]["baseball"]["n_gt"] == 2
    # Case A: difficult GT is missed but normal GT is perfect -> primary recall 0.5 (AP<1), ignore AP=1
    r_miss_p = EV.evaluate_coco(imgs(1), gt, [dt[1]], difficult_ignore=False)
    r_miss_i = EV.evaluate_coco(imgs(1), gt, [dt[1]], difficult_ignore=True)
    assert r_miss_p["per_class"]["baseball"]["AP50_95"] < 1.0
    assert r_miss_i["per_class"]["baseball"]["AP50_95"] == pytest.approx(1.0)
    # Case B: detection matching ONLY the difficult GT (normal GT matched too) must not be FP
    assert r_ignore["per_class"]["baseball"]["AP50_95"] == pytest.approx(1.0)
    # If only difficult GT exists, ignore mode has no evaluated GT -> NaN macro (N/A)
    r2 = EV.evaluate_coco(imgs(1), [gt[0]], [dt[0]], difficult_ignore=True)
    assert math.isnan(r2["AP50_95_macro"])
    r3 = EV.evaluate_coco(imgs(1), [gt[0]], [dt[0]], difficult_ignore=False)
    assert r3["AP50_95_macro"] == pytest.approx(1.0)


def test_maxdets_truncation_param():
    gt = [g(1, "baseball", [10, 10, 30, 30])]
    dts = [d(1, "baseball", [10, 10, 30, 30], 0.9)] + [d(1, "baseball", [100, 100, 110, 110], 0.001)] * 305
    r = EV.evaluate_coco(imgs(1), gt, dts, max_dets=300)
    assert r["max_dets"] == 300
    assert math.isfinite(r["per_class"]["baseball"]["AP50_95"])


def test_empty_dt_list():
    gt = [g(1, "baseball", [10, 10, 30, 30])]
    r = EV.evaluate_coco(imgs(1), gt, [])
    assert r["per_class"]["baseball"]["AP50_95"] == 0.0
    assert r["AP50_95_macro"] == pytest.approx(0.0)


def test_area_bins_boundary_inclusive_upper_fixed():
    # boxes with area exactly 64, 256, 1024 must count in exactly one bin (no double counting)
    gt = [g(1, "baseball", [0, 0, 8, 8]), g(1, "bear_brown", [0, 0, 16, 16]), g(1, "bear_white", [0, 0, 32, 32])]
    dt = [d(1, x["class_name"], x["bbox_xyxy"]) for x in gt]
    r = EV.evaluate_coco(imgs(1), gt, dt)
    assert r["per_class_area"]["baseball"]["<8px"] != r["per_class_area"]["baseball"]["<8px"]  # NaN: 64 is not <64
    assert r["per_class_area"]["baseball"]["8-16px"] == pytest.approx(1.0)
    assert math.isnan(r["per_class_area"]["baseball"]["16-32px"])
    assert r["per_class_area"]["bear_brown"]["16-32px"] == pytest.approx(1.0)
    assert math.isnan(r["per_class_area"]["bear_brown"]["8-16px"])
    assert r["per_class_area"]["bear_white"][">=32px"] == pytest.approx(1.0)
    assert math.isnan(r["per_class_area"]["bear_white"]["16-32px"])


def test_difficult_ignore_uses_normal_iou_not_crowd():
    # difficult GT box [10,10,30,30]; a small detection fully inside it has normal IoU ~0.09 < 0.5
    # and must count as a false positive in ignore mode (unlike crowd-containment semantics).
    gt = [g(1, "baseball", [10, 10, 30, 30], difficult=1), g(2, "baseball", [50, 50, 70, 70], difficult=0)]
    dt = [d(1, "baseball", [12, 12, 18, 18], 0.99), d(2, "baseball", [50, 50, 70, 70], 0.90)]
    r = EV.evaluate_coco(imgs(2), gt, dt, difficult_ignore=True)
    assert r["per_class"]["baseball"]["n_gt"] == 1
    assert 0.0 < r["per_class"]["baseball"]["AP50_95"] < 1.0


def test_zero_area_boxes_are_dropped():
    gt = [g(1, "baseball", [10, 10, 30, 30]), g(1, "baseball", [10, 10, 10, 10])]
    dt = [d(1, "baseball", [10, 10, 30, 30]), d(1, "baseball", [40, 40, 40, 60])]
    r = EV.evaluate_coco(imgs(1), gt, dt)
    assert r["n_gt"] == 1 and r["n_dt"] == 1
    assert r["n_gt_zero_area_dropped"] == 1 and r["n_dt_zero_area_dropped"] == 1
    assert r["per_class"]["baseball"]["n_gt"] == 1


def test_custom_classes_argument_supports_external_taxonomy():
    classes = ["bag", "bottle", "ball"]
    gt = [g(1, "bag", [10, 10, 30, 30]), g(1, "ball", [40, 40, 50, 50])]
    dt = [d(1, "bag", [10, 10, 30, 30], 0.9), d(1, "ball", [40, 40, 50, 50], 0.8)]
    r = EV.evaluate_coco(imgs(1), gt, dt, classes=classes)
    assert set(r["per_class"].keys()) == set(classes)
    assert abs(r["per_class"]["bag"]["AP50_95"] - 1.0) < 1e-6
    assert abs(r["per_class"]["ball"]["AP50_95"] - 1.0) < 1e-6
    assert math.isnan(r["per_class"]["bottle"]["AP50_95"])
    assert abs(r["AP50_95_macro"] - 1.0) < 1e-6
