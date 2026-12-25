# -*- coding: utf-8 -*-
"""Unit tests for exact COCO group-bootstrap helpers and evidence ledger builders."""
from __future__ import annotations
import os, sys, contextlib, io
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import prbn_p0_group_bootstrap as PB


def test_compute_ap_matches_cocoeval_on_rational_recall_knot_425():
    """Regression test: total_gt=425 has exact rational recall knots (17/425 = 0.04)
    that fail under reciprocal multiplication (tp * (1.0/425)) but match COCOeval bit-for-bit
    under true division (tp / 425.0). Also verifies 0-GT absent categories are skipped cleanly.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    n_imgs = 425
    gt_dict = {
        "images": [{"id": i + 1, "width": 100, "height": 100} for i in range(n_imgs)],
        "categories": [{"id": 1, "name": "present"}, {"id": 2, "name": "absent"}],
        "annotations": [
            {
                "id": i + 1,
                "image_id": i + 1,
                "category_id": 1,
                "bbox": [10.0, 10.0, 20.0, 20.0],
                "area": 400.0,
                "iscrowd": 0,
                "ignore": 0,
            }
            for i in range(n_imgs)
        ],
    }
    rng = np.random.default_rng(7)
    dt_rows = []
    for i in range(n_imgs):
        # Mix TP and FP detections around exact knot counts (17, 34, ...)
        if i % 3 != 0:
            dt_rows.append([i + 1, 10.0, 10.0, 20.0, 20.0, float(0.99 - i * 1e-3), 1])
        else:
            dt_rows.append([i + 1, 60.0, 60.0, 20.0, 20.0, float(0.99 - i * 1e-3), 1])
        if rng.random() < 0.2:
            dt_rows.append([i + 1, 70.0, 70.0, 10.0, 10.0, float(0.2 * rng.random()), 2])
    dt_arr = np.asarray(dt_rows, dtype=np.float64)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dt_arr)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [300]
        ev.params.areaRng = [[0.0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.params.useCats = 1
        ev.evaluate()
        ev.accumulate()

    prec = ev.eval["precision"]
    ref_vals = []
    for cid in (1, 2):
        p_c = prec[:, :, cid - 1, 0, 0]
        valid = p_c[p_c > -1]
        if valid.size:
            ref_vals.append(float(valid.mean()))
    ref_ap = float(np.mean(ref_vals))

    per_cat = {}
    bit_weights = (1 << np.arange(10, dtype=np.uint16))[:, None]
    for cid in (1, 2):
        offset = (cid - 1) * n_imgs
        sc_parts, tp_parts, img_parts = [], [], []
        ngt = np.zeros(n_imgs, dtype=np.int32)
        for ii in range(n_imgs):
            e = ev.evalImgs[offset + ii]
            if e is None:
                continue
            ngt[ii] = int(len(e["gtIds"]) - np.sum(e["gtIgnore"]))
            if len(e["dtScores"]) > 0:
                sc = np.asarray(e["dtScores"][:300], dtype=np.float64)
                dm = (np.asarray(e["dtMatches"][:, :300]) > 0) & (~np.asarray(e["dtIgnore"][:, :300], dtype=bool))
                sc_parts.append(sc)
                tp_parts.append((dm.astype(np.uint16) * bit_weights).sum(axis=0, dtype=np.uint16))
                img_parts.append(np.full(sc.shape[0], ii, dtype=np.int32))
        if sc_parts:
            all_sc = np.concatenate(sc_parts)
            order = np.argsort(-all_sc, kind="mergesort")
            s_img = np.concatenate(img_parts)[order]
            s_bits = np.concatenate(tp_parts)[order]
            any_tp = np.flatnonzero(s_bits).astype(np.int32)
            per_cat[cid] = (s_img, any_tp, s_img[any_tp].copy(), s_bits[any_tp].copy(), ngt)
        else:
            e32 = np.empty(0, dtype=np.int32)
            per_cat[cid] = (e32, e32, e32, np.empty(0, dtype=np.uint16), ngt)

    fast_ap = PB._compute_ap_from_weights(per_cat, np.ones(n_imgs, dtype=np.int32), [1, 2])
    assert abs(fast_ap - ref_ap) < 1e-12


def test_summarize_diff_and_nan_guard():
    arr = np.linspace(1.0, 5.0, 1000)
    s = PB._summarize_diff(arr, 3.0)
    assert s["excludes_zero"] is True
    assert s["p_two_sided"] == 0.0
    assert s["ci95_lo_pp"] > 1.0 and s["ci95_hi_pp"] < 5.0

    bad = np.array([1.0, np.nan, 2.0])
    with pytest.raises(RuntimeError, match="Non-finite"):
        PB._summarize_diff(bad, 1.5)
