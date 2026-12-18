# -*- coding: utf-8 -*-
"""Independent COCO-style evaluator wrapper (pycocotools) for VISAGE P2.

Coordinates: bbox xywh in the 160x160 input frame (continuous pixel units).
Area bins (custom, NOT official COCO small/medium/large): equivalent side of GT box
<8px, 8-16px, 16-32px, >=32px  ->  area ranges [0,64), [64,256), [256,1024), [1024, inf).
maxDets = 300 (pre-registered; COCO default 100 changed explicitly).
Sensitivity mode `difficult_ignore=True`: GT with difficult=1 gets ignore=1 in COCO
so matching detections are neither TP nor FP.
"""
from __future__ import annotations
import numpy as np

CLASSES = ["baseball", "bear_brown", "bear_white", "sandbag_blue", "sandbag_red"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
# pycocotools keeps boxes with lo <= area <= hi (inclusive bounds). Use exact integer lower bounds
# and the previous representable float as upper bound so the half-open VISAGE bins
# [0,64) [64,256) [256,1024) [1024,inf) neither double-count nor shift boundaries.
def _below(x):
    return float(np.nextafter(np.float64(x), np.float64(-np.inf)))
AREA_RNG = [[0, 1e10], [0, _below(64)], [64, _below(256)], [256, _below(1024)], [1024, 1e10]]
AREA_LBL = ["all", "<8px", "8-16px", "16-32px", ">=32px"]


def _xyxy_to_xywh(b):
    x1, y1, x2, y2 = b
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def build_coco(images, gt, dt, difficult_ignore=False, classes=None):
    """images: list of {"image_id": str/int, "width": int, "height": int}
    gt: list of {"image_id","class_name","bbox_xyxy","difficult" optional}
    dt: list of {"image_id","class_name","bbox_xyxy","score"}
    Returns cocoGt, cocoDt, id_map.
    """
    from pycocotools.coco import COCO
    classes = list(classes) if classes is not None else list(CLASSES)
    class_to_id = {c: i for i, c in enumerate(classes)}
    id_map = {im["image_id"]: i + 1 for i, im in enumerate(images)}
    coco_images = [{"id": id_map[im["image_id"]], "width": int(im["width"]), "height": int(im["height"]), "file_name": str(im["image_id"])} for im in images]
    cats = [{"id": i, "name": c, "supercategory": "object"} for i, c in enumerate(classes)]
    anns = []
    for k, g in enumerate(gt):
        xywh = _xyxy_to_xywh(g["bbox_xyxy"])
        if g["class_name"] not in class_to_id:
            raise ValueError(f"unknown class {g['class_name']!r} (available: {classes})")
        ann = {
            "id": k + 1, "image_id": id_map[g["image_id"]], "category_id": class_to_id[g["class_name"]],
            "bbox": xywh, "area": max(xywh[2], 0) * max(xywh[3], 0), "iscrowd": 0, "segmentation": [],
        }
        if difficult_ignore and int(g.get("difficult", 0)) == 1:
            # keep normal (non-crowd) box matching; a COCOeval subclass restores this ignore flag after _prepare
            ann["ignore"] = 1
            ann["visage_ignore"] = 1
        anns.append(ann)
    dts = []
    for k, d in enumerate(dt):
        xywh = _xyxy_to_xywh(d["bbox_xyxy"])
        if d["class_name"] not in class_to_id:
            raise ValueError(f"unknown class {d['class_name']!r} (available: {classes})")
        dts.append({
            "id": k + 1, "image_id": id_map[d["image_id"]], "category_id": class_to_id[d["class_name"]],
            "bbox": xywh, "area": max(xywh[2], 0) * max(xywh[3], 0), "score": float(d["score"]), "segmentation": [], "iscrowd": 0,
        })
    gt_dict = {"images": coco_images, "annotations": anns, "categories": cats}
    dt_dict = {"images": coco_images, "annotations": dts, "categories": cats}
    cocoGt = COCO()
    cocoGt.dataset = gt_dict
    cocoGt.createIndex()
    cocoDt = COCO()
    cocoDt.dataset = dt_dict
    cocoDt.createIndex()
    return cocoGt, cocoDt, id_map


def _make_cocoeval_cls():
    from pycocotools.cocoeval import COCOeval

    class VisageCOCOeval(COCOeval):
        """COCOeval that preserves a custom `visage_ignore` flag (normal box matching, GT ignored)."""
        def _prepare(self):
            super()._prepare()
            for key in self._gts:
                for g in self._gts[key]:
                    if g.get("visage_ignore", 0):
                        g["ignore"] = 1
    return VisageCOCOeval


def _mean_valid(arr):
    """arr: precision slice; mean over valid (> -1) entries; NaN if none."""
    a = np.asarray(arr, dtype=np.float64)
    v = a[a > -1]
    return float(v.mean()) if v.size else float("nan")


def _dt_sort_key(d):
    b = d["bbox_xyxy"]
    return (-float(d["score"]), d["class_name"], str(d["image_id"]),
            round(float(b[0]), 6), round(float(b[1]), 6), round(float(b[2]), 6), round(float(b[3]), 6))


def evaluate_coco(images, gt, dt, max_dets=300, difficult_ignore=False, return_raw=False, classes=None):
    """Return dict of metrics. AP50:95 macro = mean over classes with GT support (NaN classes excluded)."""
    from pycocotools.cocoeval import COCOeval
    classes = list(classes) if classes is not None else list(CLASSES)
    VisageCOCOeval = _make_cocoeval_cls()
    if int(max_dets) <= 10:
        raise ValueError("max_dets must be > 10 (COCOeval requires strictly increasing maxDets)")
    # deterministic confidence-tie ordering independent of input order
    dt = sorted(dt, key=_dt_sort_key)
    # drop degenerate boxes (zero/negative width or height) - never score them
    def _valid(b):
        return (len(b) == 4) and (b[2] > b[0]) and (b[3] > b[1])
    n_gt_dropped = sum(1 for g in gt if not _valid(g["bbox_xyxy"]))
    n_dt_dropped = sum(1 for d in dt if not _valid(d["bbox_xyxy"]))
    gt = [g for g in gt if _valid(g["bbox_xyxy"])]
    dt = [d for d in dt if _valid(d["bbox_xyxy"])]
    cocoGt, cocoDt, _ = build_coco(images, gt, dt, difficult_ignore=difficult_ignore, classes=classes)
    if len(dt) > 0:
        cocoDt = cocoGt.loadRes([{"image_id": d["image_id"], "category_id": d["category_id"], "bbox": d["bbox"], "score": d["score"]} for d in cocoDt.dataset["annotations"]])
    E = VisageCOCOeval(cocoGt, cocoDt, "bbox")
    E.params.maxDets = [1, 10, int(max_dets)]
    E.params.areaRng = [list(x) for x in AREA_RNG]
    E.params.areaRngLbl = list(AREA_LBL)
    E.params.imgIds = sorted(cocoGt.getImgIds())
    E.evaluate(); E.accumulate()
    prec = E.eval["precision"]  # (T, R, K, A, M)
    mi = list(E.params.maxDets).index(int(max_dets))
    per_class = {}
    per_class_area = {}
    for k, c in enumerate(classes):
        gt_c = [g for g in gt if g["class_name"] == c and not (difficult_ignore and int(g.get("difficult", 0)) == 1)]
        n_gt = len(gt_c)
        has_dt = any(d["class_name"] == c for d in dt)
        raw_ap = _mean_valid(prec[:, :, k, 0, mi]) if n_gt else float("nan")
        if n_gt > 0 and (not has_dt or np.isnan(raw_ap)):
            raw_ap = 0.0
        ap50 = _mean_valid(prec[0, :, k, 0, mi]) if n_gt else float("nan")
        ap75 = _mean_valid(prec[5, :, k, 0, mi]) if n_gt else float("nan")
        if n_gt > 0 and not has_dt:
            ap50 = 0.0; ap75 = 0.0
        per_class[c] = {"AP50_95": raw_ap, "AP50": ap50, "AP75": ap75, "n_gt": int(n_gt)}
        per_class_area[c] = {}
        for ai, lbl in enumerate(AREA_LBL[1:], start=1):
            lo, hi = AREA_RNG[ai]
            n_bin = 0
            for g in gt_c:
                gb = g["bbox_xyxy"]
                area = max(gb[2] - gb[0], 0) * max(gb[3] - gb[1], 0)
                if lo <= area <= hi:
                    n_bin += 1
            if n_bin == 0:
                per_class_area[c][lbl] = float("nan")
            elif not has_dt:
                per_class_area[c][lbl] = 0.0
            else:
                v = _mean_valid(prec[:, :, k, ai, mi])
                per_class_area[c][lbl] = 0.0 if np.isnan(v) else v
    def nanmean(vals):
        v = [x for x in vals if not np.isnan(x)]
        return float(np.mean(v)) if v else float("nan")
    n_gt_eval = sum(1 for g in gt if not (difficult_ignore and int(g.get("difficult", 0)) == 1))
    out = {
        "AP50_95_macro": nanmean([per_class[c]["AP50_95"] for c in classes]),
        "AP50_macro": nanmean([per_class[c]["AP50"] for c in classes]),
        "AP75_macro": nanmean([per_class[c]["AP75"] for c in classes]),
        "per_class": per_class,
        "per_class_area": per_class_area,
        "n_gt": int(n_gt_eval), "n_gt_total_valid": len(gt), "n_dt": len(dt), "n_gt_zero_area_dropped": int(n_gt_dropped), "n_dt_zero_area_dropped": int(n_dt_dropped),
        "max_dets": int(max_dets),
        "area_bins": dict(zip(AREA_LBL, AREA_RNG)),
        "difficult_ignore": bool(difficult_ignore),
    }
    return (out, E) if return_raw else out
