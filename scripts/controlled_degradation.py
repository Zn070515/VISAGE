# -*- coding: utf-8 -*-
"""P2-Diagnostic Experiment B: controlled imaging degradations on val split with existing rgb_full seed-42 model.
Inference-only; exploratory mechanism probe. Degradations applied to original BGR before letterbox/sampling.
"""
import os, sys, json, math
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import sampling as S, data as D, evaluator as EV
from train_pilot import build_model, ground_truth_for, CLASSES
import p0_diagnostics as P0D


def deg_none(bgr): return bgr
def make_bright(f):
    return lambda b: np.clip(b.astype(np.float32) * f, 0, 255).astype(np.uint8)
def make_contrast(f):
    def fn(b):
        x = b.astype(np.float32); m = float(x.mean())
        return np.clip((x - m) * f + m, 0, 255).astype(np.uint8)
    return fn
def make_saturation(f):
    def fn(b):
        gray = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
        out = gray[..., None] + f * (b.astype(np.float32) - gray[..., None])
        return np.clip(out, 0, 255).astype(np.uint8)
    return fn
def make_blur(sigma):
    return lambda b: cv2.GaussianBlur(b, (0, 0), sigmaX=float(sigma))
def make_temp(scale):
    # warm: R*scale, B/scale ; cool opposite
    def fn(b):
        x = b.astype(np.float32).copy()
        x[..., 2] *= scale; x[..., 0] /= scale
        return np.clip(x, 0, 255).astype(np.uint8)
    return fn
def combined(b):
    b = make_bright(0.55)(b)
    b = make_contrast(0.70)(b)
    b = make_saturation(0.68)(b)
    b = make_blur(1.0)(b)
    return b


@torch.no_grad()
def eval_degraded(model, rows, root, degrade_fn, device, batch_size=64, conf=0.001, iou=0.7, max_det=300):
    from ultralytics.utils.nms import non_max_suppression
    # cache originals
    bgr_list = []
    for r in rows:
        bgr = cv2.imread(os.path.join(root, r["relative_image_path"]), cv2.IMREAD_COLOR)
        bgr_list.append(degrade_fn(bgr))
    imgs_gt, gts = ground_truth_for(rows, "rgb_full", root)
    model.eval()
    dts = []
    with torch.no_grad():
        for s in range(0, len(rows), batch_size):
            tens = []
            for k in range(s, min(s + batch_size, len(rows))):
                t = S.sample_condition(bgr_list[k], "rgb_full")
                tens.append(torch.from_numpy(np.ascontiguousarray(t / np.float32(255.0))))
            im = torch.stack(tens, 0).to(device)
            out = model(im)
            if isinstance(out, (list, tuple)): out = out[0]
            dets = non_max_suppression(out, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=len(CLASSES))
            for k, det in zip(range(s, min(s + batch_size, len(rows))), dets):
                if det is None or len(det) == 0: continue
                img_id = rows[k]["image_id"]
                for row in det.detach().cpu().numpy():
                    x1, y1, x2, y2, score, cls = row[:6]
                    x1 = float(np.clip(x1, 0, 160)); x2 = float(np.clip(x2, 0, 160)); y1 = float(np.clip(y1, 0, 160)); y2 = float(np.clip(y2, 0, 160))
                    if x2 <= x1 or y2 <= y1: continue
                    dts.append({"image_id": img_id, "class_name": CLASSES[int(cls)], "bbox_xyxy": [x1, y1, x2, y2], "score": float(score)})
    return EV.evaluate_coco(imgs_gt, gts, dts, max_dets=max_det, difficult_ignore=False), dts


def main():
    out = os.path.join(ROOT, "runs", "p2_pilot", "diagnostics"); os.makedirs(out, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(len(CLASSES)).to(device)
    ck = torch.load(os.path.join(ROOT, "runs", "p2_pilot", "rgb_full_s42", "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables", "data_manifest.csv"),
                                 os.path.join(ROOT, "deliverables", "split_candidate.csv"), split_value="val")
    root = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))
    conditions = [
        ("none", deg_none),
        ("brightness_0.7", make_bright(0.7)), ("brightness_0.5", make_bright(0.5)), ("brightness_0.35", make_bright(0.35)),
        ("contrast_0.7", make_contrast(0.7)), ("contrast_0.5", make_contrast(0.5)),
        ("saturation_0.5", make_saturation(0.5)), ("saturation_0.0", make_saturation(0.0)),
        ("blur_0.5", make_blur(0.5)), ("blur_1.0", make_blur(1.0)), ("blur_1.5", make_blur(1.5)),
        ("warm_1.1", make_temp(1.1)), ("cool_0.9", make_temp(0.9)),
        ("combined_venue_like", combined),
    ]
    gt_images = P0D.gt_for_rows(rows)
    res = {}
    for name, fn in conditions:
        m, dts = eval_degraded(model, rows, root, fn, device)
        ex05 = P0D.explicit_diagnostics(rows, gt_images, dts, tau=0.5, bg=0.1)
        ex075 = P0D.explicit_diagnostics(rows, gt_images, dts, tau=0.75, bg=0.1)
        res[name] = {"metrics": m, "explicit_tau0.5": ex05, "explicit_tau0.75": ex075}
        print(name, "AP50:95", round(m["AP50_95_macro"], 4), "AP50", round(m["AP50_macro"], 4), "AP75", round(m["AP75_macro"], 4),
              "caR50", round(ex05["class_agnostic_recall_over_gt"], 4), "caR75", round(ex075["class_agnostic_recall_over_gt"], 4),
              "perclass", {c: round(m["per_class"][c]["AP50_95"], 4) for c in CLASSES}, flush=True)
    with open(os.path.join(out, "degradation_val_rgb_full_s42.json"), "w", encoding="utf-8") as f:
        json.dump({"split": "val", "checkpoint": "rgb_full_s42/best.pt", "conf": 0.001, "nms_iou": 0.7, "max_det": 300, "note": "difficult GT treated as normal GT (primary convention); degradations applied to original BGR before letterbox", "results": res}, f, ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    main()
