# -*- coding: utf-8 -*-
"""Foreground/background colour intervention diagnostic on val (rgb_full_s42, inference-only).
GT boxes define foreground mask (class-agnostic, all valid GT boxes). Variants:
  none, bg_gray (background desaturated, foreground colour kept), fg_gray (foreground desaturated, background colour kept),
  both_gray, bg_mean (background replaced by its mean colour), fg_gray_bg_mean, fg_color_keep_bg_gray etc.
"""
import os, sys, json, argparse
import numpy as np, cv2, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV, sampling as S
from train_pilot import build_model, ground_truth_for, CLASSES
ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))


def gray3(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def make_mask(shape, boxes):
    m = np.zeros(shape[:2], np.uint8)
    for b in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        x1 = max(0, x1); y1 = max(0, y1); x2 = min(shape[1], max(x2, x1 + 1)); y2 = min(shape[0], max(y2, y1 + 1))
        m[y1:y2, x1:x2] = 1
    return m.astype(bool)


def intervene(bgr, boxes, mode):
    if mode == "none": return bgr
    fg = make_mask(bgr.shape, boxes); bg = ~fg
    out = bgr.copy(); g3 = gray3(bgr)
    if mode == "bg_gray": out[bg] = g3[bg]
    elif mode == "fg_gray": out[fg] = g3[fg]
    elif mode == "both_gray": out = g3
    elif mode == "bg_mean":
        if bg.any(): out[bg] = bgr[bg].mean(axis=0).astype(np.uint8)
    elif mode == "fg_mean":
        if fg.any(): out[fg] = bgr[fg].mean(axis=0).astype(np.uint8)
    elif mode == "fg_gray_bg_mean":
        out[fg] = g3[fg]
        if bg.any(): out[bg] = bgr[bg].mean(axis=0).astype(np.uint8)
    elif mode == "bg_zero_color":
        # keep background luminance, remove its chroma: gray background, foreground unchanged
        out[bg] = g3[bg]
    else: raise ValueError(mode)
    return out


@torch.no_grad()
def evaluate_variant(model, rows, gt_by_id, variant, device, batch_size=64, R=160):
    from ultralytics.utils.nms import non_max_suppression
    imgs_gt, gts = ground_truth_for(rows, "rgb_full", ROOT_DATA, R=R)
    dts = []
    model.eval()
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s+batch_size]; tens = []
        for r in chunk:
            bgr = cv2.imread(os.path.join(ROOT_DATA, r["relative_image_path"]), cv2.IMREAD_COLOR)
            boxes = [g["bbox_xyxy"] for g in gt_by_id.get(r["image_id"], [])]
            # map boxes from 160 frame back to original pixel coords for mask
            W, H = int(float(r["width"])), int(float(r["height"])); geom = S.letterbox_geometry(W, H, R)
            orig = [((b[0]-geom["ox"])/geom["sx"], (b[1]-geom["oy"])/geom["sy"], (b[2]-geom["ox"])/geom["sx"], (b[3]-geom["oy"])/geom["sy"]) for b in boxes]
            bgr = intervene(bgr, orig, variant)
            tens.append(torch.from_numpy(np.ascontiguousarray(S.sample_condition(bgr, "rgb_full", R) / np.float32(255.0))))
        out = model(torch.stack(tens, 0).to(device))
        if isinstance(out, (list, tuple)): out = out[0]
        dets = non_max_suppression(out, conf_thres=0.001, iou_thres=0.7, max_det=300, nc=5)
        for r, det in zip(chunk, dets):
            if det is None or len(det) == 0: continue
            for row in det.detach().cpu().numpy():
                x1, y1, x2, y2, score, cls = row[:6]
                x1 = float(np.clip(x1, 0, R)); x2 = float(np.clip(x2, 0, R)); y1 = float(np.clip(y1, 0, R)); y2 = float(np.clip(y2, 0, R))
                if x2 <= x1 or y2 <= y1: continue
                dts.append({"image_id": r["image_id"], "class_name": CLASSES[int(cls)], "bbox_xyxy": [x1, y1, x2, y2], "score": float(score)})
    return EV.evaluate_coco(imgs_gt, gts, dts, max_dets=300, difficult_ignore=False), dts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs/p2_pilot/diagnostics/fgbg_val_rgb_full_s42.json")
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(5).to(device)
    ck = torch.load(os.path.join(ROOT, args.run, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    R = int(ck.get("args", {}).get("imgsz", 160))
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"), os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=args.split)
    if args.limit: rows = rows[:args.limit]
    imgs_gt, gts = ground_truth_for(rows, "rgb_full", ROOT_DATA, R=R)
    gt_by_id = {}
    for g in gts: gt_by_id.setdefault(g["image_id"], []).append(g)
    variants = ["none", "bg_gray", "fg_gray", "both_gray", "bg_mean", "fg_mean", "fg_gray_bg_mean"]
    res = {}
    for v in variants:
        m, dts = evaluate_variant(model, rows, gt_by_id, v, device, R=R)
        res[v] = {"metrics": m, "n_dt": len(dts)}
        print(v, "AP50:95", round(m["AP50_95_macro"], 4), "AP50", round(m["AP50_macro"], 4),
              {c: round(m["per_class"][c]["AP50_95"], 3) for c in CLASSES}, flush=True)
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    json.dump({"split": args.split, "run": args.run, "R": R, "note": "GT-box mask interventions at original BGR before letterbox; class-agnostic mask from all valid GT",
               "results": res}, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    main()
