# -*- coding: utf-8 -*-
"""Controls for foreground/background colour interventions (val, inference-only).

Addresses two review concerns about hard GT-box masks:
- boundary/feathered mask control: `bg_gray_soft` desaturates background with a Gaussian-feathered
  alpha around GT boxes (reduces artificial hard rectangular boundaries);
- random-box position control: `gray_random_boxes` desaturates rectangles of the same sizes and
  number placed at random locations (deterministic per image id), not aligned to GT objects;
- `bg_gray_dilate`: keep colour in slightly dilated GT boxes before desaturating the rest.
"""
import os, sys, json, argparse, hashlib
import numpy as np, cv2, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV, sampling as S
from train_pilot import build_model, ground_truth_for, CLASSES
from fg_bg_color_intervention import gray3, make_mask, evaluate_variant
ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))


def make_mask_dilated(shape, boxes, frac=0.25):
    m = np.zeros(shape[:2], np.uint8)
    for b in boxes:
        x1, y1, x2, y2 = [float(v) for v in b]
        dx = frac * max(1.0, x2 - x1); dy = frac * max(1.0, y2 - y1)
        X1 = max(0, int(round(x1 - dx))); Y1 = max(0, int(round(y1 - dy)))
        X2 = min(shape[1], max(X1 + 1, int(round(x2 + dx)))); Y2 = min(shape[0], max(Y1 + 1, int(round(y2 + dy))))
        m[Y1:Y2, X1:X2] = 1
    return m.astype(bool)


def make_mask_random(shape, boxes, image_id, seed=20261218):
    """Random rectangles of the same sizes/numbers as GT boxes, placed to avoid any overlap with GT boxes."""
    rng = np.random.default_rng(seed ^ (int(hashlib.sha256(str(image_id).encode()).hexdigest()[:8], 16)))
    H, W = shape[:2]
    m = np.zeros((H, W), np.uint8)
    for b in boxes:
        x1, y1, x2, y2 = [float(v) for v in b]
        w = max(2.0, x2 - x1); h = max(2.0, y2 - y1)
        placed = False
        for _attempt in range(200):
            nx1 = int(round(rng.uniform(0, max(1.0, W - w)))); ny1 = int(round(rng.uniform(0, max(1.0, H - h))))
            nx2 = min(W, max(nx1 + 1, int(round(nx1 + w)))); ny2 = min(H, max(ny1 + 1, int(round(ny1 + h))))
            ok = True
            for gx1, gy1, gx2, gy2 in boxes:
                if nx1 < gx2 and nx2 > gx1 and ny1 < gy2 and ny2 > gy1:
                    ok = False; break
            if ok:
                m[ny1:ny2, nx1:nx2] = 1; placed = True; break
        if not placed:
            continue
    return m.astype(bool)


def intervene_ctrl(bgr, boxes, mode, image_id=None):
    if mode == "none":
        return bgr
    g3 = gray3(bgr)
    out = bgr.copy()
    if mode == "bg_gray":
        fg = make_mask(bgr.shape, boxes); out[~fg] = g3[~fg]
    elif mode == "bg_gray_dilate":
        fg = make_mask_dilated(bgr.shape, boxes, frac=0.25); out[~fg] = g3[~fg]
    elif mode == "bg_gray_soft":
        # feathered background mask: foreground interior stays alpha=1; transition only outside boxes
        fg_b = make_mask(bgr.shape, boxes)
        fg = fg_b.astype(np.uint8) * 255
        short = np.sqrt(max(1.0, float(fg.sum() / max(1, len(boxes)))))
        sigma = max(1.0, 0.25 * short)
        blur = cv2.GaussianBlur(fg, (0, 0), sigmaX=sigma, sigmaY=sigma).astype(np.float32) / 255.0
        alpha = np.maximum(fg_b.astype(np.float32), blur)
        out = (alpha[..., None] * bgr.astype(np.float32) + (1.0 - alpha[..., None]) * g3.astype(np.float32)).clip(0, 255).astype(np.uint8)
    elif mode == "gray_random_boxes":
        m = make_mask_random(bgr.shape, boxes, image_id)
        out[m] = g3[m]
    elif mode == "fg_gray":
        fg = make_mask(bgr.shape, boxes); out[fg] = g3[fg]
    else:
        raise ValueError(mode)
    return out


@torch.no_grad()
def evaluate_ctrl(model, rows, gt_by_id, variant, device, batch_size=64, R=160):
    from ultralytics.utils.nms import non_max_suppression
    imgs_gt, gts = ground_truth_for(rows, "rgb_full", ROOT_DATA, R=R)
    dts = []
    model.eval()
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]; tens = []
        for r in chunk:
            bgr = cv2.imread(os.path.join(ROOT_DATA, r["relative_image_path"]), cv2.IMREAD_COLOR)
            boxes = [g["bbox_xyxy"] for g in gt_by_id.get(r["image_id"], [])]
            W, H = int(float(r["width"])), int(float(r["height"])); geom = S.letterbox_geometry(W, H, R)
            orig = [((b[0] - geom["ox"]) / geom["sx"], (b[1] - geom["oy"]) / geom["sy"], (b[2] - geom["ox"]) / geom["sx"], (b[3] - geom["oy"]) / geom["sy"]) for b in boxes]
            bgr = intervene_ctrl(bgr, orig, variant, r["image_id"])
            tens.append(torch.from_numpy(np.ascontiguousarray(S.sample_condition(bgr, "rgb_full", R) / np.float32(255.0))))
        out = model(torch.stack(tens, 0).to(device))
        if isinstance(out, (list, tuple)):
            out = out[0]
        dets = non_max_suppression(out, conf_thres=0.001, iou_thres=0.7, max_det=300, nc=len(CLASSES))
        for r, det in zip(chunk, dets):
            if det is None or len(det) == 0:
                continue
            for row in det.detach().cpu().numpy():
                x1, y1, x2, y2, score, cls = row[:6]
                x1 = float(np.clip(x1, 0, R)); x2 = float(np.clip(x2, 0, R)); y1 = float(np.clip(y1, 0, R)); y2 = float(np.clip(y2, 0, R))
                if x2 <= x1 or y2 <= y1:
                    continue
                dts.append({"image_id": r["image_id"], "class_name": CLASSES[int(cls)], "bbox_xyxy": [x1, y1, x2, y2], "score": float(score)})
    return EV.evaluate_coco(imgs_gt, gts, dts, max_dets=300, difficult_ignore=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs/p2_pilot/diagnostics/fgbg_mask_controls_val_rgb_full_s42.json")
    ap.add_argument("--variants", default="none,bg_gray,bg_gray_dilate,bg_gray_soft,gray_random_boxes,fg_gray")
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(len(CLASSES)).to(device)
    ck = torch.load(os.path.join(ROOT, args.run, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    R = int(ck.get("args", {}).get("imgsz", 160))
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"),
                                 os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=args.split)
    if args.limit:
        rows = rows[:args.limit]
    _, gts = ground_truth_for(rows, "rgb_full", ROOT_DATA, R=R)
    gt_by_id = {}
    for g in gts:
        gt_by_id.setdefault(g["image_id"], []).append(g)
    res = {}
    for v in [x.strip() for x in args.variants.split(",") if x.strip()]:
        m = evaluate_ctrl(model, rows, gt_by_id, v, device, R=R)
        res[v] = {"metrics": m}
        print(v, "AP50:95", round(m["AP50_95_macro"], 4), {c: round(m["per_class"][c]["AP50_95"], 3) for c in CLASSES}, flush=True)
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    json.dump({"split": args.split, "run": args.run, "R": R, "results": res}, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)


if __name__ == "__main__":
    main()
