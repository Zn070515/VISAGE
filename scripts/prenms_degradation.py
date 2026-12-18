# -*- coding: utf-8 -*-
"""Pre-NMS raw-head diagnostics under controlled brightness/saturation degradation on val (rgb_full_s42)."""
import os, sys, json, argparse
import numpy as np, cv2, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV, sampling as S
from train_pilot import build_model
from prenms_diagnostics import raw_boxes_xyxy, iou_torch, summarize
from controlled_degradation import make_bright, make_saturation, deg_none, combined, make_contrast

ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))

@torch.no_grad()
def run_degraded(model, rows, split, condition, R, device, deg, name, batch_size=64):
    imgs_gt, gts = __import__("train_pilot").ground_truth_for(rows, condition, ROOT_DATA, R=R)
    gt_by_id = {}
    for g in gts: gt_by_id.setdefault(g["image_id"], []).append(g)
    recs = []
    model.eval()
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s+batch_size]
        tens = []
        for r in chunk:
            bgr = cv2.imread(os.path.join(ROOT_DATA, r["relative_image_path"]), cv2.IMREAD_COLOR)
            bgr = deg(bgr)
            tens.append(torch.from_numpy(np.ascontiguousarray(S.sample_condition(bgr, condition, R) / np.float32(255.0))))
        x = torch.stack(tens, 0).to(device)
        out = model(x); pred = out[0] if isinstance(out, (tuple, list)) else out
        boxes = raw_boxes_xyxy(pred); scores = pred[:, 4:, :]
        for bi, r in enumerate(chunk):
            gs = gt_by_id.get(r["image_id"], [])
            if not gs: continue
            gbox = torch.tensor([g["bbox_xyxy"] for g in gs], device=device, dtype=torch.float32)
            iou = iou_torch(gbox, boxes[bi])
            for gi, g in enumerate(gs):
                ious = iou[gi]; idx = int(torch.argmax(ious)); max_iou = float(ious[idx])
                c = EV.CLASS_TO_ID[g["class_name"]]; sc = scores[bi, :, idx]
                mask = ious >= 0.5; n50 = int(mask.sum())
                t05 = float(scores[bi, c][mask].max()) if n50 else float("nan")
                recs.append({"split": f"{split}_{name}", "condition": condition, "image_id": r["image_id"], "class": g["class_name"], "difficult": int(g.get("difficult",0)),
                             "gt_area": (g["bbox_xyxy"][2]-g["bbox_xyxy"][0])*(g["bbox_xyxy"][3]-g["bbox_xyxy"][1]),
                             "max_raw_iou": max_iou, "best_level": "P3" if idx < (R//8)**2 else ("P4" if idx < (R//8)**2 + (R//16)**2 else "P5"), "best_anchor": idx,
                             "iou_P3": float(ious[:(R//8)**2].max()), "iou_P4": float(ious[(R//8)**2:(R//8)**2+(R//16)**2].max()), "iou_P5": float(ious[(R//8)**2+(R//16)**2:].max()) if ious[(R//8)**2+(R//16)**2:].numel() else float("nan"),
                             "target_score_at_best_iou": float(sc[c]), "any_score_at_best_iou": float(sc.max()), "predcls_at_best_iou": __import__("train_pilot").CLASSES[int(sc.argmax())],
                             "n_anchors_iou_ge_0.5": n50, "target_score_among_iou_ge_0.5": t05, "any_score_among_iou_ge_0.5": float(scores[bi][:,mask].max()) if n50 else float("nan")})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default="rgb_full")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(5).to(device)
    ck = torch.load(os.path.join(ROOT, args.run, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"]); R = int(ck.get("args", {}).get("imgsz", 160))
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"), os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=args.split)
    if args.limit: rows = rows[:args.limit]
    degs = [("none", deg_none), ("brightness_0.7", make_bright(0.7)), ("brightness_0.5", make_bright(0.5)), ("brightness_0.35", make_bright(0.35)), ("saturation_0.5", make_saturation(0.5)), ("contrast_0.5", make_contrast(0.5)), ("combined_venue_like", combined)]
    recs = []
    for name, fn in degs:
        r = run_degraded(model, rows, args.split, args.condition, R, device, fn, name)
        recs.extend(r)
        print("done", name, len(r), flush=True)
    out = {"run": args.run, "condition": args.condition, "R": R, "split": args.split, "note": "synthetic degradations applied to original BGR before letterbox; raw pre-NMS head output",
           "summary": summarize(recs)}
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"prenms_degradation_{args.condition}_{args.split}.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
