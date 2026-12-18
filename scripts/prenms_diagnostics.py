# -*- coding: utf-8 -*-
"""Pre-NMS raw detection-head diagnostics for existing checkpoints (no retraining).

For every GT: max raw-box IoU across all 525 anchors (P3 400 / P4 100 / P5 25), best level,
class scores at best anchor, and max class scores among anchors with IoU>=0.5.
Separates: no regression candidate vs low class score vs NMS/post-filter issues.
"""
import os, sys, json, argparse, math
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, sampling as S, evaluator as EV
from train_pilot import build_model, ground_truth_for, CLASSES

ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))


def raw_boxes_xyxy(pred):
    """pred (B, 4+nc, A): cx,cy,w,h in input pixels -> xyxy (B,A,4)."""
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def iou_torch(a, b):
    """a (G,4), b (A,4) -> (G,A)."""
    x1 = torch.maximum(a[:, None, 0], b[None, :, 0]); y1 = torch.maximum(a[:, None, 1], b[None, :, 1])
    x2 = torch.minimum(a[:, None, 2], b[None, :, 2]); y2 = torch.minimum(a[:, None, 3], b[None, :, 3])
    inter = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    aa = torch.clamp(a[:, 2] - a[:, 0], min=0) * torch.clamp(a[:, 3] - a[:, 1], min=0)
    ba = torch.clamp(b[:, 2] - b[:, 0], min=0) * torch.clamp(b[:, 3] - b[:, 1], min=0)
    return inter / torch.clamp(aa[:, None] + ba[None, :] - inter, min=1e-9)


@torch.no_grad()
def run(model, rows, split, condition, R, device, batch_size=64, workers=4):
    from visage import data as DD
    ds = DD.VisageDataset(rows, ROOT_DATA, condition, train=False, R=R)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=DD.collate_eval, pin_memory=False)
    imgs_gt, gts = ground_truth_for(rows, condition, ROOT_DATA, R=R)
    gt_by_id = {}
    for g in gts:
        gt_by_id.setdefault(g["image_id"], []).append(g)
    recs = []
    model.eval()
    for batch in loader:
        x = batch["img"].to(device)
        out = model(x)
        pred = out[0] if isinstance(out, (tuple, list)) else out
        boxes = raw_boxes_xyxy(pred)  # B,A,4
        scores = pred[:, 4:, :]       # B,nc,A
        for bi, img_id in enumerate(batch["image_id"]):
            gs = gt_by_id.get(img_id, [])
            if not gs: continue
            gbox = torch.tensor([g["bbox_xyxy"] for g in gs], device=device, dtype=torch.float32)
            iou = iou_torch(gbox, boxes[bi])  # G,A
            for gi, g in enumerate(gs):
                ious = iou[gi]
                bi_idx = int(torch.argmax(ious).item()); max_iou = float(ious[bi_idx].item())
                c = EV.CLASS_TO_ID[g["class_name"]]
                sc_anchor = scores[bi, :, bi_idx]
                target_at_best = float(sc_anchor[c].item()); any_at_best = float(sc_anchor.max().item()); predcls = int(sc_anchor.argmax().item())
                mask = ious >= 0.5
                n50 = int(mask.sum().item())
                if n50 > 0:
                    target_at_05 = float(scores[bi, c][mask].max().item())
                    any_at_05 = float(scores[bi][:, mask].max().item())
                    predcls_at_05 = int(scores[bi][:, mask].max(dim=0).values.argmax().item())
                else:
                    target_at_05 = float("nan"); any_at_05 = float("nan"); predcls_at_05 = -1
                n3 = (R // 8) ** 2; n4 = (R // 16) ** 2
                level = "P3" if bi_idx < n3 else ("P4" if bi_idx < n3 + n4 else "P5")
                # best IoU per level
                lv = {}
                n3 = (R // 8) ** 2; n4 = (R // 16) ** 2
                for nm, sl in (("P3", slice(0, n3)), ("P4", slice(n3, n3 + n4)), ("P5", slice(n3 + n4, None))):
                    lv[nm] = float(ious[sl].max().item()) if ious[sl].numel() else float("nan")
                recs.append({"split": split, "condition": condition, "image_id": img_id, "class": g["class_name"], "difficult": int(g.get("difficult", 0)),
                             "gt_area": (g["bbox_xyxy"][2] - g["bbox_xyxy"][0]) * (g["bbox_xyxy"][3] - g["bbox_xyxy"][1]),
                             "max_raw_iou": max_iou, "best_level": level, "best_anchor": bi_idx,
                             "iou_P3": lv["P3"], "iou_P4": lv["P4"], "iou_P5": lv["P5"],
                             "target_score_at_best_iou": target_at_best, "any_score_at_best_iou": any_at_best, "predcls_at_best_iou": CLASSES[predcls],
                             "n_anchors_iou_ge_0.5": n50, "target_score_among_iou_ge_0.5": target_at_05, "any_score_among_iou_ge_0.5": any_at_05})
    return recs


def summarize(recs):
    out = {}
    for sp in sorted(set(r["split"] for r in recs)):
        out[sp] = {}
        for c in CLASSES + ["ALL"]:
            rs = [r for r in recs if r["split"] == sp and (c == "ALL" or r["class"] == c)]
            if not rs: continue
            mi = np.array([r["max_raw_iou"] for r in rs]); ts = np.array([r["target_score_at_best_iou"] for r in rs])
            anyb = np.array([r["any_score_at_best_iou"] for r in rs])
            has05 = np.array([r["n_anchors_iou_ge_0.5"] > 0 for r in rs])
            ts05 = np.array([r["target_score_among_iou_ge_0.5"] for r in rs if not math.isnan(r["target_score_among_iou_ge_0.5"])])
            lv = [r["best_level"] for r in rs]
            out[sp][c] = {
                "n_gt": len(rs),
                "max_raw_iou_median": float(np.median(mi)), "max_raw_iou_mean": float(mi.mean()),
                "frac_raw_iou_ge_0.1": float(np.mean(mi >= 0.1)), "frac_raw_iou_ge_0.3": float(np.mean(mi >= 0.3)), "frac_raw_iou_ge_0.5": float(np.mean(mi >= 0.5)),
                "frac_has_anchor_iou_ge_0.5": float(has05.mean()),
                "target_score_at_best_iou_median": float(np.median(ts)), "target_score_at_best_iou_p90": float(np.percentile(ts, 90)), "target_score_at_best_iou_max": float(ts.max()),
                "any_score_at_best_iou_median": float(np.median(anyb)), "any_score_at_best_iou_max": float(anyb.max()),
                "frac_target_score_at_best_ge_0.25": float(np.mean(ts >= 0.25)), "frac_target_score_at_best_ge_0.1": float(np.mean(ts >= 0.1)),
                "target_score_among_iou_ge_0.5_median": float(np.median(ts05)) if len(ts05) else None,
                "target_score_among_iou_ge_0.5_max": float(ts05.max()) if len(ts05) else None,
                "frac_target_score_among_iou_ge_0.5_ge_0.25": float(np.mean(ts05 >= 0.25)) if len(ts05) else None,
                "best_level_counts": {k: lv.count(k) for k in ("P3", "P4", "P5")},
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default="rgb_full")
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--splits", default="venue_exploratory,val")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--R", type=int, default=0, help="0=infer from config/preds default 160")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(len(CLASSES)).to(device)
    ck = torch.load(os.path.join(ROOT, args.run, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    R = args.R or int(ck.get("args", {}).get("imgsz", 160))
    recs = []
    for sp in args.splits.split(","):
        rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"), os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=sp)
        r = run(model, rows, sp, args.condition, R, device, workers=args.workers)
        recs.extend(r)
        print("done", sp, len(r), flush=True)
    out = {"run": args.run, "condition": args.condition, "R": R, "checkpoint": os.path.join(args.run, "best.pt"),
           "definition": "raw pre-NMS/pre-confidence-filter detection head output (B,4+nc,525); boxes cx,cy,w,h in R-frame pixels; anchors P3=0:400,P4=400:500,P5=500:525",
           "summary": summarize(recs)}
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"prenms_{args.condition}_{args.run.replace('/','_')}.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
