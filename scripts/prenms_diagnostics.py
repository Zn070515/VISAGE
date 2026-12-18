# -*- coding: utf-8 -*-
"""Pre-NMS raw detection-head diagnostics for existing checkpoints (no retraining).

For every GT: max raw-box IoU across all anchors (P3/P4/P5), best level,
class scores at best anchor, target/any score among candidate anchors at multiple IoU thresholds,
predicted class rank, joint IoU x confidence response fields, and foreground/local-background
luminance/colour descriptors from the model input tensor (for stratification by target scale and
photometric local contrast).

Definitions (important):
- `n_anchors_iou_ge_t` counts anchors with raw box IoU >= t for that GT.
- `target_score_among_iou_ge_t` is the max target-class score among anchors with IoU >= t.
  Fractions computed from it are CONDITIONAL on the GT having at least one such candidate;
  unconditional-over-all-GT rates are also reported explicitly as `*_over_all_gt`.
"""
import os, sys, json, argparse, math
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, sampling as S, evaluator as EV
from train_pilot import build_model, ground_truth_for, CLASSES, TirodAnnotationLoader
from visage.external import TIROD_CLASSES

ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))

IOU_TAUS = (0.3, 0.5, 0.75)
CONF_TAUS = (0.1, 0.25, 0.5)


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


def _rank_of(score, target_idx):
    """1 = target class is highest-scoring class (ties count as not strictly greater)."""
    s = score.detach().cpu().numpy()
    return int(1 + np.sum(s > s[target_idx]))


def _local_photo_stats(arr, box, condition):
    """arr: (3,R,R) float code values 0..255 in model channel order; box xyxy in R frame.
    Returns dict of foreground / local-background luminance and colour-contrast descriptors."""
    R = arr.shape[1]
    x1, y1, x2, y2 = [float(v) for v in box]
    w = max(1.0, x2 - x1); h = max(1.0, y2 - y1)
    ix1 = max(0, int(math.floor(x1))); iy1 = max(0, int(math.floor(y1)))
    ix2 = min(R, max(ix1 + 1, int(math.ceil(x2)))); iy2 = min(R, max(iy1 + 1, int(math.ceil(y2))))
    if ix2 <= ix1 or iy2 <= iy1:
        ix1, iy1, ix2, iy2 = 0, 0, R, R
    margin = max(2, int(round(0.25 * max(w, h))))
    ex1 = max(0, ix1 - margin); ey1 = max(0, iy1 - margin)
    ex2 = min(R, ix2 + margin); ey2 = min(R, iy2 + margin)
    def stats(sub):  # sub: (3,h,w)
        if condition == "rgb_full":
            r, g, b = sub[0], sub[1], sub[2]
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            return float(luma.mean()), np.array([r.mean(), g.mean(), b.mean()], dtype=np.float64), float(np.mean(np.abs(r-g) + np.abs(g-b) + np.abs(r-b)))
        # ycc conditions: channels [Y, Cr, Cb]
        luma = sub[0]
        chroma = sub[1:3] - 128.0
        return float(luma.mean()), np.array([chroma[0].mean(), chroma[1].mean()], dtype=np.float64), float(np.sqrt((chroma[0]**2 + chroma[1]**2)).mean())
    fg = arr[:, iy1:iy2, ix1:ix2]
    fg_luma, fg_col, fg_sat = stats(fg)
    ring_parts = []
    if ey1 < iy1: ring_parts.append(arr[:, ey1:iy1, ex1:ex2].reshape(3, -1))
    if iy2 < ey2: ring_parts.append(arr[:, iy2:ey2, ex1:ex2].reshape(3, -1))
    if ex1 < ix1: ring_parts.append(arr[:, iy1:iy2, ex1:ix1].reshape(3, -1))
    if ix2 < ex2: ring_parts.append(arr[:, iy1:iy2, ix2:ex2].reshape(3, -1))
    if ring_parts:
        bg = np.concatenate(ring_parts, axis=1)
    else:
        mask = np.ones((R, R), dtype=bool); mask[iy1:iy2, ix1:ix2] = False
        bg = arr[:, mask]
    bg_luma, bg_col, bg_sat = stats(bg.reshape(3, -1, 1)[:, :, 0]) if bg.ndim == 2 else stats(bg)
    if condition == "rgb_full":
        bg_colour_contrast = float(np.linalg.norm(fg_col - bg_col))
    else:
        bg_colour_contrast = float(np.linalg.norm(fg_col - bg_col))
    return {"fg_luma": fg_luma, "bg_luma": bg_luma, "fg_bg_luma_diff": abs(fg_luma - bg_luma),
            "fg_bg_colour_contrast": bg_colour_contrast, "fg_saturation_proxy": fg_sat, "bg_saturation_proxy": bg_sat}


@torch.no_grad()
def run(model, rows, split, condition, R, device, batch_size=64, workers=4, model_name="model", classes=None, dataset_root=None, annotation_loader=None):
    from visage import data as DD
    classes = list(classes) if classes is not None else list(CLASSES)
    class_to_id = {c: i for i, c in enumerate(classes)}
    dataset_root = dataset_root or ROOT_DATA
    ds = DD.VisageDataset(rows, dataset_root, condition, train=False, R=R, classes=classes, annotation_loader=annotation_loader)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=DD.collate_eval, pin_memory=False)
    imgs_gt, gts = ground_truth_for(rows, condition, dataset_root, R=R, classes=classes, annotation_loader=annotation_loader)
    gt_by_id = {}
    for g in gts:
        gt_by_id.setdefault(g["image_id"], []).append(g)
    recs = []
    model.eval()
    n3 = (R // 8) ** 2; n4 = (R // 16) ** 2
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
            arr_np = (x[bi].detach().float().cpu().numpy() * 255.0).astype(np.float32)
            img_preds = pred[bi]  # (4+nc, A)
            for gi, g in enumerate(gs):
                ious = iou[gi]
                bi_idx = int(torch.argmax(ious).item()); max_iou = float(ious[bi_idx].item())
                c = class_to_id[g["class_name"]]
                sc_anchor = scores[bi, :, bi_idx]
                target_at_best = float(sc_anchor[c].item()); any_at_best = float(sc_anchor.max().item())
                predcls = int(sc_anchor.argmax().item())
                other_at_best = float(torch.cat([sc_anchor[:c], sc_anchor[c + 1:]]).max().item()) if sc_anchor.numel() > 1 else 0.0
                rec = {"split": split, "condition": condition, "model": model_name, "image_id": img_id, "class": g["class_name"],
                       "difficult": int(g.get("difficult", 0)),
                       "gt_area": float((g["bbox_xyxy"][2] - g["bbox_xyxy"][0]) * (g["bbox_xyxy"][3] - g["bbox_xyxy"][1])),
                       "max_raw_iou": max_iou, "best_level": "P3" if bi_idx < n3 else ("P4" if bi_idx < n3 + n4 else "P5"),
                       "best_anchor": bi_idx,
                       "iou_P3": float(ious[:n3].max().item()) if n3 else float("nan"),
                       "iou_P4": float(ious[n3:n3 + n4].max().item()) if n4 else float("nan"),
                       "iou_P5": float(ious[n3 + n4:].max().item()) if ious[n3 + n4:].numel() else float("nan"),
                       "target_score_at_best_iou": target_at_best, "any_score_at_best_iou": any_at_best,
                       "other_score_at_best_iou": other_at_best,
                       "predcls_at_best_iou": classes[predcls],
                       "target_rank_at_best_iou": _rank_of(sc_anchor, c),
                       "predcls_at_best_correct": int(predcls == c)}
                for tau in IOU_TAUS:
                    mask = ious >= tau
                    n_t = int(mask.sum().item())
                    key = str(tau)
                    rec[f"n_anchors_iou_ge_{key}"] = n_t
                    if n_t > 0:
                        sub = scores[bi][:, mask]  # nc, n_t
                        rec[f"target_score_among_iou_ge_{key}"] = float(sub[c].max().item())
                        rec[f"any_score_among_iou_ge_{key}"] = float(sub.max().item())
                        if abs(tau - 0.5) < 1e-9:
                            per_cls_max = sub.max(dim=1).values  # (nc,) max over candidate anchors per class
                            pcls = int(per_cls_max.argmax().item())
                            rec["predcls_at_05"] = classes[pcls]
                            rec["predcls_at_05_correct"] = int(pcls == c)
                            rec["target_rank_at_05"] = _rank_of(per_cls_max, c)
                            rec["other_score_among_iou_ge_0.5"] = float(torch.cat([sub[:c].reshape(-1), sub[c + 1:].reshape(-1)]).max().item()) if sub.shape[0] > 1 else 0.0
                    else:
                        rec[f"target_score_among_iou_ge_{key}"] = float("nan")
                        rec[f"any_score_among_iou_ge_{key}"] = float("nan")
                        if abs(tau - 0.5) < 1e-9:
                            rec["predcls_at_05"] = None; rec["predcls_at_05_correct"] = None; rec["target_rank_at_05"] = None
                            rec["other_score_among_iou_ge_0.5"] = float("nan")
                # joint success exists iff max_raw_iou >= tau and target_score_among_iou_ge_tau >= conf
                for tau in IOU_TAUS:
                    ts = rec[f"target_score_among_iou_ge_{tau}"]
                    for conf in CONF_TAUS:
                        ok = (not math.isnan(ts)) and ts >= conf
                        rec[f"joint_tau{tau}_conf{conf}"] = int(ok)
                rec.update(_local_photo_stats(arr_np, g["bbox_xyxy"], condition))
                recs.append(rec)
    return recs


def _strata(rs, var):
    vals = np.array([r.get(var, float("nan")) for r in rs], dtype=np.float64)
    ok = np.isfinite(vals)
    if ok.sum() < 2:
        return None
    med = float(np.median(vals[ok]))
    out = {}
    for name, sel in (("low", ok & (vals < med)), ("high", ok & (vals >= med))):
        sub = [r for r, s in zip(rs, sel) if s]
        if not sub:
            continue
        mi = np.array([r["max_raw_iou"] for r in sub])
        ts = np.array([r["target_score_among_iou_ge_0.5"] for r in sub if not math.isnan(r["target_score_among_iou_ge_0.5"])])
        anyts = np.array([r["target_score_at_best_iou"] for r in sub])
        out[name] = {"n": len(sub), "median_value": float(np.median(vals[sel])),
                     "frac_raw_iou_ge_0.5": float(np.mean(mi >= 0.5)),
                     "target_score_at_best_iou_median": float(np.median(anyts)),
                     "target_score_among_iou_ge_0.5_median": float(np.median(ts)) if len(ts) else None,
                     "frac_target_score_among_iou_ge_0.5_ge_0.25": float(np.mean(ts >= 0.25)) if len(ts) else None,
                     "joint_tau0.5_conf0.25_all_gt": float(np.mean([r["joint_tau0.5_conf0.25"] for r in sub]))}
    return {"median_split": med, "bins": out}


def summarize(recs, classes=None):
    classes = list(classes) if classes is not None else list(CLASSES)
    out = {}
    for sp in sorted(set(r["split"] for r in recs)):
        out[sp] = {}
        for c in classes + ["ALL"]:
            rs = [r for r in recs if r["split"] == sp and (c == "ALL" or r["class"] == c)]
            if not rs: continue
            n = len(rs)
            mi = np.array([r["max_raw_iou"] for r in rs])
            ts = np.array([r["target_score_at_best_iou"] for r in rs])
            anyb = np.array([r["any_score_at_best_iou"] for r in rs])
            has05 = np.array([r["n_anchors_iou_ge_0.5"] > 0 for r in rs]) if "n_anchors_iou_ge_0.5" in rs[0] else np.array([not math.isnan(r.get("target_score_among_iou_ge_0.5", float("nan"))) for r in rs])
            ts05_all = np.array([r.get("target_score_among_iou_ge_0.5", float("nan")) for r in rs], dtype=np.float64)
            ts05 = ts05_all[np.isfinite(ts05_all)]
            lv = [r["best_level"] for r in rs]
            d = {
                "n_gt": n,
                "max_raw_iou_median": float(np.median(mi)), "max_raw_iou_mean": float(mi.mean()),
                "frac_raw_iou_ge_0.1": float(np.mean(mi >= 0.1)), "frac_raw_iou_ge_0.3": float(np.mean(mi >= 0.3)),
                "frac_raw_iou_ge_0.5": float(np.mean(mi >= 0.5)), "frac_raw_iou_ge_0.75": float(np.mean(mi >= 0.75)),
                "frac_has_anchor_iou_ge_0.5": float(has05.mean()),
                "target_score_at_best_iou_median": float(np.median(ts)), "target_score_at_best_iou_p90": float(np.percentile(ts, 90)),
                "target_score_at_best_iou_max": float(ts.max()),
                "any_score_at_best_iou_median": float(np.median(anyb)), "any_score_at_best_iou_max": float(anyb.max()),
                "other_score_at_best_iou_median": float(np.median([r.get("other_score_at_best_iou", 0.0) for r in rs])),
                "frac_target_score_at_best_ge_0.25": float(np.mean(ts >= 0.25)),
                "frac_target_score_at_best_ge_0.1": float(np.mean(ts >= 0.1)),
                "target_score_among_iou_ge_0.5_median": float(np.median(ts05)) if len(ts05) else None,
                "target_score_among_iou_ge_0.5_max": float(ts05.max()) if len(ts05) else None,
                "target_score_among_iou_ge_0.5_mean": float(ts05.mean()) if len(ts05) else None,
                "frac_target_score_among_iou_ge_0.5_ge_0.1": float(np.mean(ts05 >= 0.1)) if len(ts05) else None,
                "frac_target_score_among_iou_ge_0.5_ge_0.25": float(np.mean(ts05 >= 0.25)) if len(ts05) else None,
                "frac_target_score_among_iou_ge_0.5_ge_0.25_over_all_gt": float(np.mean(np.nan_to_num(ts05_all, nan=-1.0) >= 0.25)) if len(ts05_all) else None,
                "frac_target_score_among_iou_ge_0.5_ge_0.5": float(np.mean(ts05 >= 0.5)) if len(ts05) else None,
                "best_level_counts": {k: lv.count(k) for k in ("P3", "P4", "P5")},
            }
            # per-IoU threshold target score stats
            for tau in IOU_TAUS:
                arr = np.array([r.get(f"target_score_among_iou_ge_{tau}", float("nan")) for r in rs], dtype=np.float64)
                arrf = arr[np.isfinite(arr)]
                if len(arrf):
                    d[f"target_score_among_iou_ge_{tau}_median"] = float(np.median(arrf))
                    d[f"target_score_among_iou_ge_{tau}_max"] = float(arrf.max())
                    d[f"frac_target_score_among_iou_ge_{tau}_ge_0.25"] = float(np.mean(arrf >= 0.25))
                    d[f"frac_target_score_among_iou_ge_{tau}_ge_0.25_over_all_gt"] = float(np.mean(np.nan_to_num(arr, nan=-1.0) >= 0.25))
                else:
                    d[f"target_score_among_iou_ge_{tau}_median"] = None
                    d[f"target_score_among_iou_ge_{tau}_max"] = None
                    d[f"frac_target_score_among_iou_ge_{tau}_ge_0.25"] = None
                    d[f"frac_target_score_among_iou_ge_{tau}_ge_0.25_over_all_gt"] = 0.0
            # joint success curves (over all GT and conditional on raw IoU>=tau)
            d["joint_success_over_all_gt"] = {}
            d["joint_success_given_raw_iou_ge_tau"] = {}
            for tau in IOU_TAUS:
                cand = [r for r in rs if r.get(f"n_anchors_iou_ge_{str(tau)}", 0) > 0]
                for conf in CONF_TAUS:
                    d["joint_success_over_all_gt"][f"tau{tau}_conf{conf}"] = float(np.mean([r[f"joint_tau{tau}_conf{conf}"] for r in rs]))
                    d["joint_success_given_raw_iou_ge_tau"][f"tau{tau}_conf{conf}"] = float(np.mean([r[f"joint_tau{tau}_conf{conf}"] for r in cand])) if cand else None
            # ranks / predicted class accuracy among candidate GT
            ranks = [r.get("target_rank_at_best_iou") for r in rs if r.get("target_rank_at_best_iou") is not None]
            if ranks:
                d["frac_target_rank1_at_best_iou"] = float(np.mean([x == 1 for x in ranks]))
                d["target_rank_at_best_iou_counts"] = {str(k): ranks.count(k) for k in sorted(set(ranks))}
            r05 = [r.get("target_rank_at_05") for r in rs if r.get("target_rank_at_05") is not None]
            if r05:
                d["frac_target_rank1_at_05"] = float(np.mean([x == 1 for x in r05]))
            pcorr = [r.get("predcls_at_05_correct") for r in rs if r.get("predcls_at_05_correct") is not None]
            if pcorr:
                d["frac_predcls_at_05_correct_among_candidates"] = float(np.mean(pcorr))
            bcorr = [r.get("predcls_at_best_correct") for r in rs if r.get("predcls_at_best_correct") is not None]
            if bcorr:
                d["frac_predcls_at_best_correct"] = float(np.mean(bcorr))
            # photometric descriptors and strata
            for var in ("gt_area", "fg_luma", "bg_luma", "fg_bg_luma_diff", "fg_bg_colour_contrast", "fg_saturation_proxy", "bg_saturation_proxy"):
                vals = np.array([r[var] for r in rs if var in r and np.isfinite(r[var])], dtype=np.float64)
                if len(vals):
                    d[f"{var}_median"] = float(np.median(vals))
            d["strata"] = {var: _strata(rs, var) for var in ("gt_area", "fg_luma", "bg_luma", "fg_bg_luma_diff", "fg_bg_colour_contrast")}
            out[sp][c] = d
    return out


def load_run(run_dir, condition, splits, R_override=0, device=None, workers=4, model_name=None, save_records=True,
             dataset=None, manifest_csv=None, split_csv=None, dataset_root=None, annotation_jsonl=None, classes=None):
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck_path = os.path.join(run_dir, "best.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    dataset = dataset or ck_args.get("dataset", "antmoving")
    if dataset == "tirod":
        manifest_csv = manifest_csv or os.path.join(ROOT, "deliverables", "tirod_manifest.csv")
        split_csv = split_csv or os.path.join(ROOT, "deliverables", "tirod_split.csv")
        dataset_root = dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "TiROD"))
        annotation_jsonl = annotation_jsonl or os.path.join(ROOT, "deliverables", "tirod_annotations.jsonl")
        classes = list(classes) if classes is not None else list(TIROD_CLASSES)
        annotation_loader = TirodAnnotationLoader(annotation_jsonl)
    else:
        manifest_csv = manifest_csv or os.path.join(ROOT, "deliverables", "data_manifest.csv")
        split_csv = split_csv or os.path.join(ROOT, "deliverables", "split_candidate.csv")
        dataset_root = dataset_root or ROOT_DATA
        classes = list(classes) if classes is not None else list(CLASSES)
        annotation_loader = None
    cond = condition or ck_args.get("condition", "rgb_full")
    import train_pilot as _TP
    _old_classes = _TP.CLASSES
    try:
        _TP.CLASSES = list(classes)
        model = build_model(len(classes), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    finally:
        _TP.CLASSES = _old_classes
    model.load_state_dict(ck["model"])
    R = int(R_override or ck_args.get("imgsz", 160))
    recs = []
    for sp in splits:
        rows = D.load_split_manifest(manifest_csv, split_csv, split_value=sp)
        recs.extend(run(model, rows, sp, cond, R, device, workers=workers, model_name=model_name or run_dir,
                        classes=classes, dataset_root=dataset_root, annotation_loader=annotation_loader))
    return {"run": run_dir, "condition": cond, "R": R, "dataset": dataset, "classes": classes,
            "checkpoint": os.path.join(run_dir, "best.pt"),
            "definition": "raw pre-NMS/pre-confidence-filter detection head output; boxes cx,cy,w,h in R-frame pixels; anchors P3=0:(R/8)^2,P4,P5",
            "summary": summarize(recs, classes=classes), "records": recs if save_records else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--splits", default="venue_exploratory,val")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--R", type=int, default=0, help="0=infer from config/preds default 160")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_records", action="store_true", help="do not embed per-GT records in output JSON")
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod"])
    ap.add_argument("--manifest_csv", default=None)
    ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None)
    ap.add_argument("--annotation_jsonl", default=None)
    args = ap.parse_args()
    splits = [s for s in args.splits.split(",") if s]
    res = load_run(os.path.join(ROOT, args.run) if not os.path.isabs(args.run) else args.run, args.condition, splits,
                   R_override=args.R, workers=args.workers, save_records=not args.no_records,
                   dataset=args.dataset, manifest_csv=args.manifest_csv, split_csv=args.split_csv,
                   dataset_root=args.dataset_root, annotation_jsonl=args.annotation_jsonl)
    res["seed"] = args.seed
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"prenms_{res['condition']}_{args.run.replace('/','_')}.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(res, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
