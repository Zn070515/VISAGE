# -*- coding: utf-8 -*-
"""Paired group-level bootstrap for two saved prediction files on the same evaluation subset.

Resamples whole group_id groups with replacement (duplicating images as new ids), recomputes full
COCO AP for both prediction sets on the same resample, and reports paired difference CI.
"""
import os, sys, json, argparse, collections
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV, external as X
import p0_diagnostics as P0D
import bn_recalibration as BN
from train_pilot import ground_truth_for, TirodAnnotationLoader

_G = {}


def _init(groups_list, gt_by_id, preds_a, preds_b, classes, R=160):
    _G["groups_list"] = groups_list; _G["gt_by_id"] = gt_by_id
    _G["preds_a"] = preds_a; _G["preds_b"] = preds_b; _G["classes"] = classes; _G["R"] = int(R)


def _run(seed):
    rng = np.random.default_rng(seed)
    gl = _G["groups_list"]; gt_by_id = _G["gt_by_id"]; pa = _G["preds_a"]; pb = _G["preds_b"]; classes = _G["classes"]
    chosen = rng.choice(len(gl), size=len(gl), replace=True)
    imgs, gts, dta, dtb = [], [], [], []
    new_id = 0
    for gi in chosen:
        for orig in gl[gi]:
            new_id += 1
            imgs.append({"image_id": new_id, "width": _G.get("R", 160), "height": _G.get("R", 160)})
            for (cn, bb, diff) in gt_by_id[orig]["objects"]:
                gts.append({"image_id": new_id, "class_name": cn, "bbox_xyxy": bb, "difficult": diff})
            for p in pa.get(orig, []):
                dta.append({"image_id": new_id, "class_name": p["class_name"], "bbox_xyxy": p["bbox_xyxy"], "score": p["score"]})
            for p in pb.get(orig, []):
                dtb.append({"image_id": new_id, "class_name": p["class_name"], "bbox_xyxy": p["bbox_xyxy"], "score": p["score"]})
    ma = EV.evaluate_coco(imgs, gts, dta, max_dets=300, difficult_ignore=False, classes=classes)
    mb = EV.evaluate_coco(imgs, gts, dtb, max_dets=300, difficult_ignore=False, classes=classes)
    return {"a": ma["AP50_95_macro"], "b": mb["AP50_95_macro"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_a", required=True)
    ap.add_argument("--pred_b", required=True)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--classes_json", default=None, help="optional JSON list of class names")
    ap.add_argument("--seed_split", type=int, default=20261218, help="group-split seed used by bn_recalibration")
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--dataset", default="antmoving", choices=["antmoving", "tirod"])
    ap.add_argument("--manifest_csv", default=None); ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None); ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--R", type=int, default=0, help="image size; 0 = read R from pred_a header")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.dataset == "tirod":
        manifest_csv = args.manifest_csv or os.path.join(ROOT, "deliverables/tirod_manifest.csv")
        split_csv = args.split_csv or os.path.join(ROOT, "deliverables/tirod_split.csv")
        dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "TiROD"))
        annotation_jsonl = args.annotation_jsonl or os.path.join(ROOT, "deliverables/tirod_annotations.jsonl")
        classes = list(X.TIROD_CLASSES); annotation_loader = TirodAnnotationLoader(annotation_jsonl)
    else:
        manifest_csv = args.manifest_csv or os.path.join(ROOT, "deliverables/data_manifest.csv")
        split_csv = args.split_csv or os.path.join(ROOT, "deliverables/split_candidate.csv")
        dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))
        classes = list(D.CLASSES); annotation_loader = None
    if args.classes_json:
        classes = json.load(open(args.classes_json, encoding="utf-8"))
    pja_full = json.load(open(args.pred_a, encoding="utf-8"))
    pjb_full = json.load(open(args.pred_b, encoding="utf-8"))
    pja = pja_full["predictions"]; pjb = pjb_full["predictions"]
    R = int(args.R or pja_full.get("R", 160))
    # Reconstruct the same group-disjoint evaluation subset used by bn_recalibration (eval rows may contain
    # images with zero detections, so the prediction files' image_id sets are not a reliable row universe).
    all_rows = D.load_split_manifest(manifest_csv, split_csv, split_value=args.split)
    _cal, rows, _cg, _eg = BN.split_groups(all_rows, split_csv, seed=args.seed_split, calib_frac=args.calib_frac)
    row_ids = {r["image_id"] for r in rows}
    extra_a = {p["image_id"] for p in pja} - row_ids
    extra_b = {p["image_id"] for p in pjb} - row_ids
    if extra_a or extra_b:
        raise SystemExit(f"predictions contain image_ids outside the evaluation subset: a={sorted(extra_a)[:3]} b={sorted(extra_b)[:3]}")
    sc = pd.read_csv(split_csv)[["image_id", "group_id"]].set_index("image_id")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[sc.loc[r["image_id"], "group_id"]].append(r["image_id"])
    gids = sorted(groups.keys())
    _imgs_gt, _gts_flat = ground_truth_for(rows, "rgb_full", dataset_root, R=R, classes=classes, annotation_loader=annotation_loader)
    gt_by_id = {}
    for g in _gts_flat:
        gt_by_id.setdefault(g["image_id"], {"image_id": g["image_id"], "objects": []})["objects"].append((g["class_name"], g["bbox_xyxy"], g["difficult"]))
    for r in rows:
        gt_by_id.setdefault(r["image_id"], {"image_id": r["image_id"], "objects": []})
    gt_images = list(gt_by_id.values())
    pa = collections.defaultdict(list); pb = collections.defaultdict(list)
    for p in pja:
        if p["image_id"] in gt_by_id: pa[p["image_id"]].append(p)
    for p in pjb:
        if p["image_id"] in gt_by_id: pb[p["image_id"]].append(p)
    groups_list = [groups[g] for g in gids]
    rep_seeds = [args.seed * 1000003 + b for b in range(args.reps)]
    reps = []
    if args.workers <= 1:
        _init(groups_list, gt_by_id, pa, pb, classes, R=R)
        for b, sd in enumerate(rep_seeds):
            reps.append(_run(sd))
            if (b + 1) % 50 == 0: print("rep", b + 1, flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(groups_list, gt_by_id, pa, pb, classes, R)) as ex:
            for b, r in enumerate(ex.map(_run, rep_seeds, chunksize=1)):
                reps.append(r)
                if (b + 1) % 50 == 0: print("rep", b + 1, flush=True)
    # point estimates on original subset
    imgs0 = [{"image_id": r["image_id"], "width": R, "height": R} for r in rows]
    gts0 = [{"image_id": im["image_id"], "class_name": cn, "bbox_xyxy": bb, "difficult": d} for im in gt_images for (cn, bb, d) in im["objects"]]
    dta0 = [p for im in gt_images for p in pa.get(im["image_id"], [])]
    dtb0 = [p for im in gt_images for p in pb.get(im["image_id"], [])]
    ma0 = EV.evaluate_coco(imgs0, gts0, dta0, max_dets=300, difficult_ignore=False, classes=classes)
    mb0 = EV.evaluate_coco(imgs0, gts0, dtb0, max_dets=300, difficult_ignore=False, classes=classes)
    A = np.array([r["a"] for r in reps]); B = np.array([r["b"] for r in reps]); Dd = B - A
    out = {"split": args.split, "dataset": args.dataset, "R": R, "reps": args.reps, "n_groups": len(gids), "n_images": len(rows),
           "pred_a": args.pred_a, "pred_b": args.pred_b,
           "point_a": ma0["AP50_95_macro"], "point_b": mb0["AP50_95_macro"],
           "bootstrap_a": {"mean": float(A.mean()), "ci95": [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))]},
           "bootstrap_b": {"mean": float(B.mean()), "ci95": [float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))]},
           "paired_b_minus_a": {"point_pp": float((mb0["AP50_95_macro"] - ma0["AP50_95_macro"]) * 100),
                                "mean_pp": float(Dd.mean() * 100), "sd_pp": float(Dd.std(ddof=1) * 100),
                                "ci95_pp": [float(np.percentile(Dd, 2.5) * 100), float(np.percentile(Dd, 97.5) * 100)]},
           "replicates": reps}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "replicates"}, indent=2))


if __name__ == "__main__":
    main()
