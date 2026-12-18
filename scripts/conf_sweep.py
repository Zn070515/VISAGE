# -*- coding: utf-8 -*-
"""Post-NMS confidence-threshold sweep on saved prediction files (diagnostic).

For each threshold, filters saved detections by score >= threshold and recomputes AP50:95 macro
and per-class AP with the independent evaluator. Shows how much of each class's AP is lost when
raising the confidence threshold beyond the 0.001 used for prediction export.
"""
import os, sys, json, argparse, csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV, sampling as S, external as X


def build_gt(split, dataset="antmoving", R=160, manifest_csv=None, split_csv=None, annotation_jsonl=None, classes=None, keep_ids=None):
    if dataset == "tirod":
        manifest_csv = manifest_csv or os.path.join(ROOT, "deliverables/tirod_manifest.csv")
        split_csv = split_csv or os.path.join(ROOT, "deliverables/tirod_split.csv")
        annotation_jsonl = annotation_jsonl or os.path.join(ROOT, "deliverables/tirod_annotations.jsonl")
        classes = list(classes) if classes is not None else list(X.TIROD_CLASSES)
        annmap = {}
        for line in open(annotation_jsonl, encoding="utf-8"):
            if line.strip():
                o = json.loads(line); annmap[o["image_id"]] = o
        rows = D.load_split_manifest(manifest_csv, split_csv, split_value=split)
        if keep_ids is not None:
            rows = [r for r in rows if r["image_id"] in keep_ids]
        imgs, gts = [], []
        for r in rows:
            imgs.append({"image_id": r["image_id"], "width": R, "height": R})
            W, H = int(float(r["width"])), int(float(r["height"])); geom = S.letterbox_geometry(W, H, R)
            for ob in annmap[r["image_id"]]["objects"]:
                b = S.boxes_to_letterbox(np.array([ob["bbox_xyxy"]], dtype=np.float64), geom)[0].tolist()
                gts.append({"image_id": r["image_id"], "class_name": ob["class_name"], "bbox_xyxy": b, "difficult": int(ob.get("difficult", 0))})
        return imgs, gts, classes
    manifest_csv = manifest_csv or os.path.join(ROOT, "deliverables/data_manifest.csv")
    split_csv = split_csv or os.path.join(ROOT, "deliverables/split_candidate.csv")
    classes = list(classes) if classes is not None else list(D.CLASSES)
    rows = D.load_split_manifest(manifest_csv, split_csv, split_value=split)
    if keep_ids is not None:
        rows = [r for r in rows if r["image_id"] in keep_ids]
    imgs, gts = [], []
    for r in rows:
        imgs.append({"image_id": r["image_id"], "width": R, "height": R})
        W, H = int(float(r["width"])), int(float(r["height"])); geom = S.letterbox_geometry(W, H, R)
        xml = os.path.join(os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean")),
                           os.path.splitext(r["relative_image_path"])[0] + ".xml")
        for (cid, x1, y1, x2, y2, diff) in D.parse_voc_objects(xml, W, H, classes=classes):
            b = S.boxes_to_letterbox(np.array([[x1, y1, x2, y2]], dtype=np.float64), geom)[0].tolist()
            gts.append({"image_id": r["image_id"], "class_name": classes[cid], "bbox_xyxy": b, "difficult": diff})
    return imgs, gts, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", action="append", required=True, help="label=path pairs (repeatable)")
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--dataset", default="antmoving", choices=["antmoving", "tirod"])
    ap.add_argument("--thresholds", default="0.001,0.005,0.01,0.05,0.1,0.25,0.5")
    ap.add_argument("--subset_from_bn_split", action="store_true", help="restrict GT/images to the group-disjoint eval subset used by bn_recalibration (seed/calib_frac)")
    ap.add_argument("--seed_split", type=int, default=20261218)
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--manifest_csv", default=None); ap.add_argument("--split_csv", default=None)
    ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    thr = [float(x) for x in args.thresholds.split(",")]
    keep_ids = None
    if args.subset_from_bn_split:
        import bn_recalibration as BN
        if args.dataset == "tirod":
            mc = args.manifest_csv or os.path.join(ROOT, "deliverables/tirod_manifest.csv")
            sc = args.split_csv or os.path.join(ROOT, "deliverables/tirod_split.csv")
        else:
            mc = args.manifest_csv or os.path.join(ROOT, "deliverables/data_manifest.csv")
            sc = args.split_csv or os.path.join(ROOT, "deliverables/split_candidate.csv")
        rows_all = D.load_split_manifest(mc, sc, split_value=args.split)
        _cal, ev_rows, _, _ = BN.split_groups(rows_all, sc, seed=args.seed_split, calib_frac=args.calib_frac)
        keep_ids = {r["image_id"] for r in ev_rows}
    out = {"split": args.split, "dataset": args.dataset, "thresholds": thr, "files": {}}
    for spec in args.preds:
        label, path = spec.split("=", 1)
        pj = json.load(open(path, encoding="utf-8"))
        preds = pj["predictions"]
        R = int(pj.get("R", 160))
        imgs, gts, classes = build_gt(args.split, args.dataset, R=R, manifest_csv=args.manifest_csv, split_csv=args.split_csv,
                                      annotation_jsonl=args.annotation_jsonl, keep_ids=keep_ids)
        row_ids = {im["image_id"] for im in imgs}
        extra_ids = {p["image_id"] for p in preds} - row_ids
        if extra_ids:
            raise SystemExit(f"predictions contain image_ids outside evaluation rows (R={R}, subset={args.subset_from_bn_split}): {sorted(extra_ids)[:3]}")
        res = {}
        for t in thr:
            dts = [p for p in preds if float(p["score"]) >= t]
            m = EV.evaluate_coco(imgs, gts, dts, max_dets=300, difficult_ignore=False, classes=classes)
            res[str(t)] = {"R": R, "n_dt": len(dts), "AP50_95_macro": m["AP50_95_macro"], "AP50_macro": m["AP50_macro"],
                           "per_class_AP50_95": {c: m["per_class"][c]["AP50_95"] for c in classes}}
            print(label, t, "n_dt", len(dts), "AP", round(m["AP50_95_macro"] * 100, 2), flush=True)
        out["files"][label] = res
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
