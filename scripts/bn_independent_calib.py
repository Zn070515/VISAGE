# -*- coding: utf-8 -*-
"""Independent (target-image-free) BN calibration using synthetically degraded in-domain val images.

Calibration images are drawn from a group-disjoint half of the `val` split (never from venue) and
transformed with controlled photometric degradations approximating the venue appearance change.
Exact running mean/variance are estimated for selected BN layers and evaluated on a fixed
group-disjoint venue evaluation subset plus held-out val groups / id_test.

Note: the synthetic calibration images come from the model-selection split `val` (labels are
never used); describe this as source-domain val-derived synthetic calibration, not as a split
fully independent of checkpoint selection. When --calib_size > 0, rows are drawn uniformly
with the same seeded selector as bn_ablation.py (not a group-sorted prefix).
"""
import os, sys, json, argparse, hashlib
import numpy as np
import cv2
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, sampling as S, external as X
from train_pilot import build_model, CLASSES, TirodAnnotationLoader
import bn_recalibration as BN
import bn_ablation as AB
import controlled_degradation as CD

ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))

SOURCES = {
    "raw_val": lambda b: b,
    "brightness045_val": CD.make_bright(0.45),
    "brightness050_val": CD.make_bright(0.50),
    "brightness055_val": CD.make_bright(0.55),
    "brightness060_val": CD.make_bright(0.60),
    "brightness065_val": CD.make_bright(0.65),
    "brightness070_val": CD.make_bright(0.70),
    "brightness080_val": CD.make_bright(0.80),
    "combined_venuelike_val": CD.combined,
}


def build_calib_tensors(rows, mode, R, dataset_root=None):
    fn = SOURCES[mode]
    root = dataset_root or ROOT_DATA
    xs = []
    for r in rows:
        bgr = cv2.imread(os.path.join(root, r["relative_image_path"]), cv2.IMREAD_COLOR)
        bgr = fn(bgr)
        t = S.sample_condition(bgr, "rgb_full", R)
        xs.append(torch.from_numpy(np.ascontiguousarray(t / np.float32(255.0))))
    return torch.stack(xs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--calib_size", type=int, default=0, help="limit calibration images (0=all selected)")
    ap.add_argument("--sources", default="raw_val,brightness055_val,combined_venuelike_val")
    ap.add_argument("--methods", default="baseline,early_exact,model0_exact,model1_exact")
    ap.add_argument("--extra_eval_splits", default="id_test")
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod"])
    ap.add_argument("--manifest_csv", default=None); ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None); ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--eval_full_split", action="store_true", help="evaluate the full requested split (valid when calibration comes from a disjoint split such as val)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 160))
    cond = args.condition or ck_args.get("condition", "rgb_full")
    dataset = args.dataset or ck_args.get("dataset", "antmoving")
    if dataset == "tirod":
        manifest_csv = args.manifest_csv or os.path.join(ROOT, "deliverables/tirod_manifest.csv")
        split_csv = args.split_csv or os.path.join(ROOT, "deliverables/tirod_split.csv")
        dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "TiROD"))
        annotation_jsonl = args.annotation_jsonl or os.path.join(ROOT, "deliverables/tirod_annotations.jsonl")
        ds_classes = list(X.TIROD_CLASSES); annotation_loader = TirodAnnotationLoader(annotation_jsonl)
    else:
        manifest_csv = args.manifest_csv or os.path.join(ROOT, "deliverables/data_manifest.csv")
        split_csv = args.split_csv or os.path.join(ROOT, "deliverables/split_candidate.csv")
        dataset_root = args.dataset_root or ROOT_DATA
        ds_classes = list(CLASSES); annotation_loader = None
    assert cond == "rgb_full", "independent calibration script currently uses rgb_full sampling"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    venue_rows = D.load_split_manifest(manifest_csv, split_csv, split_value=args.split)
    if args.eval_full_split:
        ev = venue_rows
        _vcal, _vev, _vg1, _vg2 = BN.split_groups(venue_rows, split_csv, seed=args.seed, calib_frac=args.calib_frac)
    else:
        _vc, ev, _, _ = BN.split_groups(venue_rows, split_csv, seed=args.seed, calib_frac=args.calib_frac)
    val_rows = D.load_split_manifest(manifest_csv, split_csv, split_value="val")
    val_cal_pool, val_ev_heldout, _, _ = BN.split_groups(val_rows, split_csv, seed=args.seed, calib_frac=args.calib_frac)
    model = build_model(len(ds_classes), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    bns = BN.bn_layers(model)
    layer_names = {
        "early_exact": [n for n, _ in bns if BN.is_early(n)],
        "model0_exact": [n for n, _ in bns if n.startswith("model.0.")],
        "model1_exact": [n for n, _ in bns if n.startswith("model.1.")],
        "model2_cv1_exact": ["model.2.cv1.bn"],
        "model2_cv2_exact": ["model.2.cv2.bn"],
        "model3_exact": ["model.3.bn"],
        "all_exact": [n for n, _ in bns],
    }
    extra_splits = [x.strip() for x in args.extra_eval_splits.split(",") if x.strip()]
    extra_rows = {}
    for sp in extra_splits:
        if sp == "val":
            extra_rows[sp] = val_ev_heldout
        else:
            extra_rows[sp] = D.load_split_manifest(manifest_csv, split_csv, split_value=sp)
    out = {"run": args.run, "condition": cond, "dataset": dataset, "R": R, "split": args.split, "n_eval_venue": len(ev),
           "n_val_cal_pool": len(val_cal_pool), "n_val_ev_heldout": len(val_ev_heldout),
           "extra_eval_splits": extra_splits, "sources": {}}
    # baseline evaluated once
    model.load_state_dict(base_state)
    mb = BN.eval_rows(model, ev, cond, R, device, args.split, args.seed, dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
    base_entry = {"AP50_95_macro": mb["AP50_95_macro"], "per_class_AP50_95": {c: mb["per_class"][c]["AP50_95"] for c in ds_classes}}
    if extra_splits:
        base_entry["extra_evaluations"] = {}
        for sp in extra_splits:
            me = BN.eval_rows(model, extra_rows[sp], cond, R, device, sp, args.seed, dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
            base_entry["extra_evaluations"][sp] = {"AP50_95_macro": me["AP50_95_macro"],
                                                   "per_class_AP50_95": {c: me["per_class"][c]["AP50_95"] for c in ds_classes}}
    out["baseline"] = base_entry
    print("baseline venue", round(mb["AP50_95_macro"], 4), flush=True)
    def _hash_ids(rows):
        return hashlib.sha256("\n".join(sorted(str(r["image_id"]) for r in rows)).encode()).hexdigest()
    out["venue_eval_image_ids_sha256"] = _hash_ids(ev)
    out["extra_eval_image_ids_sha256"] = {sp: _hash_ids(rs) for sp, rs in extra_rows.items()}
    for src in [x.strip() for x in args.sources.split(",") if x.strip()]:
        if args.calib_size and args.calib_size < len(val_cal_pool):
            cal_rows, _ = AB.select_calib_rows(val_cal_pool, args.calib_size, seed=args.seed)
        else:
            cal_rows = val_cal_pool
        x_cal = build_calib_tensors(cal_rows, src, R, dataset_root=dataset_root)
        out["sources"][src] = {"n_calib": len(cal_rows), "calib_image_ids_sha256": _hash_ids(cal_rows), "methods": {}}
        for meth in [x.strip() for x in args.methods.split(",") if x.strip()]:
            if meth == "baseline":
                out["sources"][src]["methods"][meth] = base_entry
                continue
            if meth not in layer_names:
                raise ValueError(f"unknown method {meth}")
            model.load_state_dict(base_state)
            n_changed = AB.recalibrate_exact(model, x_cal, device, layer_names[meth], mode="mean_var")
            mx = BN.eval_rows(model, ev, cond, R, device, args.split, args.seed, dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
            entry = {"n_bn_recalibrated": n_changed, "AP50_95_macro": mx["AP50_95_macro"],
                     "per_class_AP50_95": {c: mx["per_class"][c]["AP50_95"] for c in ds_classes}}
            if extra_splits:
                entry["extra_evaluations"] = {}
                for sp in extra_splits:
                    me = BN.eval_rows(model, extra_rows[sp], cond, R, device, sp, args.seed, dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
                    entry["extra_evaluations"][sp] = {"AP50_95_macro": me["AP50_95_macro"],
                                                       "per_class_AP50_95": {c: me["per_class"][c]["AP50_95"] for c in ds_classes}}
            out["sources"][src]["methods"][meth] = entry
            _white = mx["per_class"].get("bear_white", {}).get("AP50_95") if "bear_white" in mx["per_class"] else None
            print(src, meth, "n_bn", n_changed, "venue", round(mx["AP50_95_macro"], 4),
                  "white", None if _white is None else round(_white, 4),
                  {sp: round(entry["extra_evaluations"][sp]["AP50_95_macro"], 4) for sp in extra_splits} if extra_splits else "",
                  flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
