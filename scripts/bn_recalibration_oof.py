# -*- coding: utf-8 -*-
"""K-fold group-disjoint out-of-fold BN recalibration estimate (dataset-agnostic).

Each group_id is assigned to one fold; for evaluating fold k, BN running stats are estimated on
the unlabeled images of the other folds only. Predictions on all folds are pooled and scored once
over the full split with the independent evaluator, so every evaluated image is scored by stats
calibrated only on other groups.
"""
import os, sys, json, argparse, tempfile
import numpy as np
import torch
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV, external as X
from train_pilot import build_model, ground_truth_for, predict_and_eval, build_eval_pack, CLASSES, TirodAnnotationLoader
import bn_recalibration as BN
import bn_ablation as AB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--variant", default=None, help="legacy alias for --method (early/all/late)")
    ap.add_argument("--method", default="early", help="baseline | early_batch | all_batch | late_batch | early_exact | model0_exact | model1_exact | all_exact")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod"])
    ap.add_argument("--manifest_csv", default=None); ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None); ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    method = args.method if args.method else "early"
    if args.variant:
        method = {"early": "early_batch", "all": "all_batch", "late": "late_batch"}.get(args.variant, args.variant)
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
        dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))
        ds_classes = list(CLASSES); annotation_loader = None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = D.load_split_manifest(manifest_csv, split_csv, split_value=args.split)
    sc = pd.read_csv(split_csv)[["image_id", "group_id"]].set_index("image_id")
    groups = {}
    for r in rows:
        groups.setdefault(sc.loc[r["image_id"], "group_id"], []).append(r)
    gids = sorted(groups.keys())
    if len(gids) < args.folds:
        raise SystemExit(f"only {len(gids)} groups for {args.folds} folds")
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(gids))
    fold_of_gid = {gids[i]: int(k) % args.folds for k, i in enumerate(perm)}
    import train_pilot as _TP
    _old_classes = _TP.CLASSES
    try:
        _TP.CLASSES = list(ds_classes)
        model = build_model(len(ds_classes), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    finally:
        _TP.CLASSES = _old_classes
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    bns = BN.bn_layers(model)
    layer_names = {
        "early_exact": [n for n, _ in bns if BN.is_early(n)],
        "model0_exact": [n for n, _ in bns if n.startswith("model.0.")],
        "model1_exact": [n for n, _ in bns if n.startswith("model.1.")],
        "all_exact": [n for n, _ in bns],
    }
    all_dts = []
    fold_info = []
    for k in range(args.folds):
        ev = [r for g, rs in groups.items() if fold_of_gid[g] == k for r in rs]
        cal = [r for g, rs in groups.items() if fold_of_gid[g] != k for r in rs]
        model.load_state_dict(base_state)
        n_bn = 0
        if method == "baseline":
            pass
        elif method in ("early_batch", "all_batch", "late_batch"):
            var = method.split("_")[0]
            n_bn = BN.recalibrate(model, cal, cond, R, device, variant=var, dataset_root=dataset_root,
                                  classes=ds_classes, annotation_loader=annotation_loader)
        elif method in layer_names:
            x_cal = AB.collect_tensors(cal, cond, R, dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
            n_bn = AB.recalibrate_exact(model, x_cal, device, layer_names[method], mode="mean_var")
        else:
            raise ValueError(method)
        tmp = os.path.join(tempfile.gettempdir(), f"visage_oof_{os.getpid()}_{k}.json")
        pack = build_eval_pack(ev, cond, dataset_root, R=R, batch_size=64, workers=2, classes=ds_classes, annotation_loader=annotation_loader)
        predict_and_eval(model, ev, cond, dataset_root, device, batch_size=64, workers=2,
                         conf=0.001, iou=0.7, max_det=300, difficult_ignore=False, R=R, seed=args.seed, split=args.split,
                         ckpt_path=os.path.join(run_dir, "best.pt"), save_preds=tmp, eval_pack=pack, classes=ds_classes)
        pj = json.load(open(tmp, encoding="utf-8"))
        all_dts.extend(pj["predictions"])
        fold_info.append({"fold": k, "n_eval_images": len(ev), "n_calib_images": len(cal), "n_bn_recalibrated": n_bn,
                          "fold_ap": pj["metrics"]["AP50_95_macro"]})
        os.remove(tmp)
        print("fold", k, "eval", len(ev), "calib", len(cal), "ap", round(pj["metrics"]["AP50_95_macro"], 4), flush=True)
    imgs, gts = ground_truth_for(rows, cond, dataset_root, R=R, classes=ds_classes, annotation_loader=annotation_loader)
    m = EV.evaluate_coco(imgs, gts, all_dts, max_dets=300, difficult_ignore=False, classes=ds_classes)
    out = {"run": args.run, "condition": cond, "dataset": dataset, "split": args.split, "method": method, "R": R,
           "seed": args.seed, "folds": args.folds, "n_groups": len(gids), "n_images": len(rows), "n_dts": len(all_dts),
           "folds_info": fold_info,
           "oof_metrics": {"AP50_95_macro": m["AP50_95_macro"], "AP50_macro": m["AP50_macro"], "AP75_macro": m["AP75_macro"],
                           "per_class_AP50_95": {c: m["per_class"][c]["AP50_95"] for c in ds_classes}}}
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"bn_recalib_oof_{method}_{args.run.replace('/','_')}.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    pc = m["per_class"]
    print("OOF", method, "AP", round(m["AP50_95_macro"] * 100, 2),
          {c: round(pc[c]["AP50_95"] * 100, 2) for c in ds_classes if pc[c]["n_gt"] > 0}, "->", outp)


if __name__ == "__main__":
    main()
