# -*- coding: utf-8 -*-
"""Interpolation between source and target-domain BN running statistics (diagnostic / TTN-like baseline).

Computes exact target-domain moments for selected BN layers (sequential, using updated earlier
layers), then evaluates convex combinations:
  mean(alpha) = (1-alpha)*source_mean + alpha*target_mean
  var(alpha)  = (1-alpha)*source_var  + alpha*target_var
for alpha in [0, 1], on group-disjoint venue eval subset and optional full ID splits.
"""
import os, sys, json, argparse, hashlib
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, external as X
from train_pilot import build_model, CLASSES, TirodAnnotationLoader
import bn_recalibration as BN
import bn_ablation as AB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--calib_size", type=int, default=0, help="0 = all group-disjoint calibration rows")
    ap.add_argument("--layers", default="early", help="early | model0 | model1 | all_exact")
    ap.add_argument("--alphas", default="0,0.1,0.25,0.5,0.75,0.9,1.0")
    ap.add_argument("--extra_eval_splits", default="")
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod"])
    ap.add_argument("--manifest_csv", default=None); ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None); ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--save_preds_dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    ck_path = os.path.join(run_dir, "best.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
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
    cal_all, ev, _, _ = BN.split_groups(rows, split_csv, seed=args.seed, calib_frac=args.calib_frac)
    if args.calib_size and args.calib_size < len(cal_all):
        cal, _ = AB.select_calib_rows(cal_all, args.calib_size, seed=args.seed)
    else:
        cal = cal_all
    x_cal = AB.collect_tensors(cal, cond, R, dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
    model = build_model(len(ds_classes), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    bns = BN.bn_layers(model)
    if args.layers == "early":
        names = [n for n, _ in bns if BN.is_early(n)]
    elif args.layers == "all_exact":
        names = [n for n, _ in bns]
    elif args.layers == "model2_cv1":
        names = ["model.2.cv1.bn"]
    elif args.layers == "model2_cv2":
        names = ["model.2.cv2.bn"]
    elif args.layers.startswith("bn:"):
        names = [args.layers[3:]]
    elif args.layers.startswith("model") and args.layers[len("model"):].isdigit():
        k = int(args.layers[len("model"):])
        names = [n for n, _ in bns if n.startswith(f"model.{k}.")]
    else:
        raise ValueError(args.layers)
    # compute sequential target moments (applying them as we go so downstream layers see target-normalized features)
    model.load_state_dict(base_state)
    target_stats = {}
    for ln in names:
        mean, var = AB.exact_stats_for_layer(model, x_cal, device, ln, batch_size=64)
        mod = model.get_submodule(ln)
        target_stats[ln] = {"mean": mean.cpu(), "var": var.cpu()}
        with torch.no_grad():
            mod.running_mean.copy_(mean.to(mod.running_mean.device))
            mod.running_var.copy_(var.to(mod.running_var.device))
    src_stats = {ln: {"mean": base_state[ln + ".running_mean"].detach().cpu().clone(),
                      "var": base_state[ln + ".running_var"].detach().cpu().clone()} for ln in names}
    extra_splits = [x.strip() for x in args.extra_eval_splits.split(",") if x.strip()]
    extra_rows = {sp: D.load_split_manifest(manifest_csv, split_csv, split_value=sp) for sp in extra_splits}
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    import hashlib as _hl
    out = {"run": args.run, "condition": cond, "dataset": dataset, "R": R, "split": args.split, "layers": args.layers, "layer_names": names,
           "n_calib": len(cal), "n_eval": len(ev), "alphas": alphas,
           "checkpoint_sha256": _hl.sha256(open(ck_path, "rb").read()).hexdigest(),
           "calib_image_ids_sha256": _hl.sha256("\n".join(sorted(str(r["image_id"]) for r in cal)).encode()).hexdigest(),
           "eval_image_ids_sha256": _hl.sha256("\n".join(sorted(str(r["image_id"]) for r in ev)).encode()).hexdigest(),
           "results": {}}
    for a in alphas:
        model.load_state_dict(base_state)
        with torch.no_grad():
            for ln in names:
                mod = model.get_submodule(ln)
                sm, sv = src_stats[ln]["mean"], src_stats[ln]["var"]
                tm, tv = target_stats[ln]["mean"], target_stats[ln]["var"]
                mod.running_mean.copy_(((1 - a) * sm + a * tm).to(mod.running_mean.device))
                mod.running_var.copy_(((1 - a) * sv + a * tv).to(mod.running_var.device))
        spred = None
        if args.save_preds_dir:
            os.makedirs(args.save_preds_dir, exist_ok=True)
            spred = os.path.join(args.save_preds_dir, f"preds_alpha{a}_{args.split}.json")
        mx = BN.eval_rows(model, ev, cond, R, device, args.split, args.seed, save_preds=spred, ckpt_path=ck_path,
                          dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
        entry = {"AP50_95_macro": mx["AP50_95_macro"], "AP50_macro": mx["AP50_macro"],
                 "per_class_AP50_95": {c: mx["per_class"][c]["AP50_95"] for c in ds_classes}}
        if extra_splits:
            entry["extra_evaluations"] = {}
            for sp in extra_splits:
                exm = BN.eval_rows(model, extra_rows[sp], cond, R, device, sp, args.seed,
                                   dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
                entry["extra_evaluations"][sp] = {"AP50_95_macro": exm["AP50_95_macro"],
                                                   "per_class_AP50_95": {c: exm["per_class"][c]["AP50_95"] for c in ds_classes}}
        out["results"][str(a)] = entry
        _white = mx["per_class"].get("bear_white", {}).get("AP50_95") if "bear_white" in mx["per_class"] else None
        print("alpha", a, "venue", round(mx["AP50_95_macro"], 4), "white", None if _white is None else round(_white, 4),
              "extra", {sp: round(entry["extra_evaluations"][sp]["AP50_95_macro"], 4) for sp in extra_splits} if extra_splits else None, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
