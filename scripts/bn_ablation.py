# -*- coding: utf-8 -*-
"""BN recalibration mechanism ablations (inference-only).

Adds:
- exact streaming activation moments (population mean/variance per channel) with sequential
  layer-by-layer calibration (so later layers see already-updated earlier statistics);
- mean-only / variance-only / mean+variance interventions;
- single top-level layer-group recalibration (model.0 ... model.4);
- calibration sample-size sweep (group-disjoint from fixed evaluation subset).

Dataset-agnostic (AntMoving default / TiROD via --dataset tirod).
"""
import os, sys, json, argparse, hashlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, external as X
from train_pilot import build_model, CLASSES, TirodAnnotationLoader
import bn_recalibration as BN

ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))


def _hash_ids(rows):
    return hashlib.sha256("\n".join(sorted(str(r["image_id"]) for r in rows)).encode()).hexdigest()


def collect_tensors(rows, condition="rgb_full", R=160, dataset_root=None, classes=None, annotation_loader=None):
    ds = D.VisageDataset(rows, dataset_root or ROOT_DATA, condition, train=False, R=R, classes=classes, annotation_loader=annotation_loader)
    xs = []
    for i in range(len(ds)):
        xs.append(ds[i]["img"].unsqueeze(0))
    return torch.cat(xs, 0)  # CPU float tensor (N,3,R,R)


@torch.no_grad()
def exact_stats_for_layer(model, x_cal, device, layer_name, batch_size=64):
    mod = model.get_submodule(layer_name)
    state = {"sum": None, "sumsq": None, "count": 0}
    def hook(m, inp, out):
        x = inp[0].detach().double()
        s = x.sum(dim=(0, 2, 3)).cpu()
        ss = (x * x).sum(dim=(0, 2, 3)).cpu()
        if state["sum"] is None:
            state["sum"] = s; state["sumsq"] = ss
        else:
            state["sum"] += s; state["sumsq"] += ss
        state["count"] += int(x.shape[0] * x.shape[2] * x.shape[3])
    h = mod.register_forward_hook(hook)
    model.eval()
    for i in range(0, x_cal.shape[0], batch_size):
        model(x_cal[i:i + batch_size].to(device))
    h.remove()
    mean = state["sum"] / max(state["count"], 1)
    var = state["sumsq"] / max(state["count"], 1) - mean * mean
    var = torch.clamp(var, min=1e-12)
    return mean.float(), var.float()


@torch.no_grad()
def recalibrate_exact(model, x_cal, device, layer_names, mode="mean_var", batch_size=64):
    """Sequentially update BN running stats for layer_names in execution order.
    mode: mean_var | mean | var."""
    n_changed = 0
    for ln in layer_names:
        mod = model.get_submodule(ln)
        mean, var = exact_stats_for_layer(model, x_cal, device, ln, batch_size=batch_size)
        with torch.no_grad():
            if mode in ("mean_var", "mean"):
                mod.running_mean.copy_(mean.to(mod.running_mean.device))
            if mode in ("mean_var", "var"):
                mod.running_var.copy_(var.to(mod.running_var.device))
        n_changed += 1
    return n_changed


def select_calib_rows(rows, n, seed=20261218):
    """Select n rows deterministically from rows (keeping rows sorted order); used only on the
    group-disjoint calibration subset."""
    if n <= 0 or n >= len(rows):
        return rows, None
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(rows), size=n, replace=False).tolist())
    return [rows[i] for i in idx], idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--methods", default="baseline,early_batch,early_exact_meanvar,early_exact_mean,early_exact_var,layer_model0,layer_model1,layer_model2,layer_model3,layer_model4,all_exact_meanvar")
    ap.add_argument("--calib_sizes", default="0", help="comma list of calibration image counts; 0 = all calib subset rows")
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod"])
    ap.add_argument("--manifest_csv", default=None); ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None); ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--model_yaml", default=None)
    ap.add_argument("--extra_eval_splits", default="", help="comma-separated full splits to evaluate each method on")
    ap.add_argument("--out", default=None)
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
    model_yaml = args.model_yaml or ck_args.get("model_yaml") or "yolo11n.yaml"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = D.load_split_manifest(manifest_csv, split_csv, split_value=args.split)
    cal_all, ev, cal_g, ev_g = BN.split_groups(rows, split_csv, seed=args.seed, calib_frac=args.calib_frac)
    extra_splits = [x.strip() for x in args.extra_eval_splits.split(",") if x.strip()]
    extra_rows = {sp: D.load_split_manifest(manifest_csv, split_csv, split_value=sp) for sp in extra_splits}
    assert not ({str(r["image_id"]) for r in cal_all} & {str(r["image_id"]) for r in ev})
    import train_pilot as _TP
    _old = _TP.CLASSES
    try:
        _TP.CLASSES = list(ds_classes)
        model = build_model(len(ds_classes), model_yaml).to(device)
    finally:
        _TP.CLASSES = _old
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    bns = BN.bn_layers(model)
    early_names = [n for n, _ in bns if BN.is_early(n)]
    layer_groups = {f"layer_model{k}": [n for n, _ in bns if n.startswith(f"model.{k}.")] for k in range(5)}
    layer_groups.update({
        "model2_cv1_exact": ["model.2.cv1.bn"],
        "model2_cv2_exact": ["model.2.cv2.bn"],
        "model3_exact": ["model.3.bn"],
        "model4_cv1_exact": ["model.4.cv1.bn"],
    })
    all_names = [n for n, _ in bns]
    sizes = [int(x) for x in args.calib_sizes.split(",") if x.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    out = {"run": args.run, "dataset": dataset, "condition": cond, "split": args.split, "R": R, "seed_group_split": args.seed,
           "n_calib_pool": len(cal_all), "n_eval": len(ev), "early_bn_layers": early_names,
           "eval_image_ids_sha256": _hash_ids(ev),
           "layer_groups": layer_groups, "results": {}}

    def eval_kwargs():
        return dict(dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)

    # baseline once
    if "baseline" in methods:
        model.load_state_dict(base_state)
        mb = BN.eval_rows(model, ev, cond, R, device, args.split, args.seed, **eval_kwargs())
        be = {"AP50_95_macro": mb["AP50_95_macro"], "AP50_macro": mb["AP50_macro"],
              "per_class_AP50_95": {c: mb["per_class"][c]["AP50_95"] for c in ds_classes}}
        if extra_splits:
            be["extra_evaluations"] = {}
            for sp in extra_splits:
                mx = BN.eval_rows(model, extra_rows[sp], cond, R, device, sp, args.seed, **eval_kwargs())
                be["extra_evaluations"][sp] = {"AP50_95_macro": mx["AP50_95_macro"], "per_class_AP50_95": {c: mx["per_class"][c]["AP50_95"] for c in ds_classes}}
        out["results"]["baseline"] = be
        print("baseline", round(mb["AP50_95_macro"], 4), flush=True)
    for sz in sizes:
        cal, _ = select_calib_rows(cal_all, sz, seed=args.seed)
        x_cal = collect_tensors(cal, cond, R, dataset_root=dataset_root, classes=ds_classes,
                                annotation_loader=annotation_loader)
        cal_hash = _hash_ids(cal)
        for m in methods:
            if m == "baseline":
                continue
            key = f"{m}|calib{len(cal)}"
            if key in out["results"]:
                continue
            model.load_state_dict(base_state)
            n_changed = 0
            if m == "early_batch":
                n_changed = BN.recalibrate(model, cal, cond, R, device, variant="early", **eval_kwargs())
            elif m.startswith("early_exact_"):
                mode = m[len("early_exact_"):].replace("meanvar", "mean_var")
                n_changed = recalibrate_exact(model, x_cal, device, early_names, mode=mode)
            elif m == "all_exact_meanvar":
                n_changed = recalibrate_exact(model, x_cal, device, all_names, mode="mean_var")
            elif m in layer_groups:
                n_changed = recalibrate_exact(model, x_cal, device, layer_groups[m], mode="mean_var")
            elif m.startswith("all_batch"):
                n_changed = BN.recalibrate(model, cal, cond, R, device, variant="all", **eval_kwargs())
            else:
                raise ValueError(f"unknown method {m}")
            mx = BN.eval_rows(model, ev, cond, R, device, args.split, args.seed, **eval_kwargs())
            entry = {"method": m, "n_calib": len(cal), "n_bn_recalibrated": n_changed,
                     "calib_image_ids_sha256": cal_hash,
                     "AP50_95_macro": mx["AP50_95_macro"], "AP50_macro": mx["AP50_macro"],
                     "per_class_AP50_95": {c: mx["per_class"][c]["AP50_95"] for c in ds_classes}}
            if extra_splits:
                entry["extra_evaluations"] = {}
                for sp in extra_splits:
                    exm = BN.eval_rows(model, extra_rows[sp], cond, R, device, sp, args.seed, **eval_kwargs())
                    entry["extra_evaluations"][sp] = {"AP50_95_macro": exm["AP50_95_macro"], "per_class_AP50_95": {c: exm["per_class"][c]["AP50_95"] for c in ds_classes}}
            out["results"][key] = entry
            _white = mx["per_class"].get("bear_white", {}).get("AP50_95", 0.0)
            print(key, "n_bn", n_changed, "AP", round(mx["AP50_95_macro"], 4),
                  "white", round(_white, 4), flush=True)
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"bn_ablation_{args.run.replace('/','_')}.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", outp)


if __name__ == "__main__":
    main()
