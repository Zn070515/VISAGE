# -*- coding: utf-8 -*-
"""Repeated independent calibration-subset sampling at small budgets (stability / failure-rate check).

For each calibration size and each of several independent random draws from the group-disjoint
calibration pool, recalibrate selected BN layers with exact streaming target moments and evaluate
on the fixed group-disjoint venue evaluation subset.

Sampling modes:
- `image` (default, historical): draw `size` images uniformly without replacement from the
  calibration pool. This is the setting used by the original stability audit.
- `group_stratified`: draw `size` distinct groups uniformly without replacement from the
  calibration pool and one image from each selected group. This prevents a small draw from
  concentrating in one large temporal/scene group.
"""
import os, sys, json, argparse, hashlib
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, external as X
from train_pilot import build_model, CLASSES, TirodAnnotationLoader
import bn_recalibration as BN
import bn_ablation as AB


def resolve_layers(bns, spec):
    if spec == "early_exact":
        names = [n for n, _ in bns if BN.is_early(n)]
    elif spec == "all_exact":
        names = [n for n, _ in bns]
    elif spec == "model0_exact":
        names = [n for n, _ in bns if n.startswith("model.0.")]
    elif spec == "model1_exact":
        names = [n for n, _ in bns if n.startswith("model.1.")]
    elif spec == "model2_cv1_exact":
        names = ["model.2.cv1.bn"]
    elif spec == "model2_cv2_exact":
        names = ["model.2.cv2.bn"]
    elif spec == "model3_exact":
        names = ["model.3.bn"]
    else:
        raise ValueError(f"unknown method {spec}")
    all_names = {n for n, _ in bns}
    missing = [n for n in names if n not in all_names]
    if missing:
        raise ValueError(f"layers {missing} not present in model for method {spec}")
    return names


def draw_subsets(cal_pool, group_of_row, size, draws, draw_seed_base, sampling):
    subsets = []
    if sampling == "image":
        for d in range(draws):
            rng = np.random.default_rng(draw_seed_base + d * 97 + size)
            idx = sorted(rng.choice(len(cal_pool), size=min(size, len(cal_pool)), replace=False).tolist())
            rows = [cal_pool[i] for i in idx]
            gids = [group_of_row[r["image_id"]] for r in rows]
            subsets.append((d, rows, idx, sorted(set(str(g) for g in gids)), "image"))
    elif sampling == "group_stratified":
        groups = {}
        for i, r in enumerate(cal_pool):
            groups.setdefault(group_of_row[r["image_id"]], []).append(i)
        gids = sorted(groups.keys())
        n_take = min(size, len(gids))
        for d in range(draws):
            rng = np.random.default_rng(draw_seed_base + d * 97 + size)
            chosen_g = sorted(rng.choice(len(gids), size=n_take, replace=False).tolist())
            idx = []
            for gi in chosen_g:
                members = groups[gids[gi]]
                idx.append(members[int(rng.integers(len(members)))])
            idx = sorted(idx)
            rows = [cal_pool[i] for i in idx]
            sel_gids = sorted(set(str(gids[gi]) for gi in chosen_g))
            subsets.append((d, rows, idx, sel_gids, "group_stratified"))
    else:
        raise ValueError(sampling)
    return subsets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--seed_groups", type=int, default=20261218)
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--sizes", default="8,16,32,64")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--methods", default="early_exact,model0_exact")
    ap.add_argument("--sampling", default="image", choices=["image", "group_stratified"])
    ap.add_argument("--draw_seed_base", type=int, default=10000)
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod"])
    ap.add_argument("--manifest_csv", default=None); ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None); ap.add_argument("--annotation_jsonl", default=None)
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
        dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))
        ds_classes = list(CLASSES); annotation_loader = None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = D.load_split_manifest(manifest_csv, split_csv, split_value=args.split)
    cal_pool, ev, cal_g, ev_g = BN.split_groups(rows, split_csv, seed=args.seed_groups, calib_frac=args.calib_frac)
    assert not ({str(r["image_id"]) for r in cal_pool} & {str(r["image_id"]) for r in ev}), "calib/eval overlap"
    sc = pd.read_csv(split_csv)[["image_id", "group_id"]].set_index("image_id")
    group_of_row = {r["image_id"]: str(sc.loc[r["image_id"], "group_id"]) for r in cal_pool}
    import train_pilot as _TP
    _old = _TP.CLASSES
    try:
        _TP.CLASSES = list(ds_classes)
        model = build_model(len(ds_classes), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    finally:
        _TP.CLASSES = _old
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    bns = BN.bn_layers(model)
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    layer_map = {m: resolve_layers(bns, m) for m in methods}
    out = {"run": args.run, "dataset": dataset, "condition": cond, "R": R, "split": args.split, "n_eval": len(ev),
           "metric_scale": "fraction_0_1",
           "eval_image_ids_sha256": hashlib.sha256("\n".join(sorted(str(r["image_id"]) for r in ev)).encode()).hexdigest(),
           "calib_pool": len(cal_pool), "n_calib_groups": len(cal_g), "sampling": args.sampling,
           "sizes": sizes, "draws": args.draws, "draw_seed_base": args.draw_seed_base,
           "methods": methods, "results": {}}
    for sz in sizes:
        out["results"][str(sz)] = {}
        subsets = draw_subsets(cal_pool, group_of_row, sz, args.draws, args.draw_seed_base, args.sampling)
        x_cal_cache = {}
        for d, cal_rows, idx, gids, smode in subsets:
            x_cal_cache[d] = AB.collect_tensors(cal_rows, cond, R, dataset_root=dataset_root, classes=ds_classes,
                                                annotation_loader=annotation_loader)
        for meth in methods:
            vals = []
            for d, cal_rows, idx, gids, smode in subsets:
                model.load_state_dict(base_state)
                n_changed = AB.recalibrate_exact(model, x_cal_cache[d], device, layer_map[meth], mode="mean_var")
                mx = BN.eval_rows(model, ev, cond, R, device, args.split, args.seed_groups,
                                  dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
                white = mx["per_class"].get("bear_white", {}).get("AP50_95", 0.0)
                vals.append({"draw": d, "n_images": len(cal_rows), "n_groups": len(gids),
                             "selected_calib_index_hash": hashlib.sha256(json.dumps(idx).encode()).hexdigest()[:16],
                             "selected_groups_hash": hashlib.sha256("\n".join(gids).encode()).hexdigest()[:16],
                             "n_bn_recalibrated": n_changed,
                             "venue_AP50_95": mx["AP50_95_macro"],
                             "venue_white": white,
                             "venue_brown": mx["per_class"].get("bear_brown", {}).get("AP50_95", 0.0)})
                print("size", sz, args.sampling, meth, "draw", d, "n_img", len(cal_rows), "n_grp", len(gids),
                      "venue", round(mx["AP50_95_macro"], 4), "white", round(white, 4), flush=True)
            ap_ = np.array([v["venue_AP50_95"] for v in vals]); wh = np.array([v["venue_white"] for v in vals])
            out["results"][str(sz)][meth] = {
                "per_draw": vals,
                "venue_mean": float(ap_.mean()), "venue_sd": float(ap_.std(ddof=1)) if len(ap_) > 1 else 0.0,
                "venue_min": float(ap_.min()), "venue_max": float(ap_.max()),
                "white_mean": float(wh.mean()), "white_sd": float(wh.std(ddof=1)) if len(wh) > 1 else 0.0,
                "white_min": float(wh.min()), "white_max": float(wh.max()),
                "frac_white_lt_0.05": float((wh < 0.05).mean()),
                "frac_white_lt_0.10": float((wh < 0.10).mean()),
            }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
