# -*- coding: utf-8 -*-
"""BatchNorm recalibration diagnostic (AdaBN-style) on existing checkpoints (no training).

Mechanism diagnostic, NOT a method claim: does replacing running BN statistics with statistics
estimated on an independent unlabeled calibration subset of the target domain recover class
responses? Evaluation uses a group-disjoint held-out subset of the same split; the calibration
subset is never evaluated. Both subsets are defined deterministically from group_id and seed.

Variants:
- baseline: original running stats
- all: recompute running_mean/var for every BatchNorm2d with cumulative averaging on calibration images
- early: recompute only top-level backbone layers model.0-model.4 (early low-level features)
- late: recompute all BN layers except model.0-model.4 (complement control)
"""
import os, sys, json, argparse, re
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV
from train_pilot import build_model, ground_truth_for, predict_and_eval, build_eval_pack, CLASSES, TirodAnnotationLoader
from visage.external import TIROD_CLASSES

ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))


def split_groups(rows, split_csv, seed=20261218, calib_frac=0.5):
    import pandas as pd
    sc = pd.read_csv(split_csv)[["image_id", "group_id"]].set_index("image_id")
    groups = {}
    for r in rows:
        g = sc.loc[r["image_id"], "group_id"]
        groups.setdefault(g, []).append(r)
    gids = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(gids))
    n_cal = int(round(calib_frac * len(gids)))
    cal_g = {gids[i] for i in perm[:n_cal]}; ev_g = {gids[i] for i in perm[n_cal:]}
    cal = [r for g in sorted(cal_g) for r in groups[g]]
    ev = [r for g in sorted(ev_g) for r in groups[g]]
    return cal, ev, sorted(cal_g), sorted(ev_g)


def bn_layers(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)]


def is_early(name):
    m = re.match(r"^model\.(\d+)\.", name)
    return bool(m and int(m.group(1)) <= 4)


@torch.no_grad()
def recalibrate(model, rows, condition, R, device, variant="all", batch=64, dataset_root=None, classes=None, annotation_loader=None):
    bns = bn_layers(model)
    if variant == "all":
        target = bns
    elif variant == "early":
        target = [(n, m) for n, m in bns if is_early(n)]
    elif variant == "late":
        target = [(n, m) for n, m in bns if not is_early(n)]
    else:
        raise ValueError(variant)
    if not target:
        return 0
    was_train = {n: m.training for n, m in bns}
    for n, m in bns:
        m.eval()
    for n, m in target:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average over calibration batches
        m.train()
    ds = D.VisageDataset(rows, dataset_root or ROOT_DATA, condition, train=False, R=R, classes=classes, annotation_loader=annotation_loader)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0, collate_fn=D.collate_eval)
    model.eval()
    for n, m in target:
        m.train()
    for batch_data in loader:
        x = batch_data["img"].to(device)
        model(x)
    for n, m in bns:
        m.train(was_train[n])
    return len(target)


def eval_rows(model, rows, condition, R, device, split, seed, save_preds=None, ckpt_path=None,
              dataset_root=None, classes=None, annotation_loader=None):
    root = dataset_root or ROOT_DATA
    pack = build_eval_pack(rows, condition, root, R=R, batch_size=64, workers=2, classes=classes, annotation_loader=annotation_loader)
    return predict_and_eval(model, rows, condition, root, device, batch_size=64, workers=2,
                            conf=0.001, iou=0.7, max_det=300, difficult_ignore=False, R=R, seed=seed, split=split,
                            save_preds=save_preds, ckpt_path=ckpt_path, eval_pack=pack, classes=classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--calib_split", default=None, help="optional different split for calibration images (e.g. val); default: group-disjoint subset of --split")
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", default="baseline,all,early,late")
    ap.add_argument("--extra_eval_splits", default="", help="comma-separated full splits to evaluate each variant on (e.g. val,id_test)")
    ap.add_argument("--save_preds_dir", default=None, help="optional directory to save per-image primary predictions for each variant (main eval split)")
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod"])
    ap.add_argument("--manifest_csv", default=None)
    ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None)
    ap.add_argument("--annotation_jsonl", default=None)
    args = ap.parse_args()
    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 160))
    cond = args.condition or ck_args.get("condition", "rgb_full")
    dataset = args.dataset or ck_args.get("dataset", "antmoving")
    if dataset == "tirod":
        manifest_csv = args.manifest_csv or os.path.join(ROOT, "deliverables", "tirod_manifest.csv")
        split_csv = args.split_csv or os.path.join(ROOT, "deliverables", "tirod_split.csv")
        dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "TiROD"))
        annotation_jsonl = args.annotation_jsonl or os.path.join(ROOT, "deliverables", "tirod_annotations.jsonl")
        ds_classes = list(TIROD_CLASSES); annotation_loader = TirodAnnotationLoader(annotation_jsonl)
    else:
        manifest_csv = args.manifest_csv or os.path.join(ROOT, "deliverables/data_manifest.csv")
        split_csv = args.split_csv or os.path.join(ROOT, "deliverables/split_candidate.csv")
        dataset_root = args.dataset_root or ROOT_DATA
        ds_classes = list(CLASSES); annotation_loader = None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = D.load_split_manifest(manifest_csv, split_csv, split_value=args.split)
    cal, ev, cal_g, ev_g = split_groups(rows, split_csv, seed=args.seed, calib_frac=args.calib_frac)
    calib_split_label = args.calib_split or args.split
    if args.calib_split:
        cal_rows_all = D.load_split_manifest(manifest_csv, split_csv, split_value=args.calib_split)
        cal = cal_rows_all
        cal_g = sorted(set(str(r.get("group_id", r["image_id"])) for r in cal))
    cal_ids = {str(r["image_id"]) for r in cal}; ev_ids = {str(r["image_id"]) for r in ev}
    cal_grps = {str(r.get("group_id", r["image_id"])) for r in cal}; ev_grps = {str(r.get("group_id", r["image_id"])) for r in ev}
    if cal_ids & ev_ids:
        raise SystemExit(f"calibration/evaluation image_id overlap ({len(cal_ids & ev_ids)} images); use group-disjoint calibration or a different --calib_split")
    if cal_grps & ev_grps:
        raise SystemExit(f"calibration/evaluation group_id overlap ({len(cal_grps & ev_grps)} groups)")
    def _hset(s):
        import hashlib
        return hashlib.sha256("\n".join(sorted(s)).encode()).hexdigest()
    extra_splits = [x.strip() for x in args.extra_eval_splits.split(",") if x.strip()]
    extra_rows = {sp: D.load_split_manifest(manifest_csv, split_csv, split_value=sp) for sp in extra_splits}
    model = build_model(len(ds_classes), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    out = {"run": args.run, "condition": cond, "split": args.split, "calib_split": calib_split_label, "R": R, "seed_group_split": args.seed,
           "calib_frac": args.calib_frac, "n_calib_images": len(cal), "n_eval_images": len(ev),
           "n_calib_groups": len(cal_grps), "n_eval_groups": len(ev_grps),
           "calib_eval_disjoint": True, "calib_image_ids_sha256": _hset(cal_ids), "eval_image_ids_sha256": _hset(ev_ids),
           "calib_groups_sha256": _hset(cal_grps), "eval_groups_sha256": _hset(ev_grps),
           "extra_eval_splits": extra_splits,
           "note": "calibration and evaluation sets are strictly image_id- and group_id-disjoint; calibration images are unlabeled (forward only).",
           "variants": {}}
    for v in [x.strip() for x in args.variants.split(",") if x.strip()]:
        model.load_state_dict(base_state)
        n_changed = 0
        if v != "baseline":
            n_changed = recalibrate(model, cal, cond, R, device, variant=v, dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
        spred = None
        if args.save_preds_dir:
            os.makedirs(args.save_preds_dir, exist_ok=True)
            spred = os.path.join(args.save_preds_dir, f"preds_{v}_{args.split}.json")
        m = eval_rows(model, ev, cond, R, device, args.split, args.seed, save_preds=spred, ckpt_path=os.path.join(run_dir, "best.pt"),
                      dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
        pc = {c: m["per_class"][c]["AP50_95"] for c in ds_classes}
        entry = {"n_bn_recalibrated": n_changed, "AP50_95_macro": m["AP50_95_macro"], "AP50_macro": m["AP50_macro"],
                 "AP75_macro": m["AP75_macro"], "per_class_AP50_95": pc, "n_dt": m["n_dt"]}
        if extra_splits:
            entry["extra_evaluations"] = {}
            for sp in extra_splits:
                mx = eval_rows(model, extra_rows[sp], cond, R, device, sp, args.seed, dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
                entry["extra_evaluations"][sp] = {k: mx[k] for k in ("AP50_95_macro", "AP50_macro", "AP75_macro", "n_dt")}
                entry["extra_evaluations"][sp]["per_class_AP50_95"] = {c: mx["per_class"][c]["AP50_95"] for c in ds_classes}
        out["variants"][v] = entry
        print(v, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in entry.items() if k not in ("per_class_AP50_95", "extra_evaluations")}, flush=True)
        if extra_splits:
            print("  extra_eval:", {sp: round(entry["extra_evaluations"][sp]["AP50_95_macro"], 4) for sp in extra_splits}, flush=True)
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"bn_recalib_{args.condition}_{args.split}_{args.run.replace('/','_')}.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", outp)


if __name__ == "__main__":
    main()
