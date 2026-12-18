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
from train_pilot import build_model, ground_truth_for, predict_and_eval, CLASSES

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
def recalibrate(model, rows, condition, R, device, variant="all", batch=64):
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
    ds = D.VisageDataset(rows, ROOT_DATA, condition, train=False, R=R)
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


def eval_rows(model, rows, condition, R, device, split, seed):
    return predict_and_eval(model, rows, condition, ROOT_DATA, device, batch_size=64, workers=2,
                            conf=0.001, iou=0.7, max_det=300, difficult_ignore=False, R=R, seed=seed, split=split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default="rgb_full")
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--calib_split", default=None, help="optional different split for calibration images (e.g. val); default: group-disjoint subset of --split")
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", default="baseline,all,early,late")
    args = ap.parse_args()
    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 160))
    cond = args.condition or ck_args.get("condition", "rgb_full")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"),
                                 os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=args.split)
    cal, ev, cal_g, ev_g = split_groups(rows, os.path.join(ROOT, "deliverables/split_candidate.csv"), seed=args.seed, calib_frac=args.calib_frac)
    calib_split_label = args.calib_split or args.split
    if args.calib_split:
        cal_rows_all = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"),
                                             os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=args.calib_split)
        cal = cal_rows_all
        cal_g = sorted(set(r.get("group_id", r["image_id"]) for r in cal))
    model = build_model(len(CLASSES)).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    out = {"run": args.run, "condition": cond, "split": args.split, "calib_split": calib_split_label, "R": R, "seed_group_split": args.seed,
           "calib_frac": args.calib_frac, "n_calib_images": len(cal), "n_eval_images": len(ev),
           "n_calib_groups": len(cal_g), "n_eval_groups": len(ev_g),
           "note": "calibration and evaluation use group-disjoint subsets of the same split; calibration images are unlabeled (forward only).",
           "variants": {}}
    for v in [x.strip() for x in args.variants.split(",") if x.strip()]:
        model.load_state_dict(base_state)
        n_changed = 0
        if v != "baseline":
            n_changed = recalibrate(model, cal, cond, R, device, variant=v)
        m = eval_rows(model, ev, cond, R, device, args.split, args.seed)
        pc = {c: m["per_class"][c]["AP50_95"] for c in CLASSES}
        out["variants"][v] = {"n_bn_recalibrated": n_changed, "AP50_95_macro": m["AP50_95_macro"], "AP50_macro": m["AP50_macro"],
                              "AP75_macro": m["AP75_macro"], "per_class_AP50_95": pc, "n_dt": m["n_dt"]}
        print(v, {k: round(x, 4) if isinstance(x, float) else x for k, x in out["variants"][v].items() if k != "per_class_AP50_95"}, flush=True)
        print("  per_class:", {k: round(x, 4) for k, x in pc.items()}, flush=True)
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"bn_recalib_{args.condition}_{args.split}_{args.run.replace('/','_')}.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", outp)


if __name__ == "__main__":
    main()
