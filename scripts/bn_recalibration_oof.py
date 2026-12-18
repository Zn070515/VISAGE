# -*- coding: utf-8 -*-
"""5-fold group-disjoint out-of-fold BN recalibration estimate on the full venue split.

Each group is assigned to one of K folds; for evaluating fold k, early BN running stats are
recomputed on the unlabeled images of the other K-1 folds only. Predictions for each evaluation
fold are concatenated and scored once with the full COCO evaluator (same evaluator/settings as
baseline), giving a full-venue AP estimate where no evaluated image contributed to its own
calibration statistics.
"""
import os, sys, json, argparse, tempfile
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV
from train_pilot import build_model, ground_truth_for, predict_and_eval, CLASSES
import bn_recalibration as BN
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--variant", default="early")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 160))
    cond = args.condition or ck_args.get("condition", "rgb_full")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    split_csv = os.path.join(ROOT, "deliverables/split_candidate.csv")
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"), split_csv, split_value=args.split)
    sc = pd.read_csv(split_csv)[["image_id", "group_id"]].set_index("image_id")
    groups = {}
    for r in rows:
        groups.setdefault(sc.loc[r["image_id"], "group_id"], []).append(r)
    gids = sorted(groups.keys())
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(gids))
    fold_of_gid = {gids[i]: int(k) % args.folds for k, i in enumerate(perm)}
    model = build_model(len(CLASSES), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    all_dts = []
    fold_info = []
    for k in range(args.folds):
        ev = [r for g, rs in groups.items() if fold_of_gid[g] == k for r in rs]
        cal = [r for g, rs in groups.items() if fold_of_gid[g] != k for r in rs]
        model.load_state_dict(base_state)
        n_bn = 0
        if args.variant != "baseline":
            n_bn = BN.recalibrate(model, cal, cond, R, device, variant=args.variant)
        tmp = os.path.join(tempfile.gettempdir(), f"visage_oof_{os.getpid()}_{k}.json")
        predict_and_eval(model, ev, cond, os.path.join(ROOT, "data/AntMoving_Dataset_Clean"), device, batch_size=64, workers=2,
                         conf=0.001, iou=0.7, max_det=300, difficult_ignore=False, R=R, seed=args.seed, split=args.split,
                         ckpt_path=os.path.join(run_dir, "best.pt"), save_preds=tmp)
        pj = json.load(open(tmp, encoding="utf-8"))
        all_dts.extend(pj["predictions"])
        fold_info.append({"fold": k, "n_eval_images": len(ev), "n_calib_images": len(cal), "n_bn_recalibrated": n_bn, "fold_ap": pj["metrics"]["AP50_95_macro"]})
        os.remove(tmp)
        print("fold", k, "eval", len(ev), "calib", len(cal), "ap", round(pj["metrics"]["AP50_95_macro"], 4), flush=True)
    imgs, gts = ground_truth_for(rows, cond, os.path.join(ROOT, "data/AntMoving_Dataset_Clean"), R=R)
    m = EV.evaluate_coco(imgs, gts, all_dts, max_dets=300, difficult_ignore=False)
    out = {"run": args.run, "condition": cond, "split": args.split, "variant": args.variant, "seed": args.seed,
           "folds": args.folds, "n_images": len(rows), "n_dts": len(all_dts), "folds_info": fold_info,
           "oof_metrics": {"AP50_95_macro": m["AP50_95_macro"], "AP50_macro": m["AP50_macro"], "AP75_macro": m["AP75_macro"],
                           "per_class_AP50_95": {c: m["per_class"][c]["AP50_95"] for c in CLASSES}}}
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"bn_recalib_oof_{args.variant}_{args.run.replace('/','_')}.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("OOF", args.variant, "AP", round(m["AP50_95_macro"] * 100, 2), "white", round(m["per_class"]["bear_white"]["AP50_95"] * 100, 2), "->", outp)


if __name__ == "__main__":
    main()
