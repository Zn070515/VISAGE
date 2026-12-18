# -*- coding: utf-8 -*-
"""Repeated independent calibration-subset sampling at small budgets (stability / failure-rate check).

For each calibration size and each of several independent random draws from the group-disjoint
calibration pool, recalibrate selected BN layers with exact streaming target moments and evaluate
on the fixed group-disjoint venue evaluation subset.
"""
import os, sys, json, argparse, hashlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D
from train_pilot import build_model, CLASSES
import bn_recalibration as BN
import bn_ablation as AB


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
    ap.add_argument("--draw_seed_base", type=int, default=10000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 160))
    cond = args.condition or ck_args.get("condition", "rgb_full")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    split_csv = os.path.join(ROOT, "deliverables/split_candidate.csv")
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"), split_csv, split_value=args.split)
    cal_pool, ev, _, _ = BN.split_groups(rows, split_csv, seed=args.seed_groups, calib_frac=args.calib_frac)
    model = build_model(len(CLASSES), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    bns = BN.bn_layers(model)
    layer_names = {
        "early_exact": [n for n, _ in bns if BN.is_early(n)],
        "model0_exact": [n for n, _ in bns if n.startswith("model.0.")],
        "model1_exact": [n for n, _ in bns if n.startswith("model.1.")],
    }
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    out = {"run": args.run, "condition": cond, "R": R, "split": args.split, "n_eval": len(ev),
           "calib_pool": len(cal_pool), "sizes": sizes, "draws": args.draws, "draw_seed_base": args.draw_seed_base,
           "results": {}}
    for sz in sizes:
        out["results"][str(sz)] = {}
        subsets = []
        for d in range(args.draws):
            rng = np.random.default_rng(args.draw_seed_base + d * 97 + sz)
            idx = sorted(rng.choice(len(cal_pool), size=min(sz, len(cal_pool)), replace=False).tolist())
            subsets.append((d, [cal_pool[i] for i in idx], idx))
        for meth in methods:
            vals = []
            for d, cal_rows, idx in subsets:
                x_cal = AB.collect_tensors(cal_rows, cond, R)
                model.load_state_dict(base_state)
                n_changed = AB.recalibrate_exact(model, x_cal, device, layer_names[meth], mode="mean_var")
                mx = BN.eval_rows(model, ev, cond, R, device, args.split, args.seed_groups)
                vals.append({"draw": d, "selected_calib_index_hash": hashlib.sha256(json.dumps(idx).encode()).hexdigest()[:16],
                             "venue_AP50_95": mx["AP50_95_macro"],
                             "venue_white": mx["per_class"]["bear_white"]["AP50_95"],
                             "venue_brown": mx["per_class"]["bear_brown"]["AP50_95"]})
                print("size", sz, meth, "draw", d, "venue", round(mx["AP50_95_macro"], 4),
                      "white", round(mx["per_class"]["bear_white"]["AP50_95"], 4), flush=True)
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
