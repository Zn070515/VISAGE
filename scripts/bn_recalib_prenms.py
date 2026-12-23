# -*- coding: utf-8 -*-
"""Pre-NMS raw-head diagnostics before/after BN recalibration.

Two modes:
1. Legacy AdaBN-style cumulative path (`--variant early|all|late`, no `--layers`): recalibrate on
   all group-disjoint calibration rows with cumulative averaging over batches.
2. Exact-moment path (`--layers early|model0|model1|model2_cv1|model2_cv2|model3|all_exact|bn:<name>`):
   select `--calib_size` rows from the group-disjoint calibration pool (same deterministic
   selection as bn_ablation.py), estimate exact sequential activation moments, and evaluate
   before/after on the disjoint evaluation rows.
"""
import os, sys, json, argparse
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D
from train_pilot import build_model, CLASSES
import prenms_diagnostics as PN
import bn_recalibration as BN
import bn_ablation as AB


def resolve_layer_names(bns, spec):
    if spec == "early":
        names = [n for n, _ in bns if BN.is_early(n)]
    elif spec in ("all_exact", "all"):
        names = [n for n, _ in bns]
    elif spec == "model0":
        names = [n for n, _ in bns if n.startswith("model.0.")]
    elif spec == "model1":
        names = [n for n, _ in bns if n.startswith("model.1.")]
    elif spec == "model2_cv1":
        names = ["model.2.cv1.bn"]
    elif spec == "model2_cv2":
        names = ["model.2.cv2.bn"]
    elif spec == "model3":
        names = ["model.3.bn"]
    elif spec.startswith("bn:"):
        names = [spec[3:]]
    else:
        raise ValueError(f"unknown layers spec {spec}")
    all_names = {n for n, _ in bns}
    missing = [n for n in names if n not in all_names]
    if missing:
        raise ValueError(f"layers {missing} not present for spec {spec}")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--variant", default="early")
    ap.add_argument("--layers", default=None,
                    help="exact-moment layers spec; if set, overrides --variant")
    ap.add_argument("--calib_size", type=int, default=128, help="calibration image count for --layers exact path (0=all)")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 160))
    cond = args.condition or ck_args.get("condition", "rgb_full")
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"),
                                 os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=args.split)
    cal_all, ev, cal_g, ev_g = BN.split_groups(rows, os.path.join(ROOT, "deliverables/split_candidate.csv"), seed=args.seed, calib_frac=args.calib_frac)
    assert not ({str(r["image_id"]) for r in cal_all} & {str(r["image_id"]) for r in ev}), "calib/eval overlap"
    model = build_model(len(CLASSES), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    bns = BN.bn_layers(model)
    exact_names = resolve_layer_names(bns, args.layers) if args.layers else None
    if exact_names is not None:
        cal, cal_idx = AB.select_calib_rows(cal_all, args.calib_size, seed=args.seed)
        x_cal = AB.collect_tensors(cal, cond, R)
    else:
        cal, cal_idx = cal_all, None
        x_cal = None
    out = {"run": args.run, "condition": cond, "split": args.split, "R": R,
           "variant": args.layers if exact_names is not None else args.variant,
           "mode": "exact" if exact_names is not None else "cumulative",
           "layer_names": exact_names if exact_names is not None else None,
           "n_calib_pool": len(cal_all), "n_calib_images": len(cal),
           "n_eval_images": len(ev), "seed_group_split": args.seed, "states": {}}
    for state in (["before"] + (["after"] if (args.variant != "baseline" or exact_names is not None) else [])):
        model.load_state_dict(base_state)
        n_bn = 0
        if state == "after":
            if exact_names is not None:
                n_bn = AB.recalibrate_exact(model, x_cal, device, exact_names, mode="mean_var")
            else:
                n_bn = BN.recalibrate(model, cal, cond, R, device, variant=args.variant)
        recs = PN.run(model, ev, args.split, cond, R, device, batch_size=64, workers=0, model_name=f"{args.run}_{state}")
        out["states"][state] = {"n_bn_recalibrated": n_bn, "summary": PN.summarize(recs)}
        print("done", state, "n_bn", n_bn, flush=True)
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"bn_prenms_{args.variant}_{args.run.replace('/','_')}.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for state in out["states"]:
        s = out["states"][state]["summary"][args.split]
        print(state, "white frac05", round(s["bear_white"]["frac_raw_iou_ge_0.5"], 4),
              "white score med", s["bear_white"]["target_score_among_iou_ge_0.5_median"],
              "joint", round(s["bear_white"]["frac_target_score_among_iou_ge_0.5_ge_0.25_over_all_gt"], 4),
              "brown frac05", round(s["bear_brown"]["frac_raw_iou_ge_0.5"], 4),
              "brown score med", s["bear_brown"]["target_score_among_iou_ge_0.5_median"],
              "joint", round(s["bear_brown"]["frac_target_score_among_iou_ge_0.5_ge_0.25_over_all_gt"], 4) if s["bear_brown"].get("frac_target_score_among_iou_ge_0.5_ge_0.25_over_all_gt") is not None else "")
    print("saved", outp)


if __name__ == "__main__":
    main()
