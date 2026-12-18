# -*- coding: utf-8 -*-
"""Pre-NMS raw-head diagnostics before/after early-layer BN recalibration.

Uses the same group-disjoint calibration/evaluation split as bn_recalibration.py:
calibrate early BN running statistics on unlabeled calibration rows, then run
prenms_diagnostics.run on the disjoint evaluation rows (before and after).
"""
import os, sys, json, argparse
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D
from train_pilot import build_model, CLASSES
import prenms_diagnostics as PN
import bn_recalibration as BN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--condition", default=None)
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--variant", default="early")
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
    cal, ev, cal_g, ev_g = BN.split_groups(rows, os.path.join(ROOT, "deliverables/split_candidate.csv"), seed=args.seed, calib_frac=args.calib_frac)
    model = build_model(len(CLASSES), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    out = {"run": args.run, "condition": cond, "split": args.split, "R": R, "variant": args.variant,
           "n_calib_images": len(cal), "n_eval_images": len(ev), "seed_group_split": args.seed, "states": {}}
    for state in (["before"] + (["after"] if args.variant != "baseline" else [])):
        model.load_state_dict(base_state)
        n_bn = 0
        if state == "after":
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
              "brown frac05", round(s["bear_brown"]["frac_raw_iou_ge_0.5"], 4),
              "brown score med", s["bear_brown"]["target_score_among_iou_ge_0.5_median"])
    print("saved", outp)


if __name__ == "__main__":
    main()
