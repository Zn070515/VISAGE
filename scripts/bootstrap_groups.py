# -*- coding: utf-8 -*-
"""Group-level bootstrap of AP50:95 macro (resample whole near-dup groups; recompute full COCO AP).
Pre-registered protocol: resample groups with replacement, duplicate group copies as new image ids,
evaluate all conditions on the same resampled multiset; report percentile CI and paired differences.
"""
import os, sys, json, argparse, collections
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import evaluator as EV, data as D
import p0_diagnostics as P0D

CLASSES = D.CLASSES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--conditions", default="rgb_full,ycc_full,luma75,balanced75,chroma75")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    conds = args.conditions.split(",")
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"), os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=args.split)
    sc = pd.read_csv(os.path.join(ROOT, "deliverables/split_candidate.csv"))[["image_id", "group_id"]].set_index("image_id")
    gt_images = P0D.gt_for_rows(rows)
    gt_by_id = {im["image_id"]: im for im in gt_images}
    groups = collections.defaultdict(list)
    for r in rows:
        groups[sc.loc[r["image_id"], "group_id"]].append(r["image_id"])
    group_ids = sorted(groups.keys())
    preds_by_cond = {}
    for c in conds:
        pj = json.load(open(os.path.join(ROOT, "runs/p2_pilot", f"{c}_s{args.seed}", f"preds_{args.split}_primary.json"), encoding="utf-8"))
        by_id = collections.defaultdict(list)
        for p in pj["predictions"]:
            by_id[p["image_id"]].append(p)
        preds_by_cond[c] = by_id
    rng = np.random.default_rng(20261217)
    reps = []
    for b in range(args.reps):
        chosen = rng.choice(len(group_ids), size=len(group_ids), replace=True)
        imgs, gts_flat = [], []
        dt_map = {c: [] for c in conds}
        new_id = 0
        for gi in chosen:
            gid = group_ids[gi]
            for orig_id in groups[gid]:
                new_id += 1
                imgs.append({"image_id": new_id, "width": 160, "height": 160})
                for (cn, bb, diff) in gt_by_id[orig_id]["objects"]:
                    gts_flat.append({"image_id": new_id, "class_name": cn, "bbox_xyxy": bb, "difficult": diff})
                for c in conds:
                    for p in preds_by_cond[c].get(orig_id, []):
                        dt_map[c].append({"image_id": new_id, "class_name": p["class_name"], "bbox_xyxy": p["bbox_xyxy"], "score": p["score"]})
        res = {}
        for c in conds:
            m = EV.evaluate_coco(imgs, gts_flat, dt_map[c], max_dets=300, difficult_ignore=False)
            res[c] = m["AP50_95_macro"]
        reps.append(res)
        if (b + 1) % 10 == 0:
            print("rep", b + 1, "/", args.reps, flush=True)
    out = {"split": args.split, "seed": args.seed, "reps": args.reps, "n_groups": len(group_ids), "n_images": len(rows), "conditions": conds,
           "point_estimates_original": {c: EV.evaluate_coco(
               [{"image_id": im["image_id"], "width": 160, "height": 160} for im in gt_images],
               [{"image_id": im["image_id"], "class_name": cn, "bbox_xyxy": bb, "difficult": d} for im in gt_images for (cn, bb, d) in im["objects"]],
               [p for im in gt_images for p in preds_by_cond[c].get(im["image_id"], [])], max_dets=300, difficult_ignore=False)["AP50_95_macro"] for c in conds},
           "bootstrap": {c: {"mean": float(np.mean([r[c] for r in reps])), "sd": float(np.std([r[c] for r in reps], ddof=1)),
                             "ci95": [float(np.percentile([r[c] for r in reps], 2.5)), float(np.percentile([r[c] for r in reps], 97.5))]} for c in conds}}
    # paired differences vs luma75 and other key pairs
    pairs = [("chroma75", "luma75"), ("chroma75", "balanced75"), ("chroma75", "ycc_full"), ("chroma75", "rgb_full"), ("luma75", "ycc_full"), ("luma75", "rgb_full")]
    out["paired"] = {}
    for a, b in pairs:
        if a in conds and b in conds:
            d = [r[a] - r[b] for r in reps]
            out["paired"][f"{a}-{b}"] = {"mean_pp": float(np.mean(d) * 100), "sd_pp": float(np.std(d, ddof=1) * 100),
                                          "ci95_pp": [float(np.percentile(d, 2.5) * 100), float(np.percentile(d, 97.5) * 100)],
                                          "point_pp": float((out["point_estimates_original"][a] - out["point_estimates_original"][b]) * 100)}
    outp = args.out or os.path.join(ROOT, "runs/p2_pilot/diagnostics", f"bootstrap_{args.split}_s{args.seed}_n{args.reps}.json")
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
