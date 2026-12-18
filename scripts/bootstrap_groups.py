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


_G = {}

def _init_worker(imgs_meta, gt_by_id, preds_by_cond, groups_list, conds, R=160):
    _G["imgs_meta"] = imgs_meta; _G["gt_by_id"] = gt_by_id; _G["preds"] = preds_by_cond
    _G["groups_list"] = groups_list; _G["conds"] = conds; _G["R"] = int(R)

def _run_rep(seed):
    rng = np.random.default_rng(seed)
    groups_list = _G["groups_list"]; gt_by_id = _G["gt_by_id"]; preds = _G["preds"]; conds = _G["conds"]
    chosen = rng.choice(len(groups_list), size=len(groups_list), replace=True)
    imgs, gts_flat = [], []
    dt_map = {c: [] for c in conds}
    new_id = 0
    for gi in chosen:
        for orig_id in groups_list[gi]:
            new_id += 1
            imgs.append({"image_id": new_id, "width": _G.get("R", 160), "height": _G.get("R", 160)})
            for (cn, bb, diff) in gt_by_id[orig_id]["objects"]:
                gts_flat.append({"image_id": new_id, "class_name": cn, "bbox_xyxy": bb, "difficult": diff})
            for c in conds:
                for p in preds[c].get(orig_id, []):
                    dt_map[c].append({"image_id": new_id, "class_name": p["class_name"], "bbox_xyxy": p["bbox_xyxy"], "score": p["score"]})
    return {c: EV.evaluate_coco(imgs, gts_flat, dt_map[c], max_dets=300, difficult_ignore=False)["AP50_95_macro"] for c in conds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--conditions", default="rgb_full,ycc_full,luma75,balanced75,chroma75")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--runs_root", default="runs/p2_pilot", help="root directory containing per-condition run dirs")
    ap.add_argument("--run_template", default="{runs_root}/{cond}_s{seed}", help="run dir template ({runs_root},{cond},{seed})")
    ap.add_argument("--R", type=int, default=0, help="override image size; 0 = read prediction header R (default 160)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    conds = args.conditions.split(",")
    rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"), os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=args.split)
    sc = pd.read_csv(os.path.join(ROOT, "deliverables/split_candidate.csv"))[["image_id", "group_id"]].set_index("image_id")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[sc.loc[r["image_id"], "group_id"]].append(r["image_id"])
    group_ids = sorted(groups.keys())
    preds_by_cond = {}
    Rs = set()
    for c in conds:
        run_dir = os.path.join(ROOT, args.run_template.format(runs_root=args.runs_root, cond=c, seed=args.seed))
        ppath = os.path.join(run_dir, f"preds_{args.split}_primary.json")
        if not os.path.exists(ppath):
            raise SystemExit(f"prediction file not found: {ppath}")
        pj = json.load(open(ppath, encoding="utf-8"))
        if pj.get("split") not in (None, args.split):
            raise SystemExit(f"prediction split mismatch in {ppath}: {pj.get('split')} vs {args.split}")
        if pj.get("condition") not in (None, c):
            raise SystemExit(f"prediction condition mismatch in {ppath}: {pj.get('condition')} vs {c}")
        Rs.add(int(args.R or pj.get("R", 160)))
        by_id = collections.defaultdict(list)
        for p in pj["predictions"]:
            by_id[p["image_id"]].append(p)
        preds_by_cond[c] = by_id
    if len(Rs) != 1:
        raise SystemExit(f"inconsistent prediction R across conditions: {sorted(Rs)}")
    R = Rs.pop()
    gt_images = P0D.gt_for_rows(rows, R=R)
    groups_list = [groups[g] for g in group_ids]
    imgs_meta = {im["image_id"]: im for im in gt_images}
    gt_by_id = {im["image_id"]: im for im in gt_images}
    pred_cache = {im["image_id"]: im for im in gt_images}
    preds_by_id = {c: {k: list(v) for k, v in preds_by_cond[c].items()} for c in conds}
    rep_seeds = [args.seed * 1000003 + b for b in range(args.reps)]
    reps = []
    if args.workers <= 1:
        _init_worker(imgs_meta, gt_by_id, preds_by_id, groups_list, conds, R=R)
        for b, sd in enumerate(rep_seeds):
            reps.append(_run_rep(sd))
            if (b + 1) % 100 == 0: print("rep", b + 1, "/", args.reps, flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(imgs_meta, gt_by_id, preds_by_id, groups_list, conds, R)) as ex:
            for b, r in enumerate(ex.map(_run_rep, rep_seeds, chunksize=1)):
                reps.append(r)
                if (b + 1) % 100 == 0: print("rep", b + 1, "/", args.reps, flush=True)
    out = {"split": args.split, "seed": args.seed, "reps": args.reps, "n_groups": len(group_ids), "n_images": len(rows), "R": R, "conditions": conds, "runs_root": args.runs_root,
           "point_estimates_original": {c: EV.evaluate_coco(
               [{"image_id": im["image_id"], "width": R, "height": R} for im in gt_images],
               [{"image_id": im["image_id"], "class_name": cn, "bbox_xyxy": bb, "difficult": d} for im in gt_images for (cn, bb, d) in im["objects"]],
               [p for im in gt_images for p in preds_by_cond[c].get(im["image_id"], [])], max_dets=300, difficult_ignore=False)["AP50_95_macro"] for c in conds},
           "replicates": reps,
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
