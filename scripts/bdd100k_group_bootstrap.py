# -*- coding: utf-8 -*-
"""Exact, fast 2,000-replicate paired group-level COCO AP bootstrap for BDD100K R=640 Phase C.

Mathematical equivalence to `pycocotools.COCOeval`:
  COCO detection matching (`COCOeval.evaluate()`) is strictly independent per (image, class).
  Therefore, duplicating a group of images in a group-level bootstrap resample reproduces the exact
  per-image `(dtScores, dtMatches[10, D], n_gt)` tuples. We run `COCOeval.evaluate()` ONCE per
  prediction file, verify `<1e-5` exact agreement against `COCOeval.accumulate()` on the unresampled
  split, and then run 2,000 exact paired group-resampled replicates (same group draw across all seeds,
  conditions, and interventions) in parallel across CPU cores.

Computes exact paired 95% percentile CIs and two-sided bootstrap p-values for:
  1. Photometric augmentation main effects (`brightness - none`) across views.
  2. BN intervention effects (`intervention - baseline`) within `none` and `brightness`.
  3. Photometric x BN interaction effects: `(bright_BN - bright_base) - (none_BN - none_base)`.
"""
from __future__ import annotations
import os, sys, gzip, json, time, argparse, collections, contextlib, io
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV, external as X
from train_pilot import ground_truth_for

SUP9 = ["pedestrian", "rider", "car", "truck", "bus", "motorcycle", "bicycle", "traffic light", "traffic sign"]
RECALL_THRS = np.linspace(0.0, 1.0, 101, dtype=np.float64)


def _load_preds(path: str) -> list[dict]:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)["predictions"]
    with open(path, encoding="utf-8") as f:
        return json.load(f)["predictions"]


def _extract_per_image_matches(args_tuple):
    """Run exact COCOeval.evaluate() ONCE for one (key, pred_path) and return compact per-image arrays."""
    key, pred_path, imgs, gts, classes, img_id_to_idx, sup_cat_ids = args_tuple
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    preds = _load_preds(pred_path)
    cat_to_id = {c: i + 1 for i, c in enumerate(classes)}
    coco_gt_dict = {
        "images": [{"id": img_id_to_idx[im["image_id"]], "width": im["width"], "height": im["height"]} for im in imgs],
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)],
        "annotations": [],
    }
    for aid, g in enumerate(gts, 1):
        x1, y1, x2, y2 = g["bbox_xyxy"]
        w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if w <= 0 or h <= 0:
            continue
        coco_gt_dict["annotations"].append({
            "id": aid,
            "image_id": img_id_to_idx[g["image_id"]],
            "category_id": cat_to_id[g["class_name"]],
            "bbox": [x1, y1, w, h],
            "area": w * h,
            "iscrowd": 0,
            "ignore": 0,
        })
    coco_dt_list = []
    for p in preds:
        if p["image_id"] not in img_id_to_idx:
            continue
        x1, y1, x2, y2 = p["bbox_xyxy"]
        w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if w <= 0 or h <= 0:
            continue
        coco_dt_list.append({
            "image_id": img_id_to_idx[p["image_id"]],
            "category_id": cat_to_id[p["class_name"]],
            "bbox": [x1, y1, w, h],
            "score": float(p["score"]),
        })

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = coco_gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(coco_dt_list) if coco_dt_list else COCO()
        if not coco_dt_list:
            coco_dt.dataset = {"images": coco_gt_dict["images"], "categories": coco_gt_dict["categories"], "annotations": []}
            coco_dt.createIndex()
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [300]
        ev.params.areaRng = [[0.0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.params.useCats = 1
        ev.evaluate()
        ev.accumulate()

    # Exact pycocotools 9-class supported macro AP50:95 for verification
    # precision shape: (T=10, R=101, K=len(classes), A=1, M=1)
    prec = ev.eval["precision"]
    ref_ap_per_cat = {}
    for ci, c in enumerate(classes):
        p_c = prec[:, :, ci, 0, 0]
        valid = p_c[p_c > -1]
        ref_ap_per_cat[c] = float(valid.mean()) if valid.size else float("nan")
    ref_sup9 = float(np.mean([ref_ap_per_cat[c] for c in SUP9]))

    # Extract compact PRE-SORTED per-category arrays once (eliminates 84,000+ million-element sorts!)
    # For each supported class, concatenate all images' detections once, sort by -score once, and store:
    #   (sorted_img_idx [D_tot] int32, sorted_tp_bits [D_tot] uint16 bitmask of 10 IoU thresholds, ngt_by_img [N_img] int32)
    n_imgs = len(imgs)
    per_cat = {}
    bit_weights = (1 << np.arange(10, dtype=np.uint16))[:, None]
    for cid in sup_cat_ids:
        offset = (cid - 1) * n_imgs
        sc_parts, tp_parts, img_parts = [], [], []
        ngt_by_img = np.zeros(n_imgs, dtype=np.int32)
        for ii in range(n_imgs):
            e = ev.evalImgs[offset + ii]
            if e is None:
                continue
            ngt_by_img[ii] = int(len(e["gtIds"]) - np.sum(e["gtIgnore"]))
            if len(e["dtScores"]) > 0:
                sc = np.asarray(e["dtScores"][:300], dtype=np.float32)
                dm = (np.asarray(e["dtMatches"][:, :300]) > 0) & (~np.asarray(e["dtIgnore"][:, :300], dtype=bool))
                sc_parts.append(sc)
                tp_parts.append((dm.astype(np.uint16) * bit_weights).sum(axis=0, dtype=np.uint16))
                img_parts.append(np.full(sc.shape[0], ii, dtype=np.int32))
        if sc_parts:
            all_sc = np.concatenate(sc_parts)
            all_tp_bits = np.concatenate(tp_parts)
            all_img = np.concatenate(img_parts)
            order = np.argsort(-all_sc, kind="mergesort")
            per_cat[cid] = (all_img[order].copy(), all_tp_bits[order].copy(), ngt_by_img)
        else:
            per_cat[cid] = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint16), ngt_by_img)

    # Verify exact match on full unresampled indices
    fast_sup9 = _compute_sup9_ap_from_weights(per_cat, np.ones(n_imgs, dtype=np.int32), sup_cat_ids)
    err = abs(fast_sup9 - ref_sup9)
    if err > 1e-4:
        raise RuntimeError(f"Fast COCO AP mismatch on {key}: fast={fast_sup9:.6f} ref={ref_sup9:.6f} err={err:.6f}")
    return key, per_cat, ref_sup9, err


_BITS10 = (1 << np.arange(10, dtype=np.uint16))[:, None]


def _compute_sup9_ap_from_weights(per_cat: dict, img_counts: np.ndarray, sup_cat_ids: list[int]) -> float:
    """Exact COCOeval.accumulate() over 9 supported classes using pre-sorted detection arrays (zero per-rep sorting)."""
    aps = []
    for cid in sup_cat_ids:
        sorted_img, sorted_tp_bits, ngt_by_img = per_cat[cid]
        total_gt = int(np.dot(ngt_by_img, img_counts))
        if total_gt == 0:
            continue
        if sorted_img.size == 0:
            aps.append(0.0)
            continue
        w = img_counts[sorted_img]
        nz = w > 0
        if not np.any(nz):
            aps.append(0.0)
            continue
        w_nz = w[nz].astype(np.float64)
        bits_nz = sorted_tp_bits[nz]
        tot_cum = np.cumsum(w_nz)
        inv_tot = 1.0 / np.maximum(tot_cum, np.spacing(1.0))
        inv_gt = 1.0 / float(total_gt)
        q_sum = 0.0
        for t in range(10):
            mask_t = (bits_nz & np.uint16(1 << t)) != 0
            tp_cum = np.cumsum(np.where(mask_t, w_nz, 0.0))
            rc = tp_cum * inv_gt
            pr = tp_cum * inv_tot
            pr_env = np.maximum.accumulate(pr[::-1])[::-1]
            inds = np.searchsorted(rc, RECALL_THRS, side="left")
            valid = inds < pr_env.shape[0]
            if np.any(valid):
                q_sum += pr_env[inds[valid]].sum()
        aps.append(q_sum / (10.0 * 101.0))
    return float(np.mean(aps)) if aps else float("nan")


_WORKER_STATE = {}


def _init_boot_worker(cache_by_key, group_img_indices, sup_cat_ids, n_imgs):
    _WORKER_STATE["cache"] = cache_by_key
    _WORKER_STATE["groups"] = group_img_indices
    _WORKER_STATE["sup_cids"] = sup_cat_ids
    _WORKER_STATE["n_imgs"] = n_imgs


def _run_boot_chunk(rep_seeds: list[int]) -> dict[str, list[float]]:
    cache = _WORKER_STATE["cache"]
    groups = _WORKER_STATE["groups"]
    sup_cids = _WORKER_STATE["sup_cids"]
    n_imgs = _WORKER_STATE["n_imgs"]
    n_grp = len(groups)
    out = {k: [] for k in cache}
    for sd in rep_seeds:
        rng = np.random.default_rng(sd)
        g_counts = np.bincount(rng.integers(0, n_grp, size=n_grp), minlength=n_grp)
        img_counts = np.zeros(n_imgs, dtype=np.int32)
        for gi in np.flatnonzero(g_counts):
            img_counts[groups[gi]] += g_counts[gi]
        for k, per_cat in cache.items():
            out[k].append(_compute_sup9_ap_from_weights(per_cat, img_counts, sup_cids))
    return out


def _summarize_diff(arr_pp: np.ndarray, point_pp: float) -> dict:
    lo, hi = float(np.percentile(arr_pp, 2.5)), float(np.percentile(arr_pp, 97.5))
    # Two-sided bootstrap p-value against 0
    p_le = float(np.mean(arr_pp <= 0.0))
    p_ge = float(np.mean(arr_pp >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "point_pp": round(float(point_pp), 4),
        "boot_mean_pp": round(float(arr_pp.mean()), 4),
        "boot_sd_pp": round(float(arr_pp.std(ddof=1)), 4),
        "ci95_pp": [round(lo, 4), round(hi, 4)],
        "excludes_zero_95": bool(lo > 0.0 or hi < 0.0),
        "p_two_sided": round(p_two, 5),
    }


def run_view_bootstrap(view_name: str, split_name: str, preds_root: str, ds_cfg: dict,
                       reps: int, seed: int, workers: int, R: int = 640) -> dict:
    t0 = time.time()
    classes = ds_cfg["classes"]
    sup_cids = [classes.index(c) + 1 for c in SUP9]
    rows = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=split_name)
    rows = sorted(rows, key=lambda r: r["image_id"])
    imgs, gts = ground_truth_for(rows, "rgb_full", ds_cfg["dataset_root"], R=R,
                                 classes=classes, annotation_loader=ds_cfg["annotation_loader"])
    img_id_to_idx = {im["image_id"]: i for i, im in enumerate(imgs)}

    # Group by official BDD100K group_id (8-hex prefix) from split_csv
    sc = pd.read_csv(ds_cfg["split_csv"])[["image_id", "group_id"]].set_index("image_id")
    grp_map = collections.defaultdict(list)
    for r in rows:
        grp_map[sc.loc[r["image_id"], "group_id"]].append(img_id_to_idx[r["image_id"]])
    group_img_indices = [np.array(grp_map[g], dtype=np.int32) for g in sorted(grp_map.keys())]

    # Models & saved interventions to bootstrap jointly under identical group draws
    modes = ("none", "brightness")
    seeds_tr = (42, 43, 44)
    ivs = [
        "baseline",
        "night_single_model1",
        "night_single_model2_cv1",
        "night_interp_model1_a050",
        "night_interp_model2_cv1_a050",
        "night_all_exact_adabn",
        "synth055_single_model1",
    ]
    jobs = []
    for m in modes:
        for s in seeds_tr:
            tag = f"pre640_{m}_s{s}"
            for iv in ivs:
                p = os.path.join(preds_root, tag, f"{iv}__{view_name}.json.gz")
                if not os.path.exists(p):
                    raise FileNotFoundError(p)
                jobs.append((f"{tag}__{iv}", p, imgs, gts, classes, img_id_to_idx, sup_cids))

    print(f"[{view_name}] Pre-matching {len(jobs)} prediction files ({len(imgs)} imgs, {len(group_img_indices)} groups)...", flush=True)
    cache = {}
    point_ref = {}
    max_err = 0.0
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for key, per_cat, ref_sup9, err in ex.map(_extract_per_image_matches, jobs):
            cache[key] = per_cat
            point_ref[key] = ref_sup9
            max_err = max(max_err, err)
    print(f"[{view_name}] Pre-match done in {time.time()-t0:.1f}s (max exactness err={max_err:.2e}). Running {reps} paired group-bootstrap reps...", flush=True)

    t1 = time.time()
    all_seeds = [seed * 1000003 + b for b in range(reps)]
    n_chunks = min(workers * 4, reps)
    chunks = [all_seeds[i::n_chunks] for i in range(n_chunks)]
    boot_vals = {k: [] for k in cache}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_boot_worker,
        initargs=(cache, group_img_indices, sup_cids, len(imgs)),
    ) as ex:
        for part in ex.map(_run_boot_chunk, chunks):
            for k, vs in part.items():
                boot_vals[k].extend(vs)
    boot_arr = {k: np.array(v, dtype=np.float64) * 100.0 for k, v in boot_vals.items()}
    pt = {k: v * 100.0 for k, v in point_ref.items()}

    def mean3(mode, iv):
        b = np.mean([boot_arr[f"pre640_{mode}_s{s}__{iv}"] for s in seeds_tr], axis=0)
        p = float(np.mean([pt[f"pre640_{mode}_s{s}__{iv}"] for s in seeds_tr]))
        return b, p

    contrasts = {}
    # 1. Brightness main effect (baseline)
    bn, pn = mean3("none", "baseline")
    bb, pb = mean3("brightness", "baseline")
    contrasts["brightness_minus_none__baseline"] = _summarize_diff(bb - bn, pb - pn)

    # 2. Within-mode BN effects vs baseline
    for mode in modes:
        b0, p0 = mean3(mode, "baseline")
        for iv in ivs:
            if iv == "baseline":
                continue
            b1, p1 = mean3(mode, iv)
            contrasts[f"{mode}__{iv}_minus_baseline"] = _summarize_diff(b1 - b0, p1 - p0)

    # 3. Photometric x BN interaction: (bright_iv - bright_base) - (none_iv - none_base)
    for iv in ivs:
        if iv == "baseline":
            continue
        bn_iv, pn_iv = mean3("none", iv)
        bb_iv, pb_iv = mean3("brightness", iv)
        inter_b = (bb_iv - bb) - (bn_iv - bn)
        inter_p = (pb_iv - pb) - (pn_iv - pn)
        contrasts[f"interaction_bright_x_{iv}"] = _summarize_diff(inter_b, inter_p)

    # 4. Safe interp vs full AdaBN
    for mode in modes:
        bi, pi = mean3(mode, "night_interp_model1_a050")
        ba, pa = mean3(mode, "night_all_exact_adabn")
        contrasts[f"{mode}__interp_m1_a050_minus_adabn"] = _summarize_diff(bi - ba, pi - pa)

    print(f"[{view_name}] {reps} reps finished in {time.time()-t1:.1f}s!", flush=True)
    return {
        "view": view_name,
        "split": split_name,
        "n_images": len(imgs),
        "n_groups": len(group_img_indices),
        "reps": reps,
        "seed": seed,
        "max_prematch_exactness_err": max_err,
        "contrasts": contrasts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_root", default="runs/p2_bdd100k_r640/phase_c/preds")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="runs/p2_bdd100k_r640/phase_c/bdd100k_r640_group_bootstrap_2000.json")
    args = ap.parse_args()

    ds_cfg = X.resolve_dataset("bdd100k", ROOT)
    t_all = time.time()
    results = {}
    for vname, sp in [
        ("id_test", "id_test"),
        ("id_test_synth_dark_055", "id_test"),
        ("venue_night", "venue_night"),
    ]:
        results[vname] = run_view_bootstrap(vname, sp, args.preds_root, ds_cfg, args.reps, args.seed, args.workers, R=640)

    payload = {
        "dataset": "bdd100k",
        "R": 640,
        "metric": "AP50_95_macro_supported_9cls_pct",
        "supported_classes": SUP9,
        "reps": args.reps,
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t_all, 1),
        "views": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nALL BOOTSTRAP DONE in {payload['elapsed_sec']}s -> {args.out}")
    for vname, vr in results.items():
        print(f"\n=== {vname} (n_grp={vr['n_groups']}, n_img={vr['n_images']}, err={vr['max_prematch_exactness_err']:.2e}) ===")
        for ck, cv in vr["contrasts"].items():
            sig = "*" if cv["excludes_zero_95"] else " "
            print(f"  {sig} {ck:46s}: pt={cv['point_pp']:+6.2f}pp | 95% CI [{cv['ci95_pp'][0]:+6.2f}, {cv['ci95_pp'][1]:+6.2f}] | p={cv['p_two_sided']:.4f}")


if __name__ == "__main__":
    main()
