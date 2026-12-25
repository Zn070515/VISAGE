# -*- coding: utf-8 -*-
"""Exact 2,000-replicate paired group-level COCO AP bootstrap for PR-BN v2 P0 & POFA-v1.

Reads the archived compact detection arrays `runs/prbn_v2_confirm/preds/<model>/<target>/*.npz`
produced by `scripts/prbn_v2_confirm.py`, verifies `<1e-5` exact agreement against
`pycocotools.COCOeval` on the unresampled splits, and runs 2,000 exact paired group-level
bootstrap replicates (identical group draws across all 3 seeds and all compared methods within
each target regime) on CPU.

Covers all 7 target regimes (AntMoving, TiROD High/Low, BDD100K none/bright synth_055 & night)
for both target-domain AP and source-domain `id_test` AP, including exact `POFA-v1` choices
from `runs/exp4_output_feedback/exp4_results.json`.
"""
from __future__ import annotations
import os, sys, csv, json, time, math, argparse, collections, contextlib, io
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from visage import data as D, external as X
from train_pilot import ground_truth_for
import bn_recalibration as BN
import prbn_gate0 as P
import prbn_v2_confirm as C
import exp5_blind_validation as E5

PREDS_ROOT = os.path.join(ROOT, "runs", "prbn_v2_confirm", "preds")
RECALL_THRS = np.linspace(0.0, 1.0, 101, dtype=np.float64)

METHOD_TO_NPZ = {
    "keep": ("base__tgt.npz", "_src_base.npz"),
    "m1_m2_std_bn": ("multi__std_bn_m1_m2__tgt.npz", "multi__std_bn_m1_m2__src.npz"),
    "m1_m2_std_seq": ("multi__std_bn_m1_m2_seq__tgt.npz", "multi__std_bn_m1_m2_seq__src.npz"),
    "m1_m2_interp_a025": ("multi__std_interp_m1_m2_a025__tgt.npz", "multi__std_interp_m1_m2_a025__src.npz"),
    "m1_m2_interp_a050": ("multi__std_interp_m1_m2_a050__tgt.npz", "multi__std_interp_m1_m2_a050__src.npz"),
    "m1_m2_prbn_3ax_obl": ("multi__prbn_v2_3axis_m1_m2__tgt.npz", "multi__prbn_v2_3axis_m1_m2__src.npz"),
    "m1_m2_prbn_lolo_gated": ("multi__prbn_v2_3axis_m1_m2_lolo_gated__tgt.npz", "multi__prbn_v2_3axis_m1_m2_lolo_gated__src.npz"),
    "m1_m2_prbn_ortho": ("multi__prbn_v2_3axis_ortho_m1_m2__tgt.npz", "multi__prbn_v2_3axis_ortho_m1_m2__src.npz"),
    "m1_m2_match_global": ("multi__ctrl_matched_scalar_m1_m2_global__tgt.npz", "multi__ctrl_matched_scalar_m1_m2_global__src.npz"),
}

METHOD_TO_P0_KEY = {
    "m1_m2_std_bn": "std_bn_m1_m2",
    "m1_m2_std_seq": "std_bn_m1_m2_seq",
    "m1_m2_interp_a025": "std_interp_m1_m2_a025",
    "m1_m2_interp_a050": "std_interp_m1_m2_a050",
    "m1_m2_prbn_3ax_obl": "prbn_v2_3axis_m1_m2",
    "m1_m2_prbn_lolo_gated": "prbn_v2_3axis_m1_m2_lolo_gated",
    "m1_m2_prbn_ortho": "prbn_v2_3axis_ortho_m1_m2",
    "m1_m2_match_global": "ctrl_matched_scalar_m1_m2_global",
}

_EXT_STATE = {}


def _init_extract_worker(imgs, gts, classes, eval_cat_ids):
    """Build COCO GT index ONCE per worker process (avoids 27x pickling & re-indexing)."""
    coco_gt, gt_dict, _ = P._build_coco_gt(imgs, gts, classes)
    _EXT_STATE["coco_gt"] = coco_gt
    _EXT_STATE["gt_dict"] = gt_dict
    _EXT_STATE["n_imgs"] = len(imgs)
    _EXT_STATE["eval_cat_ids"] = eval_cat_ids


def _extract_from_npz(args_tuple):
    """Run COCOeval.evaluate() ONCE on compact .npz (N_det, 7) array and build pre-sorted bitmask cache."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    key, npz_path = args_tuple
    coco_gt = _EXT_STATE["coco_gt"]
    gt_dict = _EXT_STATE["gt_dict"]
    n_imgs = _EXT_STATE["n_imgs"]
    eval_cat_ids = _EXT_STATE["eval_cat_ids"]
    dt_arr = np.load(npz_path)["dets"].astype(np.float64)

    with contextlib.redirect_stdout(io.StringIO()):
        if dt_arr.shape[0] > 0:
            coco_dt = coco_gt.loadRes(dt_arr)
        else:
            coco_dt = COCO()
            coco_dt.dataset = {"images": gt_dict["images"], "categories": gt_dict["categories"], "annotations": []}
            coco_dt.createIndex()
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.maxDets = [300]
        ev.params.areaRng = [[0.0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.params.useCats = 1
        ev.evaluate()
        ev.accumulate()

    prec = ev.eval["precision"]
    ref_vals = []
    for cid in eval_cat_ids:
        p_c = prec[:, :, cid - 1, 0, 0]
        valid = p_c[p_c > -1]
        if valid.size:
            ref_vals.append(float(valid.mean()))
    ref_ap = float(np.mean(ref_vals)) if ref_vals else 0.0

    per_cat = {}
    bit_weights = (1 << np.arange(10, dtype=np.uint16))[:, None]
    for cid in eval_cat_ids:
        offset = (cid - 1) * n_imgs
        sc_parts, tp_parts, img_parts = [], [], []
        ngt_by_img = np.zeros(n_imgs, dtype=np.int32)
        for ii in range(n_imgs):
            e = ev.evalImgs[offset + ii]
            if e is None:
                continue
            ngt_by_img[ii] = int(len(e["gtIds"]) - np.sum(e["gtIgnore"]))
            if len(e["dtScores"]) > 0:
                sc = np.asarray(e["dtScores"][:300], dtype=np.float64)
                dm = (np.asarray(e["dtMatches"][:, :300]) > 0) & (~np.asarray(e["dtIgnore"][:, :300], dtype=bool))
                sc_parts.append(sc)
                tp_parts.append((dm.astype(np.uint16) * bit_weights).sum(axis=0, dtype=np.uint16))
                img_parts.append(np.full(sc.shape[0], ii, dtype=np.int32))
        if sc_parts:
            all_sc = np.concatenate(sc_parts)
            all_tp_bits = np.concatenate(tp_parts)
            all_img = np.concatenate(img_parts)
            order = np.argsort(-all_sc, kind="mergesort")
            s_img = all_img[order].copy()
            s_bits = all_tp_bits[order].copy()
            any_tp_pos = np.flatnonzero(s_bits).astype(np.int32)
            tp_img = s_img[any_tp_pos].copy()
            tp_bits = s_bits[any_tp_pos].copy()
            per_cat[cid] = (s_img, any_tp_pos, tp_img, tp_bits, ngt_by_img)
        else:
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_u16 = np.empty(0, dtype=np.uint16)
            per_cat[cid] = (empty_i32, empty_i32, empty_i32, empty_u16, ngt_by_img)

    fast_ap = _compute_ap_from_weights(per_cat, np.ones(n_imgs, dtype=np.int32), eval_cat_ids)
    err = abs(fast_ap - ref_ap)
    if err > 1e-10:
        raise RuntimeError(f"Fast COCO AP mismatch on {key}: fast={fast_ap:.10f} ref={ref_ap:.10f} err={err:.2e}")
    return key, per_cat, ref_ap, err


def _compute_ap_from_weights(per_cat: dict, img_counts: np.ndarray, eval_cat_ids: list[int]) -> float:
    """Bit-exact TP-indexed COCOeval.accumulate() (15x faster, 0.0 bit error).

    Between consecutive TP positions, tp_cum is constant while tot_cum increases, so precision
    is strictly decreasing across FP runs; hence the precision upper envelope and recall-knot
    searchsorted positions depend ONLY on TP positions (`any_tp_pos`), where division `tp / gt`
    preserves exact rational recall knots (e.g., 17/425 = 0.04).
    """
    aps = []
    eps = np.spacing(1.0)
    for cid in eval_cat_ids:
        sorted_img, any_tp_pos, tp_img, tp_bits, ngt_by_img = per_cat[cid]
        total_gt = int(np.dot(ngt_by_img, img_counts))
        if total_gt == 0:
            continue
        if any_tp_pos.size == 0:
            aps.append(0.0)
            continue
        w_tp = img_counts[tp_img]
        nz_tp = np.flatnonzero(w_tp)
        if nz_tp.size == 0:
            aps.append(0.0)
            continue
        active_pos = any_tp_pos[nz_tp]
        last_pos = int(active_pos[-1]) + 1
        tot_cum = np.cumsum(img_counts[sorted_img[:last_pos]], dtype=np.int64)
        tot_tp = tot_cum[active_pos].astype(np.float64) + eps
        w_a = w_tp[nz_tp].astype(np.float64)
        b_a = tp_bits[nz_tp]
        gt_f = float(total_gt)
        q_sum = 0.0
        for t in range(10):
            idx_t = np.flatnonzero(b_a & np.uint16(1 << t))
            if idx_t.size == 0:
                continue
            tp_cum = np.cumsum(w_a[idx_t])
            rc = tp_cum / gt_f
            pr = tp_cum / tot_tp[idx_t]
            pr_env = np.maximum.accumulate(pr[::-1])[::-1]
            inds = np.searchsorted(rc, RECALL_THRS, side="left")
            valid = inds < pr_env.shape[0]
            if np.any(valid):
                q_sum += pr_env[inds[valid]].sum()
        aps.append(q_sum / (10.0 * 101.0))
    return float(np.mean(aps)) if aps else float("nan")


_BOOT_STATE = {}


def _init_boot_worker(cache_by_key, group_img_indices, eval_cat_ids, n_imgs):
    _BOOT_STATE["cache"] = cache_by_key
    _BOOT_STATE["groups"] = group_img_indices
    _BOOT_STATE["cids"] = eval_cat_ids
    _BOOT_STATE["n_imgs"] = n_imgs


def _run_boot_chunk(rep_seeds: list[int]) -> dict[str, list[float]]:
    cache = _BOOT_STATE["cache"]
    groups = _BOOT_STATE["groups"]
    cids = _BOOT_STATE["cids"]
    n_imgs = _BOOT_STATE["n_imgs"]
    n_grp = len(groups)
    out = {k: [] for k in cache}
    for sd in rep_seeds:
        rng = np.random.default_rng(sd)
        g_counts = np.bincount(rng.integers(0, n_grp, size=n_grp), minlength=n_grp)
        img_counts = np.zeros(n_imgs, dtype=np.int32)
        for gi in np.flatnonzero(g_counts):
            img_counts[groups[gi]] += g_counts[gi]
        for k, per_cat in cache.items():
            out[k].append(_compute_ap_from_weights(per_cat, img_counts, cids))
    return out


def _summarize_diff(arr_pp: np.ndarray, point_pp: float) -> dict:
    finite = np.isfinite(arr_pp)
    if not np.all(finite):
        raise RuntimeError(f"Non-finite bootstrap replicates encountered: {int(np.sum(~finite))}/{len(arr_pp)}")
    lo, hi = float(np.percentile(arr_pp, 2.5)), float(np.percentile(arr_pp, 97.5))
    p_le = float(np.mean(arr_pp <= 0.0))
    p_ge = float(np.mean(arr_pp >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "point_pp": round(float(point_pp), 4),
        "boot_mean_pp": round(float(arr_pp.mean()), 4),
        "boot_sd_pp": round(float(arr_pp.std(ddof=1)), 4),
        "ci95_lo_pp": round(lo, 4),
        "ci95_hi_pp": round(hi, 4),
        "p_two_sided": round(p_two, 4),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _load_group_map(split_csv: str) -> dict[str, str]:
    gmap = {}
    with open(split_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gmap[r["image_id"]] = r.get("group_id", r["image_id"])
    return gmap


def run_regime_bootstrap(domain_tag: str, tspec: dict, pofa_choices: dict[int, str],
                         p0_results: dict, n_reps: int, workers: int, seed: int) -> dict:
    dcfg = C.DOMAINS[domain_tag]
    dataset_name = dcfg["dataset_name"]
    ds_cfg = X.resolve_dataset(dataset_name, ROOT)
    classes = ds_cfg["classes"]
    ds_root = ds_cfg["dataset_root"]
    ann_loader = ds_cfg["annotation_loader"]
    gmap = _load_group_map(ds_cfg["split_csv"])
    tname = tspec["name"]

    # Determine R from s42 checkpoint config
    import torch
    ck = torch.load(os.path.join(ROOT, dcfg["run_dirs"][42], "best.pt"), map_location="cpu", weights_only=False)
    R = int((ck.get("args", {}) or {}).get("imgsz", 640))
    condition = (ck.get("args", {}) or {}).get("condition", "rgb_full")

    # Build exact eval views (must match prbn_v2_confirm.py bit-for-bit!)
    src_eval_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=dcfg["source_eval_split"]),
                           key=lambda r: r["image_id"])
    src_imgs, src_gts = ground_truth_for(src_eval_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)

    if tspec.get("synthetic_scale") is not None:
        tgt_rows = src_eval_rows
        tgt_imgs, tgt_gts = src_imgs, src_gts
    elif tspec.get("calib_split") is not None:
        tgt_rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["eval_split"]),
                          key=lambda r: r["image_id"])
        tgt_imgs, tgt_gts = ground_truth_for(tgt_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)
    else:
        full_t = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=tspec["eval_split"])
        _, tgt_rows, _, _ = BN.split_groups(full_t, ds_cfg["split_csv"], seed=20261218, calib_frac=0.5)
        tgt_rows = sorted(tgt_rows, key=lambda r: r["image_id"])
        tgt_imgs, tgt_gts = ground_truth_for(tgt_rows, condition, ds_root, R=R, classes=classes, annotation_loader=ann_loader)

    if dataset_name == "bdd100k":
        eval_cat_ids = [classes.index(c) + 1 for c in P.BDD_SUP9]
    else:
        eval_cat_ids = list(range(1, len(classes) + 1))

    def _run_view(view_name: str, rows: list[dict], imgs: list[dict], gts: list[dict], side_idx: int) -> dict:
        # Group indices
        grp_to_imgs = collections.defaultdict(list)
        for ii, r in enumerate(rows):
            grp_to_imgs[gmap.get(r["image_id"], r["image_id"])].append(ii)
        group_img_indices = [np.array(grp_to_imgs[g], dtype=np.int32) for g in sorted(grp_to_imgs.keys())]

        tasks = []
        for s in (42, 43, 44):
            mtag = f"{domain_tag}_s{s}"
            for mname, (t_npz, s_npz) in METHOD_TO_NPZ.items():
                fn = t_npz if side_idx == 0 else s_npz
                if side_idx == 1 and mname == "keep":
                    p = os.path.join(PREDS_ROOT, mtag, fn)
                else:
                    p = os.path.join(PREDS_ROOT, mtag, tname, fn)
                tasks.append((f"s{s}__{mname}", p))

        cache = {}
        ref_aps = {}
        max_err = 0.0
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_extract_worker,
            initargs=(imgs, gts, classes, eval_cat_ids),
        ) as ex:
            for k, pc, rap, err in ex.map(_extract_from_npz, tasks):
                cache[k] = pc
                ref_aps[k] = rap * 100.0
                max_err = max(max_err, err)

        # Verify exact point-estimate parity against confirm_p0_results.json
        max_p0_parity_err = 0.0
        for s in (42, 43, 44):
            mres = p0_results[f"{domain_tag}_s{s}"]
            tres = mres["targets"][tname]
            for mname in METHOD_TO_NPZ:
                if mname == "keep":
                    if side_idx == 0:
                        p0_ap = tres["actuator_evals"]["model.1.bn"]["baseline"]["target"]["primary_ap"]
                    else:
                        p0_ap = mres["source_baseline"]["primary_ap"]
                else:
                    p0_k = METHOD_TO_P0_KEY[mname]
                    side_k = "target" if side_idx == 0 else "source"
                    p0_ap = tres["multilayer_evals"][p0_k][side_k]["primary_ap"]
                perr = abs(ref_aps[f"s{s}__{mname}"] - float(p0_ap))
                max_p0_parity_err = max(max_p0_parity_err, perr)
                if perr > 1e-2:
                    raise RuntimeError(
                        f"P0 parity mismatch on {domain_tag}_s{s}/{tname}/{view_name}/{mname}: "
                        f"npz={ref_aps[f's{s}__{mname}']:.4f} vs p0={p0_ap:.4f}"
                    )

        rep_seeds = [seed + b * 1000003 for b in range(n_reps)]
        chunks = [rep_seeds[i::workers] for i in range(workers)]
        boot_raw = {k: [] for k in cache}
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_boot_worker,
            initargs=(cache, group_img_indices, eval_cat_ids, len(imgs)),
        ) as ex:
            for part in ex.map(_run_boot_chunk, chunks):
                for k, vals in part.items():
                    boot_raw[k].extend(vals)
        boot_pp = {k: np.array(v, dtype=np.float64) * 100.0 for k, v in boot_raw.items()}

        # Compute 3-seed mean vectors for each fixed method + POFA-v1
        mean_boot = {}
        mean_pt = {}
        for mname in METHOD_TO_NPZ:
            mean_boot[mname] = np.mean([boot_pp[f"s{s}__{mname}"] for s in (42, 43, 44)], axis=0)
            mean_pt[mname] = float(np.mean([ref_aps[f"s{s}__{mname}"] for s in (42, 43, 44)]))
        mean_boot["pofa_v1"] = np.mean([boot_pp[f"s{s}__{pofa_choices[s]}"] for s in (42, 43, 44)], axis=0)
        mean_pt["pofa_v1"] = float(np.mean([ref_aps[f"s{s}__{pofa_choices[s]}"] for s in (42, 43, 44)]))

        contrasts = [
            ("prbn_3ax_vs_keep", "m1_m2_prbn_3ax_obl", "keep"),
            ("prbn_3ax_vs_std_bn", "m1_m2_prbn_3ax_obl", "m1_m2_std_bn"),
            ("prbn_3ax_vs_a025", "m1_m2_prbn_3ax_obl", "m1_m2_interp_a025"),
            ("prbn_3ax_vs_match_global", "m1_m2_prbn_3ax_obl", "m1_m2_match_global"),
            ("prbn_3ax_vs_ortho", "m1_m2_prbn_3ax_obl", "m1_m2_prbn_ortho"),
            ("pofa_v1_vs_keep", "pofa_v1", "keep"),
            ("pofa_v1_vs_std_bn", "pofa_v1", "m1_m2_std_bn"),
            ("pofa_v1_vs_std_seq", "pofa_v1", "m1_m2_std_seq"),
            ("pofa_v1_vs_a025", "pofa_v1", "m1_m2_interp_a025"),
            ("pofa_v1_vs_a050", "pofa_v1", "m1_m2_interp_a050"),
            ("pofa_v1_vs_prbn_3ax", "pofa_v1", "m1_m2_prbn_3ax_obl"),
            ("pofa_v1_vs_prbn_lolo_gated", "pofa_v1", "m1_m2_prbn_lolo_gated"),
        ]
        res_c = {}
        for cname, a, b in contrasts:
            res_c[cname] = _summarize_diff(mean_boot[a] - mean_boot[b], mean_pt[a] - mean_pt[b])
        return {
            "view": view_name,
            "n_images": len(imgs),
            "n_groups": len(group_img_indices),
            "max_exactness_err": float(max_err),
            "max_p0_parity_err_pp": round(float(max_p0_parity_err), 6),
            "contrasts": res_c,
        }

    t0 = time.time()
    print(f"[Bootstrap 2000-rep] {domain_tag} / {tname} (pofa={pofa_choices})...", flush=True)
    tgt_out = _run_view(tname, tgt_rows, tgt_imgs, tgt_gts, side_idx=0)
    src_out = _run_view(dcfg["source_eval_split"], src_eval_rows, src_imgs, src_gts, side_idx=1)
    dt = round(time.time() - t0, 1)
    ct = tgt_out["contrasts"]
    print(f"  done ({dt}s, max_err={max(tgt_out['max_exactness_err'], src_out['max_exactness_err']):.2e}) | "
          f"tgt prbn-std={ct['prbn_3ax_vs_std_bn']['point_pp']:+.2f} [{ct['prbn_3ax_vs_std_bn']['ci95_lo_pp']:+.2f},{ct['prbn_3ax_vs_std_bn']['ci95_hi_pp']:+.2f}] | "
          f"pofa-keep={ct['pofa_v1_vs_keep']['point_pp']:+.2f} [{ct['pofa_v1_vs_keep']['ci95_lo_pp']:+.2f},{ct['pofa_v1_vs_keep']['ci95_hi_pp']:+.2f}] | "
          f"pofa-a025={ct['pofa_v1_vs_a025']['point_pp']:+.2f} [{ct['pofa_v1_vs_a025']['ci95_lo_pp']:+.2f},{ct['pofa_v1_vs_a025']['ci95_hi_pp']:+.2f}]", flush=True)
    return {"elapsed_sec": dt, "pofa_choices": pofa_choices, "target": tgt_out, "source": src_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_reps", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--exp4_json", default=os.path.join(ROOT, "runs", "exp4_output_feedback", "exp4_results.json"))
    ap.add_argument("--p0_json", default=os.path.join(ROOT, "runs", "prbn_v2_confirm", "confirm_p0_results.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "prbn_v2_confirm", "p0_pofa_group_bootstrap_2000.json"))
    ap.add_argument("--no_resume", action="store_true")
    args = ap.parse_args()

    e4 = json.load(open(args.exp4_json, "r", encoding="utf-8"))
    p0_results = json.load(open(args.p0_json, "r", encoding="utf-8"))["results"]
    out = {
        "n_reps": args.n_reps,
        "seed": args.seed,
        "pofa_v1_cfg": E5.POFA_V1_CFG,
        "regimes": {},
    }
    if not args.no_resume and os.path.exists(args.out):
        try:
            prev = json.load(open(args.out, "r", encoding="utf-8"))
            if prev.get("n_reps") == args.n_reps and prev.get("seed") == args.seed and prev.get("pofa_v1_cfg") == E5.POFA_V1_CFG:
                out["regimes"].update(prev.get("regimes", {}))
                print(f"[Resume] Loaded {len(out['regimes'])} completed regimes from {args.out}", flush=True)
        except Exception:
            pass
    for dtag in ("antmoving", "tirod", "bdd100k_none", "bdd100k_bright"):
        for tspec in C.DOMAINS[dtag]["target_specs"]:
            tname = tspec["name"]
            rkey = f"{dtag}__{tname}"
            if rkey in out["regimes"]:
                print(f"[SKIP] {rkey} already completed in {args.out}", flush=True)
                continue
            pofa_choices = {}
            for s in (42, 43, 44):
                td = e4["models"][f"{dtag}_s{s}"]["targets"][tname]
                fb = {a: td["actions"][a]["feedback"] for a in E5.COMPACT_POOL}
                pofa_choices[s] = E5.select_pofa_v1(td["input_physics"], fb, mode="pofa_v1")
            out["regimes"][rkey] = run_regime_bootstrap(dtag, tspec, pofa_choices, p0_results, args.n_reps, args.workers, args.seed)
            tmp = args.out + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)
            os.replace(tmp, args.out)
    print(f"\n[DONE] Saved exact 2,000-rep paired group bootstrap -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
