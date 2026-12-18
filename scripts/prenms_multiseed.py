# -*- coding: utf-8 -*-
"""Multi-seed pre-NMS diagnostics orchestrator.

Runs `prenms_diagnostics.load_run` over a JSON job list (existing checkpoints only; no training),
writes per-checkpoint JSON (with per-GT records) and an aggregate summary of seed-level
mean/SD for key pre-NMS metrics.

Job JSON: list of {"label": str, "run_dir": str (repo-relative or absolute), "condition": str,
"seed": int, "epochs": int, "photometric": str}
"""
import os, sys, json, argparse, statistics as st, hashlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from prenms_diagnostics import load_run, CLASSES
from visage import data as _D

AGG_KEYS = [
    "frac_raw_iou_ge_0.5", "max_raw_iou_median", "frac_has_anchor_iou_ge_0.5",
    "target_score_at_best_iou_median", "target_score_at_best_iou_max",
    "target_score_among_iou_ge_0.5_median", "target_score_among_iou_ge_0.5_max",
    "frac_target_score_among_iou_ge_0.5_ge_0.25",
    "frac_target_score_among_iou_ge_0.5_ge_0.25_over_all_gt",
    "frac_predcls_at_05_correct_among_candidates", "frac_target_rank1_at_best_iou",
    "frac_target_rank1_at_05",
    "fg_luma_median", "bg_luma_median", "fg_bg_luma_diff_median", "fg_bg_colour_contrast_median",
]


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(job, splits, dataset=None, manifest_csv=None, split_csv=None, annotation_jsonl=None,
                dataset_root=None, no_records=False):
    h = hashlib.sha256()
    run_dir = job["run_dir"]
    if not os.path.isabs(run_dir):
        run_dir = os.path.join(ROOT, run_dir)
    ds = dataset or job.get("dataset") or "antmoving"
    if manifest_csv is None:
        manifest_csv = os.path.join(ROOT, "deliverables", "tirod_manifest.csv" if ds == "tirod" else "data_manifest.csv")
    if split_csv is None:
        split_csv = os.path.join(ROOT, "deliverables", "tirod_split.csv" if ds == "tirod" else "split_candidate.csv")
    if ds == "tirod":
        annotation_jsonl = annotation_jsonl or os.path.join(ROOT, "deliverables", "tirod_annotations.jsonl")
        dataset_root = dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "TiROD"))
    else:
        dataset_root = dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))
    for k in ("label", "condition", "seed", "epochs", "photometric", "dataset"):
        h.update(f"|{k}={job.get(k)}".encode())
    h.update(f"|dataset={ds}|dataset_root={dataset_root}|no_records={bool(no_records)}".encode())
    h.update(f"|splits={','.join(splits)}".encode())
    ck = os.path.join(run_dir, "best.pt")
    if os.path.exists(ck):
        h.update(b"|ck=" + _sha_file(ck).encode())
    code_files = [
        os.path.join(ROOT, "scripts", "prenms_diagnostics.py"), os.path.join(ROOT, "scripts", "prenms_multiseed.py"),
        os.path.join(ROOT, "scripts", "train_pilot.py"),
        os.path.join(ROOT, "src", "visage", "data.py"), os.path.join(ROOT, "src", "visage", "evaluator.py"),
        os.path.join(ROOT, "src", "visage", "sampling.py"), os.path.join(ROOT, "src", "visage", "external.py"),
    ]
    for fp in code_files:
        if os.path.exists(fp):
            h.update(f"|code={os.path.basename(fp)}:".encode() + _sha_file(fp).encode())
    for fp in (manifest_csv, split_csv, annotation_jsonl):
        if fp:
            h.update(f"|data_path={fp}".encode())
            if os.path.exists(fp):
                h.update(b":sha=" + _sha_file(fp).encode())
    return h.hexdigest()


def _mean_sd(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n": len(vals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs_json", required=True)
    ap.add_argument("--splits", default="venue_exploratory,val")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "runs/p2_pilot/diagnostics/prenms_v2"))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--no_records", action="store_true")
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod"])
    ap.add_argument("--manifest_csv", default=None)
    ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None)
    ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--reuse_legacy", action="store_true", help="reuse un-fingerprinted legacy outputs (not recommended)")
    ap.add_argument("--aggregate_only", action="store_true", help="skip inference, rebuild aggregate from existing per-job JSON files")
    args = ap.parse_args()
    jobs = json.load(open(args.jobs_json, encoding="utf-8"))
    splits = [s for s in args.splits.split(",") if s]
    os.makedirs(args.out_dir, exist_ok=True)
    per_job = {}
    if args.aggregate_only:
        for job in jobs:
            outp = os.path.join(args.out_dir, f"prenms_{job['label']}.json")
            if os.path.exists(outp):
                per_job[job["label"]] = json.load(open(outp, encoding="utf-8"))
        jobs_iter = []
    else:
        jobs_iter = jobs
    for i, job in enumerate(jobs_iter):
        label = job["label"]
        outp = os.path.join(args.out_dir, f"prenms_{label}.json")
        fp = fingerprint(job, splits, dataset=args.dataset or job.get("dataset"), manifest_csv=args.manifest_csv,
                         split_csv=args.split_csv, annotation_jsonl=args.annotation_jsonl,
                         dataset_root=args.dataset_root, no_records=args.no_records)
        reuse = False
        if os.path.exists(outp):
            existing = json.load(open(outp, encoding="utf-8"))
            if existing.get("fingerprint") == fp or (args.reuse_legacy and "fingerprint" not in existing):
                res = existing; reuse = True
                print(f"[{i+1}/{len(jobs)}] reuse verified {label}", flush=True)
            else:
                print(f"[{i+1}/{len(jobs)}] stale output {label}: fingerprint mismatch -> recomputing", flush=True)
        if not reuse:
            run_dir = job["run_dir"]
            if not os.path.isabs(run_dir):
                run_dir = os.path.join(ROOT, run_dir)
            res = load_run(run_dir, job.get("condition", "rgb_full"), splits, workers=args.workers,
                           model_name=label, save_records=not args.no_records,
                           dataset=args.dataset or job.get("dataset"),
                           manifest_csv=args.manifest_csv, split_csv=args.split_csv,
                           dataset_root=args.dataset_root, annotation_jsonl=args.annotation_jsonl)
            res.update({"label": label, "seed": job.get("seed"), "epochs": job.get("epochs"),
                        "photometric": job.get("photometric", "none"), "fingerprint": fp})
            tmp = outp + ".tmp"
            json.dump(res, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            os.replace(tmp, outp)
            print(f"[{i+1}/{len(jobs)}] done {label}", flush=True)
            torch.cuda.empty_cache()
        per_job[label] = res
    # aggregate by (epochs, photometric, condition, split, class)
    groups = {}
    for label, res in per_job.items():
        key = (str(res.get("epochs")), str(res.get("photometric", "none")), res["condition"], int(res.get("R", 160)))
        groups.setdefault(key, []).append(res)
    agg = {}
    for (epochs, photo, cond, Rv), res_list in groups.items():
        gk = f"{cond}|R{Rv}|ep{epochs}|photo={photo}"
        agg[gk] = {"n_models": len(res_list), "seeds": sorted([r.get("seed") for r in res_list if r.get("seed") is not None]), "by_split": {}}
        cls_order = []
        for r in res_list:
            for c in (r.get("classes") or []):
                if c not in cls_order:
                    cls_order.append(c)
        if not cls_order:
            cls_order = list(_D.CLASSES)
        for sp in splits:
            agg[gk]["by_split"][sp] = {}
            for c in cls_order + ["ALL"]:
                vals = {}
                for k in AGG_KEYS:
                    vals[k] = _mean_sd([((r.get("summary") or {}).get(sp, {}).get(c, {}) or {}).get(k) for r in res_list])
                # joint success curve over all GT (mean over seeds)
                for tau in (0.3, 0.5, 0.75):
                    for conf in (0.1, 0.25, 0.5):
                        kk = f"tau{tau}_conf{conf}"
                        vals[f"joint_over_all_gt_{kk}"] = _mean_sd([(((r.get("summary") or {}).get(sp, {}).get(c, {}) or {}).get("joint_success_over_all_gt", {}) or {}).get(kk) for r in res_list])
                agg[gk]["by_split"][sp][c] = vals
    outp = os.path.join(args.out_dir, "prenms_multiseed_aggregate.json")
    json.dump({"splits": splits, "groups": agg}, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("AGG ->", outp, flush=True)


if __name__ == "__main__":
    main()
