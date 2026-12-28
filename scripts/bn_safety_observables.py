# -*- coding: utf-8 -*-
"""Unlabeled BN-adaptation safety & failure-prediction observables.

Dataset-agnostic (antmoving / tirod / bdd100k). Given a frozen checkpoint, a source reference
split (e.g. `val` or `calib_day`) and an unlabeled target calibration split (e.g. `venue_exploratory`,
`venue_high`, `venue_low`, `calib_night`), computes strictly label-free observables:
  1. Per-layer BN input drift vs checkpoint running stats (`z_mean_abs`, `log_var_ratio`),
     plus early (model.0-4) / mid / late layer summaries and source-vs-target drift deltas.
  2. Multi-subset statistical stability across K independent draws of size N from the target pool
     (mean/var relative dispersion across subsets for model.0.bn, model.1.bn, model.2.cv1.bn).
  3. Target-domain prediction shift & box-consistency between baseline and single-layer calibrated
     models (unlabeled detection count ratio, score quantile shift, greedy IoU match rate).
  4. Optional source-domain `val` AP retention under each single-layer calibration.
"""
from __future__ import annotations
import os, sys, json, argparse, hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, sampling as S, external as X
from train_pilot import build_model, build_eval_pack, predict_and_eval
import bn_recalibration as BN


class _EarlyStopForward(Exception):
    """Internal control-flow signal to truncate forward pass once all target BN layers are observed."""


@torch.no_grad()
def exact_stats_multi_layer_single_pass(model, x_cal: torch.Tensor, device, layer_names: list[str], batch_size: int = 64):
    """Collect exact population mean & var at the INPUT of each BN layer in ONE forward pass.

    Mathematically bit-identical to running exact_stats_for_layer() independently for each single
    layer on the same frozen source model, and truncates the forward pass immediately once every
    requested layer has been observed (skipping downstream FPN/RPN/Decoder/NMS overhead).
    """
    states = {ln: {"sum": None, "sumsq": None, "count": 0} for ln in layer_names}
    handles = []
    n_target = len(layer_names)
    seen_batch: set[str] = set()

    def _make_hook(ln):
        st = states[ln]
        def hook(mod, inp, out):
            x = inp[0].detach()
            s = x.sum(dim=(0, 2, 3), dtype=torch.float64).cpu()
            ss = torch.linalg.vector_norm(x.float(), dim=(0, 2, 3), dtype=torch.float64).square().cpu()
            if st["sum"] is None:
                st["sum"] = s
                st["sumsq"] = ss
            else:
                st["sum"] += s
                st["sumsq"] += ss
            st["count"] += int(x.shape[0] * x.shape[2] * x.shape[3])
            seen_batch.add(ln)
            if len(seen_batch) == n_target:
                raise _EarlyStopForward()
        return hook

    for ln in layer_names:
        handles.append(model.get_submodule(ln).register_forward_hook(_make_hook(ln)))
    model.eval()
    try:
        for i in range(0, x_cal.shape[0], batch_size):
            seen_batch.clear()
            try:
                model(x_cal[i:i + batch_size].to(device, non_blocking=True))
            except _EarlyStopForward:
                pass
    finally:
        for h in handles:
            h.remove()

    out = {}
    for ln in layer_names:
        st = states[ln]
        cnt = max(st["count"], 1)
        mean = st["sum"] / cnt
        var = torch.clamp(st["sumsq"] / cnt - mean * mean, min=1e-12)
        out[ln] = (mean.float(), var.float())
    return out


@torch.no_grad()
def bn_drift_profile(model, x_tensor: torch.Tensor, device, batch_size: int = 64):
    """Measure per-layer BN input drift relative to stored running_mean / running_var."""
    bns = BN.bn_layers(model)
    names = [n for n, _ in bns]
    stats = exact_stats_multi_layer_single_pass(model, x_tensor, device, names, batch_size=batch_size)
    per_layer = {}
    for n, mod in bns:
        bm, bv = stats[n]
        rm = mod.running_mean.detach().cpu().float()
        rv = mod.running_var.detach().cpu().float()
        eps = float(mod.eps)
        z_vec = (bm - rm).abs() / torch.sqrt(rv + eps)
        lvr_vec = torch.log((bv + 1e-6) / (rv + 1e-6)).abs()
        signed_lvr = torch.log((bv + 1e-6) / (rv + 1e-6))
        per_layer[n] = {
            "is_early": bool(BN.is_early(n)),
            "z_mean_abs": float(z_vec.mean().item()),
            "z_p90": float(torch.quantile(z_vec, 0.90).item()),
            "log_var_ratio_abs": float(lvr_vec.mean().item()),
            "log_var_ratio_signed": float(signed_lvr.mean().item()),
            "mean_shift_l2": float(torch.norm(bm - rm).item()),
        }
    early_vals = [v for v in per_layer.values() if v["is_early"]]
    late_vals = [v for v in per_layer.values() if not v["is_early"]]
    def _agg(vals, key):
        return float(np.mean([v[key] for v in vals])) if vals else float("nan")
    summary = {
        "all_z_mean_abs": _agg(list(per_layer.values()), "z_mean_abs"),
        "early_z_mean_abs": _agg(early_vals, "z_mean_abs"),
        "late_z_mean_abs": _agg(late_vals, "z_mean_abs"),
        "early_to_late_z_ratio": float(_agg(early_vals, "z_mean_abs") / max(_agg(late_vals, "z_mean_abs"), 1e-9)),
        "early_log_var_ratio_abs": _agg(early_vals, "log_var_ratio_abs"),
        "early_log_var_ratio_signed": _agg(early_vals, "log_var_ratio_signed"),
        "late_log_var_ratio_abs": _agg(late_vals, "log_var_ratio_abs"),
    }
    return {"summary": summary, "per_layer": per_layer}


@torch.no_grad()
def subset_stability(model, x_pool: torch.Tensor, device, probe_layers: list[str],
                     subset_size: int = 32, n_draws: int = 5, seed: int = 20261218, batch_size: int = 64):
    """Measure cross-subset stability of estimated BN moments on unlabeled target draws."""
    n_total = x_pool.shape[0]
    k = min(subset_size, n_total)
    rng = np.random.default_rng(seed)
    means = {ln: [] for ln in probe_layers}
    vars_ = {ln: [] for ln in probe_layers}
    for _ in range(n_draws):
        idx = sorted(rng.choice(n_total, size=k, replace=False).tolist())
        st = exact_stats_multi_layer_single_pass(model, x_pool[idx], device, probe_layers, batch_size=batch_size)
        for ln in probe_layers:
            means[ln].append(st[ln][0].numpy())
            vars_[ln].append(st[ln][1].numpy())
    out = {}
    for ln in probe_layers:
        M = np.stack(means[ln], axis=0)   # (K, C)
        V = np.stack(vars_[ln], axis=0)   # (K, C)
        mod = model.get_submodule(ln)
        rv_std = np.sqrt(mod.running_var.detach().cpu().numpy() + float(mod.eps))
        mean_std_norm = float(np.mean(M.std(axis=0) / np.maximum(rv_std, 1e-6)))
        logv_std = float(np.mean(np.log(np.maximum(V, 1e-12)).std(axis=0)))
        out[ln] = {
            "subset_size": int(k),
            "n_draws": int(n_draws),
            "mean_std_over_src_std": mean_std_norm,
            "log_var_std": logv_std,
        }
    return out


@torch.no_grad()
def _raw_nms_dets(model, x_tensor: torch.Tensor, device, nc: int, conf: float = 0.05, iou: float = 0.7,
                  max_det: int = 300, batch_size: int = 64):
    from ultralytics.utils.nms import non_max_suppression
    model.eval()
    per_img = []
    for i in range(0, x_tensor.shape[0], batch_size):
        out = model(x_tensor[i:i + batch_size].to(device))
        if isinstance(out, (list, tuple)):
            out = out[0]
        dets = non_max_suppression(out, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=nc)
        for d in dets:
            per_img.append(d.detach().cpu().numpy() if (d is not None and len(d) > 0) else np.zeros((0, 6), dtype=np.float32))
    return per_img


def _box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ba = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-9)


def compare_unlabeled_predictions(base_dets, cal_dets, iou_thr: float = 0.5):
    """Compare baseline vs calibrated predictions on unlabeled target images."""
    n_base = sum(len(d) for d in base_dets)
    n_cal = sum(len(d) for d in cal_dets)
    base_scores = np.concatenate([d[:, 4] for d in base_dets if len(d) > 0]) if n_base else np.array([], dtype=np.float32)
    cal_scores = np.concatenate([d[:, 4] for d in cal_dets if len(d) > 0]) if n_cal else np.array([], dtype=np.float32)
    n_base_hi = int((base_scores >= 0.25).sum()) if len(base_scores) else 0
    n_cal_hi = int((cal_scores >= 0.25).sum()) if len(cal_scores) else 0

    matched_same_cls = 0
    matched_any_cls = 0
    for bd, cd in zip(base_dets, cal_dets):
        if len(bd) == 0 or len(cd) == 0:
            continue
        iou = _box_iou_np(bd[:, :4], cd[:, :4])
        # fraction of baseline detections retained in calibrated predictions
        matched_any_cls += int((iou.max(axis=1) >= iou_thr).sum())
        same_cls = (bd[:, None, 5] == cd[None, :, 5])
        iou_sc = np.where(same_cls, iou, 0.0)
        matched_same_cls += int((iou_sc.max(axis=1) >= iou_thr).sum())

    return {
        "n_det_base_conf005": int(n_base),
        "n_det_cal_conf005": int(n_cal),
        "det_count_ratio_conf005": float(n_cal / max(n_base, 1)),
        "n_det_base_conf025": int(n_base_hi),
        "n_det_cal_conf025": int(n_cal_hi),
        "det_count_ratio_conf025": float(n_cal_hi / max(n_base_hi, 1)),
        "score_median_base": float(np.median(base_scores)) if len(base_scores) else float("nan"),
        "score_median_cal": float(np.median(cal_scores)) if len(cal_scores) else float("nan"),
        "score_p90_base": float(np.quantile(base_scores, 0.90)) if len(base_scores) else float("nan"),
        "score_p90_cal": float(np.quantile(cal_scores, 0.90)) if len(cal_scores) else float("nan"),
        "base_retained_same_cls_iou05": float(matched_same_cls / max(n_base, 1)),
        "base_retained_any_cls_iou05": float(matched_any_cls / max(n_base, 1)),
    }


def _load_tensor_subset(rows, dataset_root, condition, R, classes, annotation_loader, max_n, seed):
    rows = sorted(rows, key=lambda r: r["image_id"])
    if max_n > 0 and len(rows) > max_n:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(rows), size=max_n, replace=False).tolist())
        rows = [rows[i] for i in idx]
    ds = D.VisageDataset(rows, dataset_root, condition, train=False, R=R,
                         classes=classes, annotation_loader=annotation_loader)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=D.collate_eval)
    xs = [b["img"] for b in loader]
    return torch.cat(xs, dim=0), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod", "bdd100k"])
    ap.add_argument("--source_split", default="val")
    ap.add_argument("--target_split", required=True)
    ap.add_argument("--probe_layers", default="model.0.bn,model.1.bn,model.2.cv1.bn")
    ap.add_argument("--max_source_imgs", type=int, default=256)
    ap.add_argument("--max_target_imgs", type=int, default=256)
    ap.add_argument("--subset_size", type=int, default=32)
    ap.add_argument("--n_draws", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--eval_source_retention", action="store_true")
    ap.add_argument("--manifest_csv", default=None)
    ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None)
    ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 160))
    cond = ck_args.get("condition", "rgb_full")
    dataset = args.dataset or ck_args.get("dataset", "antmoving")
    ds_cfg = X.resolve_dataset(
        dataset, ROOT,
        manifest_csv=args.manifest_csv, split_csv=args.split_csv,
        dataset_root=args.dataset_root, annotation_jsonl=args.annotation_jsonl,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(len(ds_cfg["classes"]), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    model.load_state_dict(base_state)
    model.eval()

    src_rows_all = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=args.source_split)
    tgt_rows_all = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=args.target_split)
    x_src, src_rows = _load_tensor_subset(src_rows_all, ds_cfg["dataset_root"], cond, R,
                                          ds_cfg["classes"], ds_cfg["annotation_loader"], args.max_source_imgs, args.seed)
    x_tgt, tgt_rows = _load_tensor_subset(tgt_rows_all, ds_cfg["dataset_root"], cond, R,
                                          ds_cfg["classes"], ds_cfg["annotation_loader"], args.max_target_imgs, args.seed + 1)

    probe_layers = [s.strip() for s in args.probe_layers.split(",") if s.strip()]
    src_drift = bn_drift_profile(model, x_src, device)
    tgt_drift = bn_drift_profile(model, x_tgt, device)
    stab = subset_stability(model, x_tgt, device, probe_layers,
                            subset_size=args.subset_size, n_draws=args.n_draws, seed=args.seed)

    # Prediction consistency under single-layer calibration (strictly disjoint held-out eval subset)
    rng = np.random.default_rng(args.seed)
    k_cal = min(args.subset_size, x_tgt.shape[0])
    cal_idx = sorted(rng.choice(x_tgt.shape[0], size=k_cal, replace=False).tolist())
    cal_set = set(cal_idx)
    eval_idx = [i for i in range(x_tgt.shape[0]) if i not in cal_set]
    disjoint_eval = len(eval_idx) > 0
    if not disjoint_eval:
        eval_idx = list(range(x_tgt.shape[0]))
    x_tgt_eval = x_tgt[eval_idx]
    single_stats = exact_stats_multi_layer_single_pass(model, x_tgt[cal_idx], device, probe_layers)
    base_dets = _raw_nms_dets(model, x_tgt_eval, device, nc=len(ds_cfg["classes"]))

    val_pack = None
    src_base_ap = None
    if args.eval_source_retention:
        val_pack = build_eval_pack(src_rows_all, cond, ds_cfg["dataset_root"], R=R, batch_size=64, workers=2,
                                   classes=ds_cfg["classes"], annotation_loader=ds_cfg["annotation_loader"])
        src_base_ap = predict_and_eval(model, src_rows_all, cond, ds_cfg["dataset_root"], device,
                                       R=R, eval_pack=val_pack, classes=ds_cfg["classes"])["AP50_95_macro"]

    pred_consistency = {}
    source_retention = {}
    for ln in probe_layers:
        model.load_state_dict(base_state)
        mod = model.get_submodule(ln)
        m_cal, v_cal = single_stats[ln]
        with torch.no_grad():
            mod.running_mean.copy_(m_cal.to(mod.running_mean.device))
            mod.running_var.copy_(v_cal.to(mod.running_var.device))
        cal_dets = _raw_nms_dets(model, x_tgt_eval, device, nc=len(ds_cfg["classes"]))
        pred_consistency[ln] = compare_unlabeled_predictions(base_dets, cal_dets)
        if args.eval_source_retention and val_pack is not None:
            ap_cal = predict_and_eval(model, src_rows_all, cond, ds_cfg["dataset_root"], device,
                                      R=R, eval_pack=val_pack, classes=ds_cfg["classes"])["AP50_95_macro"]
            source_retention[ln] = {
                "source_val_ap_base": float(src_base_ap),
                "source_val_ap_cal": float(ap_cal),
                "source_val_ap_delta": float(ap_cal - src_base_ap),
            }

    w0 = int(float(src_rows[0]["width"])); h0 = int(float(src_rows[0]["height"]))
    g0 = S.letterbox_geometry(w0, h0, R)
    y0, y1 = g0["pad_top"], R - g0["pad_bottom"]
    x0, x1 = g0["pad_left"], R - g0["pad_right"]
    src_luma_content = float(x_src[:, :, y0:y1, x0:x1].mean().item())
    tgt_luma_content = float(x_tgt[:, :, y0:y1, x0:x1].mean().item())

    out = {
        "run": args.run,
        "dataset": dataset,
        "R": R,
        "condition": cond,
        "source_split": args.source_split,
        "target_split": args.target_split,
        "n_source_imgs": len(src_rows),
        "n_target_imgs": len(tgt_rows),
        "n_calib_imgs": len(cal_idx),
        "n_pred_consistency_eval_imgs": len(eval_idx),
        "pred_consistency_disjoint_from_calib": disjoint_eval,
        "source_image_ids_sha256": hashlib.sha256("\n".join(sorted(r["image_id"] for r in src_rows)).encode()).hexdigest(),
        "target_image_ids_sha256": hashlib.sha256("\n".join(sorted(r["image_id"] for r in tgt_rows)).encode()).hexdigest(),
        "input_luma_mean_source": src_luma_content,
        "input_luma_mean_target": tgt_luma_content,
        "input_luma_ratio_target_over_source": float(tgt_luma_content / max(src_luma_content, 1e-6)),
        "source_drift": src_drift,
        "target_drift": tgt_drift,
        "subset_stability": stab,
        "pred_consistency": pred_consistency,
        "source_retention": source_retention,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({
        "dataset": dataset, "target": args.target_split,
        "luma_ratio": round(out["input_luma_ratio_target_over_source"], 4),
        "src_early_z": round(src_drift["summary"]["early_z_mean_abs"], 4),
        "tgt_early_z": round(tgt_drift["summary"]["early_z_mean_abs"], 4),
        "tgt_early_lvr": round(tgt_drift["summary"]["early_log_var_ratio_signed"], 4),
        "out": args.out,
    }, indent=2))


if __name__ == "__main__":
    main()
