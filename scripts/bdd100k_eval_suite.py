# -*- coding: utf-8 -*-
"""Pre-registered BDD100K Day -> Night confirmatory BN intervention & Pre-NMS evaluation suite.

For one frozen checkpoint (`best.pt`), executes the complete pre-registered Phase C matrix:
  - Computes unlabeled luminance ratio `gamma_unlabeled = mean(calib_night) / mean(calib_day)`
    strictly on calibration pools (never touching test splits).
  - Single-pass multi-hook collection of exact BN input moments for independent single layers
    (`model.0.bn`, `model.1.bn`, `model.2.cv1.bn`); strict sequential collection for multi-layer
    (`early_exact`, `all_exact`).
  - Evaluates all 8 pre-registered BN interventions across 3 isolated test views:
      1. `id_test`            (real daytime — source retention)
      2. `id_test_synth_dark` (paired synthetic dark on daytime: fixed x0.55 & x_gamma_unlabeled)
      3. `venue_night`        (real natural night — independent OOD confirmation)
  - Calibration size sensitivity N in {8, 32, 128} (main N=32).
  - Pre-NMS raw detection-head diagnostics before and after `model.1.bn` / `model.2.cv1.bn`.
  - Optionally saves per-image predictions JSON for offline local 9950X bootstrap / TIDE analysis.
"""
from __future__ import annotations
import os, sys, gc, gzip, json, time, argparse, hashlib
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, sampling as S, evaluator as EV, external as X
from train_pilot import build_model, ground_truth_for, predict_and_eval
import bn_recalibration as BN
import bn_ablation as AB
import prenms_diagnostics as PN
from bn_safety_observables import exact_stats_multi_layer_single_pass


class DegradedVisageDataset(Dataset):
    """Eval-only dataset wrapper applying deterministic photometric scaling before letterbox."""
    def __init__(self, rows, dataset_root, condition_id, R, classes, annotation_loader=None, brightness_scale: float = 1.0):
        self.rows = sorted(rows, key=lambda r: r["image_id"])
        self.root = dataset_root
        self.condition_id = condition_id
        self.R = int(R)
        self.classes = list(classes)
        self.annotation_loader = annotation_loader
        self.brightness_scale = float(brightness_scale)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        p = os.path.join(self.root, r["relative_image_path"])
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(p)
        if abs(self.brightness_scale - 1.0) > 1e-6:
            bgr = np.clip(bgr.astype(np.float32) * self.brightness_scale, 0, 255).astype(np.uint8)
        t = S.sample_condition(bgr, self.condition_id, self.R)
        img = torch.from_numpy(np.ascontiguousarray(t / np.float32(255.0)))
        return {"img": img, "image_id": r["image_id"], "orig_hw": (int(float(r["height"])), int(float(r["width"])))}


class CachedTensorViewDataset(Dataset):
    """Pre-sampled uint8 (N,3,R,R) in-RAM view for exact bit-identical multi-intervention eval without re-decoding JPEGs."""
    def __init__(self, rows, dataset_root, condition_id, R, brightness_scale: float = 1.0, workers: int = 8):
        from concurrent.futures import ThreadPoolExecutor
        self.rows = sorted(rows, key=lambda r: r["image_id"])
        self.root = dataset_root
        self.condition_id = condition_id
        self.R = int(R)
        self.brightness_scale = float(brightness_scale)
        scale = self.brightness_scale

        def _load_one(r):
            p = os.path.join(self.root, r["relative_image_path"])
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(p)
            if abs(scale - 1.0) > 1e-6:
                bgr = np.clip(bgr.astype(np.float32) * scale, 0, 255).astype(np.uint8)
            return np.ascontiguousarray(S.sample_condition(bgr, self.condition_id, self.R), dtype=np.uint8)

        n = len(self.rows)
        arr = np.empty((n, 3, self.R, self.R), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for i, t in enumerate(ex.map(_load_one, self.rows)):
                arr[i] = t
        self.arr = torch.from_numpy(arr)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = self.arr[idx].to(torch.float32) / 255.0
        return {"img": img, "image_id": r["image_id"], "orig_hw": (int(float(r["height"])), int(float(r["width"])))}


class ScaledContentViewDataset(Dataset):
    """Zero-copy photometric view wrapping a cached uint8 Dataset (scales only unpadded content region, saves >12 GB RAM at R=640)."""
    def __init__(self, base_ds: CachedTensorViewDataset, brightness_scale: float, y0: int, y1: int, x0: int, x1: int):
        self.base_ds = base_ds
        self.scale = float(brightness_scale)
        self.y0, self.y1, self.x0, self.x1 = int(y0), int(y1), int(x0), int(x1)

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        r = self.base_ds.rows[idx]
        arr = self.base_ds.arr[idx].to(torch.float32)
        if abs(self.scale - 1.0) > 1e-6:
            arr[:, self.y0:self.y1, self.x0:self.x1] = torch.clamp(
                arr[:, self.y0:self.y1, self.x0:self.x1] * self.scale, 0.0, 255.0
            ).to(torch.uint8).to(torch.float32)
        img = arr / 255.0
        return {"img": img, "image_id": r["image_id"], "orig_hw": (int(float(r["height"])), int(float(r["width"])))}


def _build_view_pack(rows, condition_id, root, R, classes, annotation_loader,
                     brightness_scale=1.0, batch_size=64, workers=4,
                     base_pack=None, content_box=None):
    if base_pack is not None:
        imgs, gts = base_pack["imgs"], base_pack["gts"]
        y0, y1, x0, x1 = content_box
        ds = ScaledContentViewDataset(base_pack["ds"], brightness_scale, y0, y1, x0, x1)
    else:
        imgs, gts = ground_truth_for(rows, condition_id, root, R=R, classes=classes, annotation_loader=annotation_loader)
        ds = CachedTensorViewDataset(rows, root, condition_id, R, brightness_scale=brightness_scale, workers=max(4, workers))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=D.collate_eval, pin_memory=True)
    return {"loader": loader, "imgs": imgs, "gts": gts, "ds": ds}


def _collect_calib_tensors(rows, root, condition_id, R, classes, annotation_loader,
                           brightness_scale=1.0, workers=4):
    ds = CachedTensorViewDataset(rows, root, condition_id, R, brightness_scale=brightness_scale, workers=max(4, workers))
    return ds.arr.to(torch.float32) / 255.0


def _select_n(rows, n, seed):
    rows = sorted(rows, key=lambda r: r["image_id"])
    if n <= 0 or n >= len(rows):
        return rows
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(rows), size=n, replace=False).tolist())
    return [rows[i] for i in idx]


def _supported_macro(metrics: dict, supported_classes: list[str]) -> float:
    pc = metrics.get("per_class", {})
    vals = [pc[c]["AP50_95"] for c in supported_classes if c in pc and not np.isnan(pc[c]["AP50_95"])]
    return float(np.mean(vals)) if vals else float("nan")


def _apply_single_or_interp(model, base_state, layer_stats: dict[str, tuple[torch.Tensor, torch.Tensor]], alpha: float):
    model.load_state_dict(base_state)
    with torch.no_grad():
        for ln, (tm, tv) in layer_stats.items():
            mod = model.get_submodule(ln)
            sm = mod.running_mean.detach().clone()
            sv = mod.running_var.detach().clone()
            mod.running_mean.copy_((1.0 - alpha) * sm + alpha * tm.to(sm.device))
            mod.running_var.copy_((1.0 - alpha) * sv + alpha * tv.to(sv.device))


@torch.no_grad()
def _compute_sequential_stats(model, base_state, x_cal, device, layer_names, batch_size=64):
    model.load_state_dict(base_state)
    AB.recalibrate_exact(model, x_cal, device, layer_names, mode="mean_var", batch_size=batch_size)
    return {
        ln: (model.get_submodule(ln).running_mean.detach().cpu().clone(),
             model.get_submodule(ln).running_var.detach().cpu().clone())
        for ln in layer_names
    }


def _summarize_metrics(m: dict, supported_classes: list[str]):
    return {
        "AP50_95_macro": m["AP50_95_macro"],
        "AP50_95_macro_supported": _supported_macro(m, supported_classes),
        "AP50_macro": m["AP50_macro"],
        "AP75_macro": m["AP75_macro"],
        "n_gt": m["n_gt"],
        "n_dt": m["n_dt"],
        "per_class": m["per_class"],
        "per_class_area": m["per_class_area"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", default="bdd100k", choices=["antmoving", "tirod", "bdd100k"])
    ap.add_argument("--manifest_csv", default=None)
    ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None)
    ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--main_calib_size", type=int, default=32)
    ap.add_argument("--sens_calib_sizes", default="8,32,128")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--synth_fixed_scale", type=float, default=0.55)
    ap.add_argument("--skip_prenms", action="store_true")
    ap.add_argument("--save_preds_dir", default=None)
    ap.add_argument("--gzip_preds", action="store_true", help="compress saved prediction JSONs immediately to .json.gz (~6x smaller)")
    ap.add_argument("--limit_eval", type=int, default=0, help="debug smoke limit per eval split (0=full)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    cv2.setNumThreads(1)
    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    ck_path = os.path.join(run_dir, "best.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 320))
    cond = ck_args.get("condition", "rgb_full")
    seed_train = ck_args.get("seed", None)
    ds_cfg = X.resolve_dataset(
        args.dataset, ROOT,
        manifest_csv=args.manifest_csv, split_csv=args.split_csv,
        dataset_root=args.dataset_root, annotation_jsonl=args.annotation_jsonl,
    )
    classes = ds_cfg["classes"]
    ann_loader = ds_cfg["annotation_loader"]
    root = ds_cfg["dataset_root"]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(len(classes), ck_args.get("model_yaml", "yolo11n.yaml")).to(device)
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    model.load_state_dict(base_state)
    model.eval()

    rows_cal_day = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="calib_day")
    rows_cal_night = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="calib_night")
    rows_id = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="id_test")
    rows_night = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="venue_night")
    if args.limit_eval > 0:
        rows_id = rows_id[:args.limit_eval]
        rows_night = rows_night[:args.limit_eval]

    # Measure unlabeled content luminance ratio strictly on unpadded image region of calibration pools (256 images each)
    cal_day_probe = _select_n(rows_cal_day, min(256, len(rows_cal_day)), args.seed)
    cal_night_probe = _select_n(rows_cal_night, min(256, len(rows_cal_night)), args.seed)
    x_probe_day = _collect_calib_tensors(cal_day_probe, root, cond, R, classes, ann_loader, 1.0, args.workers)
    x_probe_night = _collect_calib_tensors(cal_night_probe, root, cond, R, classes, ann_loader, 1.0, args.workers)
    w0 = int(float(cal_day_probe[0]["width"])); h0 = int(float(cal_day_probe[0]["height"]))
    g0 = S.letterbox_geometry(w0, h0, R)
    y0, y1 = g0["pad_top"], R - g0["pad_bottom"]
    x0, x1 = g0["pad_left"], R - g0["pad_right"]
    day_content_mean = x_probe_day[:, :, y0:y1, x0:x1].mean().item()
    night_content_mean = x_probe_night[:, :, y0:y1, x0:x1].mean().item()
    gamma_unlabeled = float(np.clip(night_content_mean / max(day_content_mean, 1e-6), 0.15, 0.95))
    del x_probe_day, x_probe_night

    # Build reusable eval packs once per view (zero-copy scaled views reuse id_test uint8 buffer)
    id_pack = _build_view_pack(rows_id, cond, root, R, classes, ann_loader, 1.0, args.batch_size, args.workers)
    cbox = (y0, y1, x0, x1)
    views = {
        "id_test": id_pack,
        "id_test_synth_dark_055": _build_view_pack(rows_id, cond, root, R, classes, ann_loader, args.synth_fixed_scale, args.batch_size, args.workers, base_pack=id_pack, content_box=cbox),
        "id_test_synth_dark_unlab": _build_view_pack(rows_id, cond, root, R, classes, ann_loader, gamma_unlabeled, args.batch_size, args.workers, base_pack=id_pack, content_box=cbox),
        "venue_night": _build_view_pack(rows_night, cond, root, R, classes, ann_loader, 1.0, args.batch_size, args.workers),
    }

    # Determine supported classes (>=30 GT in both id_test and venue_night)
    id_gt_cnt = {c: 0 for c in classes}
    ni_gt_cnt = {c: 0 for c in classes}
    for g in views["id_test"]["gts"]:
        id_gt_cnt[g["class_name"]] += 1
    for g in views["venue_night"]["gts"]:
        ni_gt_cnt[g["class_name"]] += 1
    supported_classes = [c for c in classes if id_gt_cnt[c] >= 30 and ni_gt_cnt[c] >= 30]

    bns = BN.bn_layers(model)
    all_bn_names = [n for n, _ in bns]
    early_bn_names = [n for n, _ in bns if BN.is_early(n)]
    single_layers = ["model.0.bn", "model.1.bn", "model.2.cv1.bn"]

    # Main calibration pool (N = main_calib_size)
    cal_night_main = _select_n(rows_cal_night, args.main_calib_size, args.seed)
    cal_day_main = _select_n(rows_cal_day, args.main_calib_size, args.seed)
    x_night_main = _collect_calib_tensors(cal_night_main, root, cond, R, classes, ann_loader, 1.0, args.workers)
    x_synth055_main = _collect_calib_tensors(cal_day_main, root, cond, R, classes, ann_loader, args.synth_fixed_scale, args.workers)
    x_synthunlab_main = _collect_calib_tensors(cal_day_main, root, cond, R, classes, ann_loader, gamma_unlabeled, args.workers)

    # Single-pass multi-hook stats for independent single layers
    model.load_state_dict(base_state)
    st_night_single = exact_stats_multi_layer_single_pass(model, x_night_main, device, single_layers, args.batch_size)
    st_synth055_single = exact_stats_multi_layer_single_pass(model, x_synth055_main, device, single_layers, args.batch_size)
    st_synthunlab_single = exact_stats_multi_layer_single_pass(model, x_synthunlab_main, device, single_layers, args.batch_size)

    # Sequential multi-layer stats (early & all AdaBN)
    st_night_early = _compute_sequential_stats(model, base_state, x_night_main, device, early_bn_names, args.batch_size)
    st_night_all = _compute_sequential_stats(model, base_state, x_night_main, device, all_bn_names, args.batch_size)

    # Pre-registered intervention catalog
    interventions = [
        ("baseline", {}, 0.0),
        ("night_single_model0", {"model.0.bn": st_night_single["model.0.bn"]}, 1.0),
        ("night_single_model1", {"model.1.bn": st_night_single["model.1.bn"]}, 1.0),
        ("night_single_model2_cv1", {"model.2.cv1.bn": st_night_single["model.2.cv1.bn"]}, 1.0),
        ("night_interp_model1_a025", {"model.1.bn": st_night_single["model.1.bn"]}, 0.25),
        ("night_interp_model1_a050", {"model.1.bn": st_night_single["model.1.bn"]}, 0.50),
        ("night_interp_model1_a075", {"model.1.bn": st_night_single["model.1.bn"]}, 0.75),
        ("night_interp_model2_cv1_a025", {"model.2.cv1.bn": st_night_single["model.2.cv1.bn"]}, 0.25),
        ("night_interp_model2_cv1_a050", {"model.2.cv1.bn": st_night_single["model.2.cv1.bn"]}, 0.50),
        ("night_interp_model2_cv1_a075", {"model.2.cv1.bn": st_night_single["model.2.cv1.bn"]}, 0.75),
        ("night_early_exact", st_night_early, 1.0),
        ("night_all_exact_adabn", st_night_all, 1.0),
        ("synth055_single_model0", {"model.0.bn": st_synth055_single["model.0.bn"]}, 1.0),
        ("synth055_single_model1", {"model.1.bn": st_synth055_single["model.1.bn"]}, 1.0),
        ("synth055_single_model2_cv1", {"model.2.cv1.bn": st_synth055_single["model.2.cv1.bn"]}, 1.0),
        ("synth055_interp_model1_a050", {"model.1.bn": st_synth055_single["model.1.bn"]}, 0.50),
        ("synth055_interp_model2_cv1_a050", {"model.2.cv1.bn": st_synth055_single["model.2.cv1.bn"]}, 0.50),
        ("synthunlab_single_model1", {"model.1.bn": st_synthunlab_single["model.1.bn"]}, 1.0),
        ("synthunlab_single_model2_cv1", {"model.2.cv1.bn": st_synthunlab_single["model.2.cv1.bn"]}, 1.0),
        ("synthunlab_interp_model1_a050", {"model.1.bn": st_synthunlab_single["model.1.bn"]}, 0.50),
        ("synthunlab_interp_model2_cv1_a050", {"model.2.cv1.bn": st_synthunlab_single["model.2.cv1.bn"]}, 0.50),
    ]

    if args.save_preds_dir:
        os.makedirs(args.save_preds_dir, exist_ok=True)
    save_preds_names = {
        "baseline", "night_single_model1", "night_single_model2_cv1",
        "night_interp_model1_a050", "night_interp_model2_cv1_a050",
        "night_all_exact_adabn", "synth055_single_model1", "synthunlab_single_model1",
    }

    main_results = {}
    for name, lstats, alpha in interventions:
        _apply_single_or_interp(model, base_state, lstats, alpha)
        main_results[name] = {}
        for vname, pack in views.items():
            sp_path = None
            if args.save_preds_dir and name in save_preds_names and vname in ("id_test", "venue_night", "id_test_synth_dark_055"):
                sp_path = os.path.join(args.save_preds_dir, f"{name}__{vname}.json")
            m = predict_and_eval(
                model, rows_id if vname.startswith("id_test") else rows_night,
                cond, root, device, batch_size=args.batch_size, workers=args.workers,
                R=R, seed=seed_train, split=vname, ckpt_path=ck_path,
                save_preds=sp_path, eval_pack=pack, classes=classes,
            )
            if sp_path and args.gzip_preds and os.path.exists(sp_path):
                with open(sp_path, "rb") as fin, gzip.open(sp_path + ".gz", "wb", compresslevel=3) as fout:
                    while True:
                        buf = fin.read(4 << 20)
                        if not buf:
                            break
                        fout.write(buf)
                os.remove(sp_path)
            main_results[name][vname] = _summarize_metrics(m, supported_classes)
        print(f"[eval] {name:32s} id={main_results[name]['id_test']['AP50_95_macro_supported']*100:.2f} "
              f"s055={main_results[name]['id_test_synth_dark_055']['AP50_95_macro_supported']*100:.2f} "
              f"night={main_results[name]['venue_night']['AP50_95_macro_supported']*100:.2f}", flush=True)

    # Calibration size sensitivity N in {8, 32, 128} on night single-layer & interp a=0.50
    sens_results = {}
    main_equiv = {
        "model1_a100": "night_single_model1",
        "model1_a050": "night_interp_model1_a050",
        "model2_cv1_a100": "night_single_model2_cv1",
        "model2_cv1_a050": "night_interp_model2_cv1_a050",
    }
    for n_sz in [int(x) for x in args.sens_calib_sizes.split(",") if x.strip()]:
        if n_sz == args.main_calib_size:
            sens_results[str(n_sz)] = {
                tag: {vname: main_results[mkey][vname] for vname in ("id_test", "venue_night")}
                for tag, mkey in main_equiv.items()
            }
            print(f"[sens] N={n_sz} reused exact main_results", flush=True)
            continue
        cal_sub = _select_n(rows_cal_night, n_sz, args.seed)
        x_sub = _collect_calib_tensors(cal_sub, root, cond, R, classes, ann_loader, 1.0, args.workers)
        model.load_state_dict(base_state)
        st_sub = exact_stats_multi_layer_single_pass(model, x_sub, device, single_layers, args.batch_size)
        sens_results[str(n_sz)] = {}
        for tag, ln, alpha in [
            ("model1_a100", "model.1.bn", 1.0),
            ("model1_a050", "model.1.bn", 0.5),
            ("model2_cv1_a100", "model.2.cv1.bn", 1.0),
            ("model2_cv1_a050", "model.2.cv1.bn", 0.5),
        ]:
            _apply_single_or_interp(model, base_state, {ln: st_sub[ln]}, alpha)
            sens_results[str(n_sz)][tag] = {}
            for vname in ("id_test", "venue_night"):
                m = predict_and_eval(
                    model, rows_id if vname == "id_test" else rows_night,
                    cond, root, device, batch_size=args.batch_size, workers=args.workers,
                    R=R, seed=seed_train, split=vname, ckpt_path=ck_path,
                    eval_pack=views[vname], classes=classes,
                )
                sens_results[str(n_sz)][tag][vname] = _summarize_metrics(m, supported_classes)
        print(f"[sens] N={n_sz} done", flush=True)

    # Free cached eval view tensors before spawning Pre-NMS DataLoader workers
    del views, id_pack
    gc.collect()

    # Pre-NMS diagnostics before & after model.1.bn / model.2.cv1.bn
    prenms_out = {}
    if not args.skip_prenms:
        for tag, lstats, alpha in [
            ("baseline", {}, 0.0),
            ("night_single_model1", {"model.1.bn": st_night_single["model.1.bn"]}, 1.0),
            ("night_single_model2_cv1", {"model.2.cv1.bn": st_night_single["model.2.cv1.bn"]}, 1.0),
        ]:
            _apply_single_or_interp(model, base_state, lstats, alpha)
            prenms_out[tag] = {}
            for sp_name, sp_rows in [("id_test", rows_id), ("venue_night", rows_night)]:
                recs_pn = PN.run(model, sp_rows, sp_name, cond, R, device,
                                 batch_size=args.batch_size, workers=args.workers,
                                 model_name=tag, classes=classes, dataset_root=root, annotation_loader=ann_loader)
                prenms_out[tag][sp_name] = PN.summarize(recs_pn, classes=classes).get(sp_name, {})

    payload = {
        "run": args.run,
        "dataset": args.dataset,
        "R": R,
        "condition": cond,
        "seed_train": seed_train,
        "seed_calib": args.seed,
        "main_calib_size": args.main_calib_size,
        "synth_fixed_scale": args.synth_fixed_scale,
        "gamma_unlabeled_night_over_day": gamma_unlabeled,
        "supported_classes_ge30_both": supported_classes,
        "gt_counts_id_test": id_gt_cnt,
        "gt_counts_venue_night": ni_gt_cnt,
        "calib_night_ids_sha256": hashlib.sha256("\n".join(r["image_id"] for r in cal_night_main).encode()).hexdigest(),
        "calib_day_ids_sha256": hashlib.sha256("\n".join(r["image_id"] for r in cal_day_main).encode()).hexdigest(),
        "main_results": main_results,
        "calib_size_sensitivity": sens_results,
        "prenms_summary": prenms_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"DONE bdd100k_eval_suite in {payload['elapsed_sec']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
