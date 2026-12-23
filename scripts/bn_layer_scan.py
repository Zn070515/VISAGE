# -*- coding: utf-8 -*-
"""Uniform single-BN-layer sensitivity scan.

Collects exact input activation mean/variance for every BatchNorm2d layer in one calibration
forward pass (base/source model), then for each layer independently sets that layer's running
mean/var to the calibration moments and evaluates on the fixed group-disjoint venue subset.
"""
import os, sys, json, argparse, hashlib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D, evaluator as EV, external as X
from train_pilot import build_model, ground_truth_for, build_eval_pack, TirodAnnotationLoader, CLASSES
import bn_recalibration as BN
import bn_ablation as AB


@torch.no_grad()
def collect_bn_stats(model, x_cal, bn_names, device):
    stats = {n: {"sum": None, "sumsq": None, "count": 0} for n in bn_names}
    handles = []
    def make_hook(nm):
        def hook(m, inp, out):
            x = inp[0].detach().double()
            s = x.sum(dim=(0, 2, 3)).cpu(); ss = (x * x).sum(dim=(0, 2, 3)).cpu()
            st = stats[nm]
            if st["sum"] is None:
                st["sum"] = s; st["sumsq"] = ss
            else:
                st["sum"] += s; st["sumsq"] += ss
            st["count"] += int(x.shape[0] * x.shape[2] * x.shape[3])
        return hook
    for n in bn_names:
        handles.append(model.get_submodule(n).register_forward_hook(make_hook(n)))
    model.eval()
    for i in range(0, x_cal.shape[0], 64):
        model(x_cal[i:i + 64].to(device))
    for h in handles:
        h.remove()
    out = {}
    for n, st in stats.items():
        mean = st["sum"] / max(st["count"], 1)
        var = torch.clamp(st["sumsq"] / max(st["count"], 1) - mean * mean, min=1e-12)
        out[n] = (mean.float(), var.float())
    return out


@torch.no_grad()
def eval_with_tensors(model, img_tensor, imgs, gts, device, classes, batch_size=64, conf=0.001, iou=0.7, max_det=300, R=160):
    from ultralytics.utils.nms import non_max_suppression
    model.eval()
    dts = []
    for i in range(0, img_tensor.shape[0], batch_size):
        x = img_tensor[i:i + batch_size].to(device)
        out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        dets = non_max_suppression(out, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=len(classes))
        for j, det in enumerate(dets):
            imid = imgs[i + j]["image_id"]
            if det is None or len(det) == 0:
                continue
            for row in det.detach().cpu().numpy():
                x1, y1, x2, y2, score, cls = row[:6]
                x1 = float(np.clip(x1, 0, R)); x2 = float(np.clip(x2, 0, R))
                y1 = float(np.clip(y1, 0, R)); y2 = float(np.clip(y2, 0, R))
                if x2 <= x1 or y2 <= y1:
                    continue
                dts.append({"image_id": imid, "class_name": classes[int(cls)], "bbox_xyxy": [x1, y1, x2, y2], "score": float(score)})
    return EV.evaluate_coco(imgs, gts, dts, max_dets=max_det, difficult_ignore=False, classes=classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--condition", default=None)
    ap.add_argument("--dataset", default=None, choices=["antmoving", "tirod"])
    ap.add_argument("--split", default="venue_exploratory")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--calib_frac", type=float, default=0.5)
    ap.add_argument("--calib_size", type=int, default=128)
    ap.add_argument("--calib_sampling", default="prefix", choices=["prefix", "random"], help="prefix = historical group-sorted first-N slice; random = seeded uniform sample (matches bn_ablation.py)")
    ap.add_argument("--manifest_csv", default=None); ap.add_argument("--split_csv", default=None)
    ap.add_argument("--dataset_root", default=None); ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--model_yaml", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    ck_args = ck.get("args", {}) or {}
    R = int(ck_args.get("imgsz", 160))
    cond = args.condition or ck_args.get("condition", "rgb_full")
    dataset = args.dataset or ck_args.get("dataset", "antmoving")
    if dataset == "tirod":
        manifest_csv = args.manifest_csv or os.path.join(ROOT, "deliverables/tirod_manifest.csv")
        split_csv = args.split_csv or os.path.join(ROOT, "deliverables/tirod_split.csv")
        dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "TiROD"))
        annotation_jsonl = args.annotation_jsonl or os.path.join(ROOT, "deliverables/tirod_annotations.jsonl")
        ds_classes = list(X.TIROD_CLASSES); annotation_loader = TirodAnnotationLoader(annotation_jsonl)
    else:
        manifest_csv = args.manifest_csv or os.path.join(ROOT, "deliverables/data_manifest.csv")
        split_csv = args.split_csv or os.path.join(ROOT, "deliverables/split_candidate.csv")
        dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))
        ds_classes = list(CLASSES); annotation_loader = None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = D.load_split_manifest(manifest_csv, split_csv, split_value=args.split)
    cal_all, ev, _, _ = BN.split_groups(rows, split_csv, seed=args.seed, calib_frac=args.calib_frac)
    ev = sorted(ev, key=lambda r: r["image_id"])  # align with VisageDataset internal sort and ground_truth_for order
    if args.calib_size and args.calib_size < len(cal_all):
        if args.calib_sampling == "random":
            cal, _ = AB.select_calib_rows(cal_all, args.calib_size, seed=args.seed)
        else:
            cal = cal_all[:args.calib_size]
    else:
        cal = cal_all
    x_cal = AB.collect_tensors(cal, cond, R, dataset_root=dataset_root, classes=ds_classes, annotation_loader=annotation_loader)
    # eval tensors
    eval_ds = D.VisageDataset(ev, dataset_root, cond, train=False, R=R, classes=ds_classes, annotation_loader=annotation_loader)
    img_tensor = torch.stack([eval_ds[i]["img"] for i in range(len(eval_ds))], 0)
    imgs, gts = ground_truth_for(ev, cond, dataset_root, R=R, classes=ds_classes, annotation_loader=annotation_loader)
    import train_pilot as _TP
    _old = _TP.CLASSES
    try:
        _TP.CLASSES = list(ds_classes)
        model = build_model(len(ds_classes), args.model_yaml or ck_args.get("model_yaml") or "yolo11n.yaml").to(device)
    finally:
        _TP.CLASSES = _old
    base_state = {k: v.detach().clone() for k, v in ck["model"].items()}
    model.load_state_dict(base_state)
    bns = BN.bn_layers(model)
    bn_names = [n for n, _ in bns]
    stats = collect_bn_stats(model, x_cal, bn_names, device)
    # baseline
    mb = eval_with_tensors(model, img_tensor, imgs, gts, device, ds_classes, R=R)
    _hash = lambda rs: hashlib.sha256("\n".join(sorted(str(r["image_id"]) for r in rs)).encode()).hexdigest()
    out = {"run": args.run, "dataset": dataset, "condition": cond, "split": args.split, "R": R, "n_calib": len(cal),
           "calib_sampling": args.calib_sampling, "calib_image_ids_sha256": _hash(cal), "eval_image_ids_sha256": _hash(ev),
           "n_eval": len(ev), "baseline": {"AP50_95_macro": mb["AP50_95_macro"],
             "per_class": {c: mb["per_class"][c]["AP50_95"] for c in ds_classes if mb["per_class"][c]["n_gt"] > 0}},
           "layers": {}}
    print("baseline", round(mb["AP50_95_macro"], 4), flush=True)
    for ln in bn_names:
        model.load_state_dict(base_state)
        mod = model.get_submodule(ln)
        mean, var = stats[ln]
        with torch.no_grad():
            mod.running_mean.copy_(mean.to(mod.running_mean.device))
            mod.running_var.copy_(var.to(mod.running_var.device))
        m = eval_with_tensors(model, img_tensor, imgs, gts, device, ds_classes, R=R)
        out["layers"][ln] = {"AP50_95_macro": m["AP50_95_macro"],
                             "per_class": {c: m["per_class"][c]["AP50_95"] for c in ds_classes if m["per_class"][c]["n_gt"] > 0}}
        pk = "bear_white" if "bear_white" in m["per_class"] else (list(m["per_class"].keys())[0] if m["per_class"] else None)
        print(ln, round(m["AP50_95_macro"], 4),
              "white" if "bear_white" in m["per_class"] else pk,
              round(m["per_class"]["bear_white"]["AP50_95"], 4) if "bear_white" in m["per_class"] else "",
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
