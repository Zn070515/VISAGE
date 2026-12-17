# -*- coding: utf-8 -*-
"""VISAGE P2 pilot trainer: YOLO11n (random init) + explicit-tensor adapter + independent COCO-style evaluator.

Uses official Ultralytics DetectionModel / v8DetectionLoss (TAL assigner, DFL) but NOT its
YOLODataset/Format/augmentation pipeline (which would BGR->RGB flip and HSV-jitter the sampled tensors).
All conditions share one recipe; venue is never used for checkpoint selection.
"""
import argparse, os, sys, time, json, random, hashlib, datetime, types
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
from visage import sampling as S
from visage import data as D
from visage import evaluator as EV

CLASSES = D.CLASSES


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(nc=5):
    from ultralytics.nn.tasks import DetectionModel
    model = DetectionModel("yolo11n.yaml", ch=3, nc=nc, verbose=False)
    model.args = types.SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, nbs=64)
    model.names = {i: c for i, c in enumerate(CLASSES)}
    model.nc = nc
    return model


def make_loader(rows, dataset_root, condition_id, batch_size, workers, train, hflip, seed, R=160):
    ds = D.VisageDataset(rows, dataset_root, condition_id, train=train, hflip=hflip if train else 0.0, seed=seed, R=R)
    collate = D.collate_train if train else D.collate_eval
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers, collate_fn=collate,
                          pin_memory=False, drop_last=False, persistent_workers=False)


def ground_truth_for(rows, condition_id, root, R=160):
    imgs, gts, rows_info = [], [], []
    for r in rows:
        W, H = int(float(r["width"])), int(float(r["height"]))
        xml_path = os.path.join(root, os.path.splitext(r["relative_image_path"])[0] + ".xml")
        objs = D.parse_voc_objects(xml_path, W, H)
        geom = S.letterbox(np.zeros((H, W, 3), np.uint8), R)[1]
        imgs.append({"image_id": r["image_id"], "width": R, "height": R})
        rows_info.append(("img", r["image_id"], float(R), float(R)))
        for (cid, x1, y1, x2, y2, diff) in objs:
            b = S.boxes_to_letterbox(np.array([[x1, y1, x2, y2]], dtype=np.float64), geom)[0]
            gts.append({"image_id": r["image_id"], "class_name": CLASSES[cid], "bbox_xyxy": b.tolist(), "difficult": diff})
    return imgs, gts


@torch.no_grad()
def predict_and_eval(model, rows, condition_id, root, device, batch_size=64, workers=4,
                     conf=0.001, iou=0.7, max_det=300, difficult_ignore=False, save_preds=None, R=160, seed=None, split=None, ckpt_path=None):
    from ultralytics.utils.nms import non_max_suppression
    imgs, gts = ground_truth_for(rows, condition_id, root, R=R)
    ds = D.VisageDataset(rows, root, condition_id, train=False, R=R)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=D.collate_eval, pin_memory=False)
    model.eval()
    dts = []
    for batch in loader:
        im = batch["img"].to(device)
        out = model(im)
        if isinstance(out, (list, tuple)):
            out = out[0]
        dets = non_max_suppression(out, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=len(CLASSES))
        for img_id, det in zip(batch["image_id"], dets):
            if det is None or len(det) == 0:
                continue
            d = det.detach().cpu().numpy()
            for row in d:
                x1, y1, x2, y2, score, cls = row[:6]
                x1 = float(np.clip(x1, 0, R)); x2 = float(np.clip(x2, 0, R))
                y1 = float(np.clip(y1, 0, R)); y2 = float(np.clip(y2, 0, R))
                if x2 <= x1 or y2 <= y1:
                    continue
                dts.append({"image_id": img_id, "class_name": CLASSES[int(cls)], "bbox_xyxy": [x1, y1, x2, y2], "score": float(score)})
    metrics = EV.evaluate_coco(imgs, gts, dts, max_dets=max_det, difficult_ignore=difficult_ignore)
    if save_preds:
        with open(save_preds, "w", encoding="utf-8") as f:
            ck_sha = hashlib.sha256(open(ckpt_path, "rb").read()).hexdigest() if ckpt_path and os.path.exists(ckpt_path) else None
            json.dump({"condition": condition_id, "split": split, "seed": seed, "R": R, "checkpoint_path": ckpt_path, "checkpoint_sha256": ck_sha,
                       "difficult_ignore": difficult_ignore, "conf_thres": conf, "nms_iou": iou, "max_det": max_det, "n_dt": len(dts), "metrics": metrics, "predictions": dts}, f)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=S.CONDITION_IDS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=160)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--split_csv", "--split", dest="split_csv", default=os.path.join(ROOT_DIR, "deliverables", "split_candidate.csv"))
    ap.add_argument("--data-version", dest="data_version", default=None)
    ap.add_argument("--split-sha256", dest="split_sha256", default=None)
    ap.add_argument("--manifest_csv", default=os.path.join(ROOT_DIR, "deliverables", "data_manifest.csv"))
    ap.add_argument("--dataset_root", default=os.environ.get("VISAGE_DATA_ROOT", "data/AntMoving_Dataset_Clean"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.937)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--warmup_epochs", type=float, default=3.0)
    ap.add_argument("--hflip", type=float, default=0.5)
    ap.add_argument("--eval_every", type=int, default=1)
    ap.add_argument("--eval_conf", type=float, default=0.001)
    ap.add_argument("--eval_iou", type=float, default=0.7)
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--grad_clip", type=float, default=10.0)
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--limit_val", type=int, default=0)
    ap.add_argument("--eval_splits", default="val,id_test,venue_exploratory")
    args = ap.parse_args()
    if int(args.imgsz) % 32 != 0 or int(args.imgsz) < 64:
        raise SystemExit("imgsz must be a multiple of 32 for YOLO11n strides [8,16,32] (e.g. 128/160/224/320).")
    if args.condition != "rgb_full" and int(args.imgsz) != 160:
        raise SystemExit("Only rgb_full supports non-160 imgsz in the resolution probe; channel-budget conditions are defined at R=160.")
    if args.split_sha256:
        got = hashlib.sha256("\n".join(f"{a}\t{b}" for a, b in sorted(zip(
            __import__("pandas").read_csv(args.split_csv).image_id, __import__("pandas").read_csv(args.split_csv).split))).encode()).hexdigest()
        if got != args.split_sha256:
            raise SystemExit(f"split sha256 mismatch: got {got} expected {args.split_sha256}")
    if args.data_version:
        dvp = os.path.join(ROOT_DIR, "deliverables", "data_version.json")
        dv = json.load(open(dvp, encoding="utf-8"))
        if dv.get("data_version") != args.data_version:
            raise SystemExit(f"data version mismatch: {args.data_version} vs {dv.get('data_version')}")
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.jsonl")
    set_seed(args.seed)
    dstr = str(args.device).strip().lower()
    if dstr == "cpu":
        device = torch.device("cpu")
    elif dstr.isdigit():
        if not torch.cuda.is_available():
            raise SystemExit("CUDA device requested but CUDA is unavailable")
        device = torch.device("cuda", int(dstr))
    elif dstr == "cuda" or dstr.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA device requested but CUDA is unavailable")
        idx = 0 if dstr == "cuda" else int(dstr.split(":")[1])
        device = torch.device("cuda", idx)
    else:
        raise SystemExit(f"unsupported --device {args.device!r}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print("device", device, "condition", args.condition, "seed", args.seed, "torch", torch.__version__, flush=True)

    rows_train = D.load_split_manifest(args.manifest_csv, args.split_csv, split_value="train")
    rows_val = D.load_split_manifest(args.manifest_csv, args.split_csv, split_value="val")
    if args.limit_train: rows_train = rows_train[:args.limit_train]
    if args.limit_val: rows_val = rows_val[:args.limit_val]
    ds_tr, loader_tr = make_loader(rows_train, args.dataset_root, args.condition, args.batch, args.workers, True, args.hflip, args.seed, R=args.imgsz)

    model = build_model(len(CLASSES)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("params", n_params, "train", len(rows_train), "val", len(rows_val), flush=True)

    g_w, g_b = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if p.ndim <= 1 or name.endswith(".bias") or "bn" in name.lower():
            g_b.append(p)
        else:
            g_w.append(p)
    opt = torch.optim.SGD([{"params": g_w, "weight_decay": args.weight_decay},
                           {"params": g_b, "weight_decay": 0.0}],
                          lr=args.lr0, momentum=args.momentum, nesterov=True)
    def lf(e):
        base = max(1.0 - e / max(args.epochs, 1), 0.0) * (1.0 - args.lrf) + args.lrf
        warm = min(1.0, (e + 1) / args.warmup_epochs) if args.warmup_epochs > 0 else 1.0
        return base * warm
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lf)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    def _sha(path):
        try:
            return hashlib.sha256(open(path, "rb").read()).hexdigest()
        except Exception:
            return None
    src_hashes = {n: _sha(os.path.join(ROOT_DIR, *p)) for n, p in {
        "sampling.py": ("src", "visage", "sampling.py"), "data.py": ("src", "visage", "data.py"),
        "evaluator.py": ("src", "visage", "evaluator.py"), "train_pilot.py": ("scripts", "train_pilot.py")}.items()}
    cfg = {k: v for k, v in vars(args).items()}
    cfg.update({"params": int(n_params), "classes": CLASSES, "torch": torch.__version__, "cuda": torch.version.cuda,
                "amp": False, "tf32_matmul_allow": bool(torch.backends.cuda.matmul.allow_tf32),
                "tf32_cudnn_allow": bool(torch.backends.cudnn.allow_tf32),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "src_sha256": src_hashes, "git_commit": None,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "device_actual": str(device),
                "train_n": len(rows_train), "val_n": len(rows_val), "started": datetime.datetime.now().isoformat(timespec="seconds")})
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    best_ap = -1.0; best_epoch = -1; t_start = time.time()
    peak_mem = 0.0
    for epoch in range(args.epochs):
        ds_tr.set_epoch(epoch)
        model.train()
        tl = 0.0; nb = 0; t_ep = time.time()
        for batch in loader_tr:
            imgs = batch["img"].to(device, non_blocking=True).float()
            # adapter already /255; no further normalization
            target = {"img": imgs, "cls": batch["cls"].to(device), "bboxes": batch["bboxes"].to(device), "batch_idx": batch["batch_idx"].to(device)}
            opt.zero_grad(set_to_none=True)
            preds = model(target["img"])
            loss, items = model.loss(target, preds)
            loss = loss.sum()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tl += float(loss.detach().cpu()); nb += 1
        lr_used = float(opt.param_groups[0]["lr"])
        sched.step()
        if device.type == "cuda":
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / (1024 ** 2))
        rec = {"epoch": epoch, "train_loss": tl / max(nb, 1), "lr": lr_used, "sec": round(time.time() - t_ep, 2)}
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            val_metrics = predict_and_eval(model, rows_val, args.condition, args.dataset_root, device, batch_size=max(args.batch, 64),
                                           workers=args.workers, conf=args.eval_conf, iou=args.eval_iou, max_det=args.max_det,
                                           difficult_ignore=False, R=args.imgsz, seed=args.seed, split="val")
            rec["val_AP50_95"] = val_metrics["AP50_95_macro"]; rec["val_AP50"] = val_metrics["AP50_macro"]
            rec["val_per_class"] = {c: val_metrics["per_class"][c]["AP50_95"] for c in CLASSES}
            ck = {"model": model.state_dict(), "epoch": epoch, "condition": args.condition, "seed": args.seed, "val_AP50_95": val_metrics["AP50_95_macro"], "args": cfg}
            torch.save(ck, os.path.join(args.out, "last.pt"))
            if val_metrics["AP50_95_macro"] > best_ap:
                best_ap = val_metrics["AP50_95_macro"]; best_epoch = epoch
                torch.save(ck, os.path.join(args.out, "best.pt"))
            rec["best_AP50_95"] = best_ap; rec["best_epoch"] = best_epoch
            print(json.dumps(rec, ensure_ascii=False), flush=True)
        else:
            print(json.dumps(rec, ensure_ascii=False), flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # final evaluations with best checkpoint on val, id_test and venue_exploratory (selection used val only)
    best_path = os.path.join(args.out, "best.pt") if os.path.exists(os.path.join(args.out, "best.pt")) else os.path.join(args.out, "last.pt")
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    final = {"best_epoch": int(best_epoch), "best_val_AP50_95": float(best_ap), "train_seconds": round(time.time() - t_start, 2),
             "peak_gpu_mem_mb": round(peak_mem, 1), "best_checkpoint": os.path.basename(best_path), "evaluations": {}}
    eval_splits = [x.strip() for x in args.eval_splits.split(",") if x.strip()]
    for split_name in eval_splits:
        rs = D.load_split_manifest(args.manifest_csv, args.split_csv, split_value=split_name)
        for diff_ignore in ([False, True] if split_name == "val" else [False, True]):
            m = predict_and_eval(model, rs, args.condition, args.dataset_root, device, batch_size=max(args.batch, 64),
                                 workers=args.workers, conf=args.eval_conf, iou=args.eval_iou, max_det=args.max_det,
                                 difficult_ignore=diff_ignore, R=args.imgsz, seed=args.seed, split=split_name, ckpt_path=best_path,
                                 save_preds=os.path.join(args.out, f"preds_{split_name}_{'diffignore' if diff_ignore else 'primary'}.json"))
            final["evaluations"][f"{split_name}|{'diffignore' if diff_ignore else 'primary'}"] = m
    with open(os.path.join(args.out, "metrics_final.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print("FINAL", json.dumps({"best_epoch": best_epoch, "best_val_AP50_95": best_ap, "train_seconds": final["train_seconds"],
                               **{k: v["AP50_95_macro"] for k, v in final["evaluations"].items() if k.endswith("|primary")}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
