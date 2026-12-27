# -*- coding: utf-8 -*-
"""Cross-family detector trainer for VISAGE (Faster R-CNN R50-FPN-v2 & RT-DETR-L).

Protocol-locked to `scripts/train_pilot.py`:
  - Uses exact VISAGE splits (`resolve_dataset` + `VisageDataset`), `/255.0` explicit tensors,
    no framework HSV/mosaic augmentation, only `hflip=0.5` (+ optional photometric aug).
  - Selects `best.pt` strictly on `val` COCO AP50:95 (`maxDets=300`, `conf=0.001`, `iou=0.7`).
  - Uses BF16 AMP on CUDA (no GradScaler needed, exact FP32 dynamic range for DETR/RPN).
"""
from __future__ import annotations

import argparse
import atexit
import datetime
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from visage import data as D
from visage import evaluator as EV
from visage.cross_family import (
    FAMILY_SPECS,
    batch_to_frcnn_inputs,
    build_cross_family_model,
    infer_dets_list_adapter,
)
from visage.external import SUPPORTED_DATASETS, resolve_dataset
from train_pilot import build_eval_pack, make_loader, set_seed


def _atomic_torch_save(obj: dict, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _resolve_u8_cache(args: argparse.Namespace, ds_cfg: dict, rows_train: list[dict]) -> str | None:
    """Resolve or build a bit-identical uint8 (N, 3, R, R) memmap cache for photometric='none'.

    Note: VisageDataset reads `np.array(self._cache[pos], dtype=np.float32, copy=True)` and divides
    by 255.0 — mathematically bit-identical whether the backing memmap stores uint8 or float32,
    while using 4x less RAM/disk (12.3 GB vs 49.2 GB for BDD100K R=640).
    """
    if not args.u8_cache_dir or args.photometric != "none" or args.limit_train:
        return None
    from concurrent.futures import ThreadPoolExecutor
    import cv2
    from visage import sampling as S

    os.makedirs(args.u8_cache_dir, exist_ok=True)
    path = os.path.join(args.u8_cache_dir, f"{args.dataset}_{args.condition}_train_R{args.imgsz}_u8.npy")
    meta_path = path + ".json"
    rows_sorted = sorted(rows_train, key=lambda r: r["image_id"])
    # Verify symmetric horizontal padding (required by VisageDataset cached hflip invariance)
    if args.hflip > 0:
        for _r in rows_sorted:
            _g = S.letterbox_geometry(int(float(_r["width"])), int(float(_r["height"])), int(args.imgsz))
            if _g["pad_left"] != _g["pad_right"]:
                print(f"[CACHE] Asymmetric h-pad detected on {args.dataset}; falling back to on-the-fly decoding.", flush=True)
                return None
    if os.path.exists(path) and os.path.exists(meta_path):
        meta = json.load(open(meta_path, encoding="utf-8"))
        if meta.get("n") == len(rows_sorted):
            return path

    lock_path = path + ".lock"
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            if os.path.exists(path) and os.path.exists(meta_path):
                return path
            time.sleep(2.0)

    tmp_path = path + f".tmp.{os.getpid()}.npy"
    try:
        if os.path.exists(path) and os.path.exists(meta_path):
            return path
        n = len(rows_sorted)
        R = int(args.imgsz)
        print(f"[CACHE] Building bit-identical uint8 memmap {path} ({n} x 3 x {R} x {R})...", flush=True)
        t_c = time.time()
        arr = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(n, 3, R, R))
        ds_root = ds_cfg["dataset_root"]
        cond = args.condition

        def _dec(item):
            i, r = item
            bgr = cv2.imread(os.path.join(ds_root, r["relative_image_path"]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(r["relative_image_path"])
            return i, S.sample_condition(bgr, cond, R).astype(np.uint8)

        with ThreadPoolExecutor(max_workers=16) as tp:
            for i, img_u8 in tp.map(_dec, enumerate(rows_sorted)):
                arr[i] = img_u8
        arr.flush()
        del arr
        os.replace(tmp_path, path)
        meta = {"dataset": args.dataset, "condition": cond, "R": R, "dtype": "uint8", "n": n,
                "row_ids": [r["image_id"] for r in rows_sorted]}
        with open(meta_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(meta_path + ".tmp", meta_path)
        print(f"[CACHE] Ready {path} ({os.path.getsize(path)/1e9:.2f} GB) in {time.time()-t_c:.1f}s", flush=True)
        return path
    finally:
        for p in (tmp_path, lock_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    family: str,
    eval_pack: dict,
    classes: list[str],
    R: int,
    device: torch.device,
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 300,
) -> dict:
    model.eval()
    dts = []
    for batch in eval_pack["loader"]:
        xb = batch["img"]
        dets_list = infer_dets_list_adapter(
            model, family, xb, R=R, nc=len(classes), device=device,
            conf=conf, iou=iou, max_det=max_det, batch_size=xb.shape[0],
        )
        for img_id, arr in zip(batch["image_id"], dets_list):
            for row in arr:
                x1, y1, x2, y2, score, cls = row[:6]
                dts.append({
                    "image_id": img_id,
                    "class_name": classes[int(round(cls))],
                    "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    "score": float(score),
                })
    return EV.evaluate_coco(
        eval_pack["imgs"], eval_pack["gts"], dts,
        max_dets=max_det, difficult_ignore=False, classes=classes,
    )


def build_optimizer(
    model: torch.nn.Module,
    family: str,
    lr: float,
    backbone_lr_mult: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if family in ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t", "retinanet_r50_v2", "fcos_r50"):
            is_bb = name.startswith("backbone.body.")
        elif family == "rtdetr_l":
            # HGNetV2 backbone is model.0 .. model.9; hybrid encoder/decoder is model.10+
            top_idx = int(name.split(".")[1]) if name.startswith("model.") and name.split(".")[1].isdigit() else 99
            is_bb = top_idx <= 9
        else:
            is_bb = False

        no_decay = (p.ndim <= 1) or name.endswith(".bias") or ("bn" in name.lower()) or ("norm" in name.lower())
        if is_bb and no_decay:
            bb_nodecay.append(p)
        elif is_bb:
            bb_decay.append(p)
        elif no_decay:
            hd_nodecay.append(p)
        else:
            hd_decay.append(p)

    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay})
    if bb_nodecay:
        groups.append({"params": bb_nodecay, "lr": lr * backbone_lr_mult, "weight_decay": 0.0})
    if hd_decay:
        groups.append({"params": hd_decay, "lr": lr, "weight_decay": weight_decay})
    if hd_nodecay:
        groups.append({"params": hd_nodecay, "lr": lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["fasterrcnn_r50_v2", "fasterrcnn_convnext_t", "retinanet_r50_v2", "fcos_r50", "rtdetr_l", "yolo11m", "yolo11n"])
    ap.add_argument("--dataset", required=True, choices=list(SUPPORTED_DATASETS))
    ap.add_argument("--condition", default="rgb_full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval_batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--backbone_lr_mult", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=float, default=1.0)
    ap.add_argument("--grad_clip", type=float, default=None)
    ap.add_argument("--hflip", type=float, default=0.5)
    ap.add_argument("--photometric", default="none", choices=["none", "brightness"])
    ap.add_argument("--amp_mode", default="bf16", choices=["fp32", "bf16"])
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--init_weights", default=None)
    ap.add_argument("--u8_cache_dir", default=None, help="Optional uint8 memmap cache dir for zero-decode training (photometric=none only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow_overwrite", action="store_true")
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--limit_val", type=int, default=0)
    args = ap.parse_args()

    # Family-specific well-tested defaults
    if args.lr is None:
        if args.family in ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t", "retinanet_r50_v2", "fcos_r50"):
            args.lr = 1.5e-4
        elif args.family == "rtdetr_l":
            args.lr = 2.0e-4
        else:
            args.lr = 5.0e-4
    if args.backbone_lr_mult is None:
        if args.family in ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t", "retinanet_r50_v2", "fcos_r50"):
            args.backbone_lr_mult = 0.5
        elif args.family == "rtdetr_l":
            args.backbone_lr_mult = 0.2
        else:
            args.backbone_lr_mult = 1.0
    if args.grad_clip is None:
        args.grad_clip = 1.0 if args.family == "rtdetr_l" else 10.0

    out_abs = os.path.abspath(args.out)
    os.makedirs(out_abs, exist_ok=True)
    if os.path.exists(os.path.join(out_abs, "best.pt")) and not args.allow_overwrite:
        print(f"[SKIP] {out_abs}/best.pt already exists (pass --allow_overwrite to retrain).", flush=True)
        return

    lock_path = os.path.join(out_abs, ".run.lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        raise SystemExit(f"Locked: {lock_path}")
    atexit.register(lambda: os.path.exists(lock_path) and os.remove(lock_path))

    set_seed(args.seed)
    # Use fast cuDNN/TF32 for heavy 30-44M models on RTX 4090 (deterministic seed still set)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ds_cfg = resolve_dataset(args.dataset, ROOT_DIR)
    classes = list(ds_cfg["classes"])
    nc = len(classes)
    ann_loader = ds_cfg["annotation_loader"]

    rows_train = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="train")
    rows_val = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="val")
    if args.limit_train:
        rows_train = rows_train[:args.limit_train]
    if args.limit_val:
        rows_val = rows_val[:args.limit_val]

    epoch_shm = None
    epoch_shm_name = None
    if args.workers > 0:
        from multiprocessing import shared_memory
        epoch_shm_name = f"visage_cf_{os.getpid()}_{args.seed}_{int(time.time() * 1000) % 1000000}"
        epoch_shm = shared_memory.SharedMemory(name=epoch_shm_name, create=True, size=4)

    ds_tr, loader_tr = make_loader(
        rows_train, ds_cfg["dataset_root"], args.condition,
        args.batch, args.workers, True, args.hflip, args.seed,
        R=args.imgsz, photometric=args.photometric,
        epoch_shm_name=epoch_shm_name,
        cache_npy_path=_resolve_u8_cache(args, ds_cfg, rows_train),
        classes=classes, annotation_loader=ann_loader,
    )
    val_eval_pack = build_eval_pack(
        rows_val, args.condition, ds_cfg["dataset_root"],
        R=args.imgsz, batch_size=args.eval_batch, workers=args.workers,
        classes=classes, annotation_loader=ann_loader,
    )

    init_w = args.init_weights
    if init_w is None and args.family == "rtdetr_l":
        init_w = os.path.join(ROOT_DIR, "work", "pretrained", "rtdetr-l.pt")
    elif init_w is None and args.family == "yolo11m":
        init_w = os.path.join(ROOT_DIR, "work", "pretrained", "yolo11m.pt")
    elif init_w is None and args.family == "yolo11n":
        init_w = os.path.join(ROOT_DIR, "work", "pretrained", "yolo11n.pt")

    model, init_info = build_cross_family_model(
        family=args.family, nc=nc, imgsz=args.imgsz, classes=classes,
        pretrained=True, init_weights=init_w,
    )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[TRAIN] family={args.family} dataset={args.dataset} R={args.imgsz} seed={args.seed} "
        f"epochs={args.epochs} batch={args.batch} lr={args.lr} bb_mult={args.backbone_lr_mult} "
        f"params={n_params/1e6:.2f}M train={len(rows_train)} val={len(rows_val)}",
        flush=True,
    )

    opt = build_optimizer(model, args.family, args.lr, args.backbone_lr_mult, args.weight_decay)
    total_steps = max(len(loader_tr) * args.epochs, 1)
    warmup_steps = int(round(len(loader_tr) * args.warmup_epochs))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    use_bf16 = (args.amp_mode == "bf16" and device.type == "cuda")

    cfg_dump = {
        **vars(args),
        "params": int(n_params),
        "classes": classes,
        "init_info": init_info,
        "family_spec": FAMILY_SPECS[args.family],
        "train_n": len(rows_train),
        "val_n": len(rows_val),
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(out_abs, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_dump, f, indent=2)

    log_path = os.path.join(out_abs, "train_log.jsonl")
    best_ap = -1.0
    best_epoch = -1
    global_step = 0
    t_start = time.time()

    try:
        for ep in range(args.epochs):
            t_ep = time.time()
            ds_tr.set_epoch(ep)
            if epoch_shm is not None:
                epoch_shm.buf[:4].cast("i")[0] = ep
            model.train()
            loss_sum = 0.0
            n_steps = 0

            for batch in loader_tr:
                opt.zero_grad(set_to_none=True)
                if args.family in ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t", "retinanet_r50_v2", "fcos_r50"):
                    images, targets = batch_to_frcnn_inputs(batch, args.imgsz, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        loss_dict = model(images, targets)
                        loss = sum(loss_dict.values())
                elif args.family in ("rtdetr_l", "yolo11m", "yolo11n"):
                    # Skip completely empty-GT batches if any occur
                    if batch["cls"].numel() == 0:
                        continue
                    b_in = {
                        "img": batch["img"].to(device, non_blocking=True),
                        "batch_idx": batch["batch_idx"].to(device, non_blocking=True).float(),
                        "cls": batch["cls"].to(device, non_blocking=True),
                        "bboxes": batch["bboxes"].to(device, non_blocking=True),
                    }
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        loss_vec, _ = model(b_in)
                        loss = loss_vec.sum()
                else:
                    raise ValueError(args.family)

                if not torch.isfinite(loss):
                    print(f"  [WARN] non-finite loss at ep={ep} step={n_steps}: {loss.item()}", flush=True)
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    global_step += 1
                    continue

                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                sched.step()
                loss_sum += float(loss.item())
                n_steps += 1
                global_step += 1

            train_loss = loss_sum / max(n_steps, 1)
            do_eval = ((ep + 1) % args.eval_every == 0) or (ep == args.epochs - 1)
            val_ap = None
            val_ap50 = None
            if do_eval:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                m_val = evaluate_split(model, args.family, val_eval_pack, classes, args.imgsz, device)
                val_ap = float(m_val["AP50_95_macro"]) * 100.0
                val_ap50 = float(m_val["AP50_macro"]) * 100.0
                if val_ap > best_ap:
                    best_ap = val_ap
                    best_epoch = ep
                    _atomic_torch_save({
                        "family": args.family,
                        "nc": nc,
                        "classes": classes,
                        "args": vars(args),
                        "epoch": ep,
                        "best_ap": best_ap,
                        "val_metrics": m_val,
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    }, os.path.join(out_abs, "best.pt"))

            ep_sec = time.time() - t_ep
            rec = {
                "epoch": ep,
                "train_loss": round(train_loss, 4),
                "lr": round(opt.param_groups[-1]["lr"], 7),
                "val_ap50_95_pct": round(val_ap, 2) if val_ap is not None else None,
                "val_ap50_pct": round(val_ap50, 2) if val_ap50 is not None else None,
                "best_ap_pct": round(best_ap, 2) if best_ap >= 0 else None,
                "ep_sec": round(ep_sec, 1),
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            vstr = f"val_AP={val_ap:.2f}% (AP50={val_ap50:.2f}%)" if val_ap is not None else "val=skip"
            print(
                f"  ep {ep+1:02d}/{args.epochs:02d} | loss={train_loss:.4f} | {vstr} | "
                f"best={best_ap:.2f}%@{best_epoch+1} | {ep_sec:.1f}s",
                flush=True,
            )

        done_meta = {
            "done": True,
            "family": args.family,
            "dataset": args.dataset,
            "seed": args.seed,
            "epochs": args.epochs,
            "best_ap": best_ap,
            "best_epoch": best_epoch,
            "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        }
        with open(os.path.join(out_abs, "done.json"), "w", encoding="utf-8") as f:
            json.dump(done_meta, f, indent=2)
        print(
            f"[DONE] {args.family} {args.dataset} s{args.seed}: best val AP={best_ap:.2f}% "
            f"(ep {best_epoch+1}) in {(time.time()-t_start)/60.0:.1f} min -> {out_abs}",
            flush=True,
        )
    finally:
        if epoch_shm is not None:
            try:
                epoch_shm.close()
                epoch_shm.unlink()
            except Exception:
                pass


if __name__ == "__main__":
    main()
