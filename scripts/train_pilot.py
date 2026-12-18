# -*- coding: utf-8 -*-
"""VISAGE P2 pilot trainer: YOLO11n (random init) + explicit-tensor adapter + independent COCO-style evaluator.

Uses official Ultralytics DetectionModel / v8DetectionLoss (TAL assigner, DFL) but NOT its
YOLODataset/Format/augmentation pipeline (which would BGR->RGB flip and HSV-jitter the sampled tensors).
All conditions share one recipe; venue is never used for checkpoint selection.
"""
import argparse, os, sys, time, json, random, hashlib, datetime, types, atexit, subprocess
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
from visage import sampling as S
from visage import data as D
from visage import evaluator as EV
from visage.external import TIROD_CLASSES

CLASSES = D.CLASSES


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_rng_state(device=None):
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def restore_rng_state(st):
    if not st:
        return
    if st.get("torch") is not None:
        torch.set_rng_state(st["torch"].detach().cpu().to(torch.uint8))
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.detach().cpu().to(torch.uint8) for t in st["cuda"]])
    if st.get("numpy") is not None:
        np.random.set_state(st["numpy"])
    if st.get("python") is not None:
        random.setstate(st["python"])


def _atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _git_info():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT_DIR, text=True, stderr=subprocess.DEVNULL).strip())
        return sha, dirty
    except Exception:
        return None, None


class TirodAnnotationLoader:
    """Picklable annotation loader for DataLoader workers (loads JSONL lazily per process)."""
    def __init__(self, annotation_jsonl):
        self.annotation_jsonl = annotation_jsonl
        self._ann_map = None

    def __getstate__(self):
        return {"annotation_jsonl": self.annotation_jsonl}

    def __setstate__(self, state):
        self.annotation_jsonl = state["annotation_jsonl"]
        self._ann_map = None

    def _load(self):
        if self._ann_map is None:
            m = {}
            with open(self.annotation_jsonl, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        o = json.loads(line)
                        m[o["image_id"]] = o
            self._ann_map = m

    def __call__(self, r, class_to_id):
        self._load()
        rec = self._ann_map.get(r["image_id"])
        if rec is None:
            raise KeyError(f"TiROD annotation missing for image_id {r['image_id']}")
        W, H = int(float(r["width"])), int(float(r["height"]))
        out = []
        for ob in rec["objects"]:
            nm = ob["class_name"]
            if nm not in class_to_id:
                raise ValueError(f"unknown TiROD class {nm!r}")
            x1, y1, x2, y2 = [float(v) for v in ob["bbox_xyxy"]]
            if not (x2 > x1 and y2 > y1 and 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
                continue
            out.append((class_to_id[nm], x1, y1, x2, y2, int(ob.get("difficult", 0))))
        return out


def build_model(nc=5, yaml_path="yolo11n.yaml"):
    from ultralytics.nn.tasks import DetectionModel
    model = DetectionModel(yaml_path, ch=3, nc=nc, verbose=False)
    model.args = types.SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, nbs=64)
    model.names = {i: c for i, c in enumerate(CLASSES)}
    model.nc = nc
    return model


def make_loader(rows, dataset_root, condition_id, batch_size, workers, train, hflip, seed, R=160, photometric="none", epoch_shm_name=None, cache_npy_path=None, classes=None, annotation_loader=None):
    ds = D.VisageDataset(rows, dataset_root, condition_id, train=train, hflip=hflip if train else 0.0, seed=seed, R=R, photometric=photometric, epoch_shm_name=epoch_shm_name, cache_npy_path=cache_npy_path, classes=classes, annotation_loader=annotation_loader)
    collate = D.collate_train if train else D.collate_eval
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers, collate_fn=collate,
                          pin_memory=(workers > 0), drop_last=False, persistent_workers=(workers > 0))


def ground_truth_for(rows, condition_id, root, R=160, classes=None, annotation_loader=None):
    classes = list(classes) if classes is not None else list(CLASSES)
    c2i = {c: i for i, c in enumerate(classes)}
    imgs, gts, rows_info = [], [], []
    for r in rows:
        W, H = int(float(r["width"])), int(float(r["height"]))
        if annotation_loader is not None:
            objs = annotation_loader(r, c2i)
        else:
            xml_path = os.path.join(root, os.path.splitext(r["relative_image_path"])[0] + ".xml")
            objs = D.parse_voc_objects(xml_path, W, H, classes=classes)
        geom = S.letterbox_geometry(W, H, R)
        imgs.append({"image_id": r["image_id"], "width": R, "height": R})
        rows_info.append(("img", r["image_id"], float(R), float(R)))
        for (cid, x1, y1, x2, y2, diff) in objs:
            b = S.boxes_to_letterbox(np.array([[x1, y1, x2, y2]], dtype=np.float64), geom)[0]
            gts.append({"image_id": r["image_id"], "class_name": classes[cid], "bbox_xyxy": b.tolist(), "difficult": diff})
    return imgs, gts


def build_eval_pack(rows, condition_id, root, R=160, batch_size=64, workers=4, classes=None, annotation_loader=None):
    imgs, gts = ground_truth_for(rows, condition_id, root, R=R, classes=classes, annotation_loader=annotation_loader)
    ds = D.VisageDataset(rows, root, condition_id, train=False, R=R, classes=classes, annotation_loader=annotation_loader)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=D.collate_eval, pin_memory=False)
    return {"loader": loader, "imgs": imgs, "gts": gts}


@torch.no_grad()
def predict_and_eval(model, rows, condition_id, root, device, batch_size=64, workers=4,
                     conf=0.001, iou=0.7, max_det=300, difficult_ignore=False, save_preds=None, R=160, seed=None, split=None, ckpt_path=None, eval_pack=None, classes=None):
    from ultralytics.utils.nms import non_max_suppression
    classes = list(classes) if classes is not None else list(CLASSES)
    if eval_pack is None:
        eval_pack = build_eval_pack(rows, condition_id, root, R=R, batch_size=batch_size, workers=workers, classes=classes)
    loader = eval_pack["loader"]; imgs = eval_pack["imgs"]; gts = eval_pack["gts"]
    model.eval()
    dts = []
    for batch in loader:
        im = batch["img"].to(device)
        out = model(im)
        if isinstance(out, (list, tuple)):
            out = out[0]
        dets = non_max_suppression(out, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=len(classes))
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
                dts.append({"image_id": img_id, "class_name": classes[int(cls)], "bbox_xyxy": [x1, y1, x2, y2], "score": float(score)})
    metrics = EV.evaluate_coco(imgs, gts, dts, max_dets=max_det, difficult_ignore=difficult_ignore, classes=classes)
    if save_preds:
        with open(save_preds, "w", encoding="utf-8") as f:
            ck_sha = hashlib.sha256(open(ckpt_path, "rb").read()).hexdigest() if ckpt_path and os.path.exists(ckpt_path) else None
            json.dump({"condition": condition_id, "split": split, "seed": seed, "R": R, "checkpoint_path": ckpt_path, "checkpoint_sha256": ck_sha,
                       "difficult_ignore": difficult_ignore, "conf_thres": conf, "nms_iou": iou, "max_det": max_det, "n_dt": len(dts), "metrics": metrics, "predictions": dts}, f)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=S.CONDITION_IDS)
    ap.add_argument("--dataset", default="antmoving", choices=["antmoving", "tirod"])
    ap.add_argument("--model_yaml", default="yolo11n.yaml", help="Ultralytics detection model yaml (e.g. yolo11n.yaml, yolov8n.yaml)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=160)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--split_csv", "--split", dest="split_csv", default=None)
    ap.add_argument("--data-version", dest="data_version", default=None)
    ap.add_argument("--split-sha256", dest="split_sha256", default=None)
    ap.add_argument("--manifest_csv", default=None)
    ap.add_argument("--annotation_jsonl", default=None)
    ap.add_argument("--dataset_root", default=None)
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
    ap.add_argument("--eval_splits", default=None)
    ap.add_argument("--allow_overwrite", action="store_true", help="allow writing into a non-empty output directory")
    ap.add_argument("--photometric", default="none", choices=["none", "brightness", "contrast", "chroma", "combined"])
    ap.add_argument("--amp_mode", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--channels_last", action="store_true")
    ap.add_argument("--cache_dir", default=None, help="optional memmap cache dir for training tensors (no photometric aug)")
    ap.add_argument("--resume", default=None, help="resume training from a saved checkpoint (model/optimizer/scheduler/RNG/scaler)")
    ap.add_argument("--init_weights", default=None, help="optional pretrained checkpoint for partial weight init (e.g. yolo11n.pt; backbone/neck loaded, class-head mismatches skipped)")
    ap.add_argument("--tf32_matmul", action=argparse.BooleanOptionalAction, default=False, help="allow TF32 matmul (default: off for FP32 reference)")
    ap.add_argument("--tf32_cudnn", action=argparse.BooleanOptionalAction, default=True, help="allow cuDNN TF32 (default: on, matching historical reference runs; use --no-tf32_cudnn for strict FP32)")
    args = ap.parse_args()
    if args.dataset == "tirod":
        args.manifest_csv = args.manifest_csv or os.path.join(ROOT_DIR, "deliverables", "tirod_manifest.csv")
        args.split_csv = args.split_csv or os.path.join(ROOT_DIR, "deliverables", "tirod_split.csv")
        args.dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", "data/TiROD")
        args.annotation_jsonl = args.annotation_jsonl or os.path.join(ROOT_DIR, "deliverables", "tirod_annotations.jsonl")
        dataset_classes = list(TIROD_CLASSES)
    else:
        args.manifest_csv = args.manifest_csv or os.path.join(ROOT_DIR, "deliverables", "data_manifest.csv")
        args.split_csv = args.split_csv or os.path.join(ROOT_DIR, "deliverables", "split_candidate.csv")
        args.dataset_root = args.dataset_root or os.environ.get("VISAGE_DATA_ROOT", "data/AntMoving_Dataset_Clean")
        dataset_classes = list(D.CLASSES)
    globals()["CLASSES"] = dataset_classes
    if args.eval_splits is None:
        args.eval_splits = ("val,id_test,venue_high,venue_low,venue_fog,venue_rain" if args.dataset == "tirod"
                            else "val,id_test,venue_exploratory")
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32_matmul)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32_cudnn)
    torch.set_float32_matmul_precision("high" if args.tf32_matmul else "highest")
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
        dvname = "tirod_data_version.json" if args.dataset == "tirod" else "data_version.json"
        dvp = os.path.join(ROOT_DIR, "deliverables", dvname)
        dv = json.load(open(dvp, encoding="utf-8"))
        if dv.get("data_version") != args.data_version:
            raise SystemExit(f"data version mismatch: {args.data_version} vs {dv.get('data_version')}")
        recorded = dv.get("files_sha256") or {}
        check_paths = {"manifest": args.manifest_csv, "split": args.split_csv}
        if args.dataset == "tirod":
            check_paths["annotations"] = args.annotation_jsonl
        for _k, _p in check_paths.items():
            if _k in recorded and os.path.exists(_p):
                _got = hashlib.sha256(open(_p, "rb").read()).hexdigest()
                if _got != recorded[_k]:
                    raise SystemExit(f"data identity mismatch for {_k}: file {_p} sha256 {_got} != recorded {recorded[_k]}")
    out_abs = os.path.abspath(args.out)
    parent = os.path.dirname(out_abs)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.exists(out_abs) and any(os.scandir(out_abs)) and not args.allow_overwrite:
        raise SystemExit(f"refusing to overwrite non-empty output directory {args.out}; use a new --out or --allow_overwrite")
    os.makedirs(out_abs, exist_ok=True)
    lock_path = os.path.join(out_abs, ".run.lock")
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(lock_fd, str(os.getpid()).encode()); os.close(lock_fd)
    except FileExistsError:
        raise SystemExit(f"output directory {out_abs} is locked by another running job ({lock_path} exists; remove stale lock only if no job is running)")
    atexit.register(lambda: os.path.exists(lock_path) and os.remove(lock_path))
    log_path = os.path.join(out_abs, "train_log.jsonl")
    if args.allow_overwrite and os.path.exists(log_path):
        try:
            os.replace(log_path, log_path + ".prev")
        except OSError:
            pass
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
    annotation_loader = None
    if args.dataset == "tirod":
        if not os.path.exists(args.annotation_jsonl):
            raise SystemExit(f"TiROD annotations not found: {args.annotation_jsonl}")
        annotation_loader = TirodAnnotationLoader(args.annotation_jsonl)
    if args.limit_train: rows_train = rows_train[:args.limit_train]
    if args.limit_val: rows_val = rows_val[:args.limit_val]
    epoch_shm = None; epoch_shm_name = None
    if args.workers > 0:
        from multiprocessing import shared_memory
        epoch_shm_name = f"visage_ep_{os.getpid()}_{args.seed}_{int(time.time()*1000)%1000000}"
        epoch_shm = shared_memory.SharedMemory(name=epoch_shm_name, create=True, size=4)
    cache_path = None
    if args.cache_dir:
        from visage import cache as C
        ck = C.cache_key(os.path.abspath(args.split_csv), "train", args.condition, args.imgsz, "letterbox", manifest_csv=args.manifest_csv, rows=rows_train)
        cand = os.path.join(args.cache_dir, f"{args.condition}_train_R{args.imgsz}_letterbox_{ck}.npy")
        if os.path.exists(cand):
            cache_path = cand
        else:
            raise SystemExit(f"cache file not found: {cand}")
    ds_tr, loader_tr = make_loader(rows_train, args.dataset_root, args.condition, args.batch, args.workers, True, args.hflip, args.seed, R=args.imgsz, photometric=args.photometric, epoch_shm_name=epoch_shm_name, cache_npy_path=cache_path, classes=CLASSES, annotation_loader=annotation_loader)

    model = build_model(len(CLASSES), args.model_yaml)
    init_weights_info = None
    if args.init_weights:
        wp = args.init_weights if os.path.isabs(args.init_weights) else os.path.join(ROOT_DIR, args.init_weights)
        if not os.path.exists(wp):
            raise SystemExit(f"init weights not found: {wp}")
        wck = torch.load(wp, map_location="cpu", weights_only=False)
        if isinstance(wck, dict) and "model" in wck and hasattr(wck["model"], "state_dict"):
            wm = wck["model"]
        elif isinstance(wck, dict) and "model" in wck and isinstance(wck["model"], dict):
            wm = wck["model"]
        else:
            wm = wck
        wsd = wm.state_dict() if hasattr(wm, "state_dict") else wm
        msd = model.state_dict(); loaded = 0; skipped = []
        for k, v in wsd.items():
            if k in msd and hasattr(v, "shape") and tuple(msd[k].shape) == tuple(v.shape):
                msd[k] = v.detach().clone(); loaded += 1
            else:
                skipped.append(k)
        model.load_state_dict(msd)
        init_weights_info = {"path": args.init_weights, "sha256": hashlib.sha256(open(wp, "rb").read()).hexdigest(),
                             "loaded_keys": int(loaded), "skipped_keys": int(len(skipped)),
                             "skipped_examples": skipped[:8]}
        print("init_weights", init_weights_info, flush=True)
    model = model.to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    val_eval_pack = build_eval_pack(rows_val, args.condition, args.dataset_root, R=args.imgsz, batch_size=max(args.batch, 64), workers=args.workers, classes=CLASSES, annotation_loader=annotation_loader)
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
    amp_enabled = args.amp_mode != "fp32" and device.type == "cuda"
    amp_dtype = torch.float16 if args.amp_mode == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp_mode == "fp16" and amp_enabled))
    resume_ck = None
    start_epoch = 0
    if args.resume:
        rp = args.resume if os.path.isabs(args.resume) else os.path.join(ROOT_DIR, args.resume)
        # Always load checkpoint on CPU first: CPU RNG state tensors must stay on CPU for torch.set_rng_state.
        resume_ck = torch.load(rp, map_location="cpu", weights_only=False)
        ck_args = resume_ck.get("args", {}) or {}
        checks = {"condition": args.condition, "seed": args.seed, "imgsz": args.imgsz, "batch": args.batch,
                  "lr0": args.lr0, "lrf": args.lrf, "momentum": args.momentum, "weight_decay": args.weight_decay,
                  "warmup_epochs": args.warmup_epochs, "hflip": args.hflip, "photometric": args.photometric,
                  "model_yaml": args.model_yaml}
        mism = {k: (ck_args.get(k), v) for k, v in checks.items() if k in ck_args and ck_args.get(k) != v}
        if args.dataset == "tirod" or ck_args.get("dataset") == "tirod":
            if ck_args.get("dataset", "antmoving") != args.dataset:
                mism["dataset"] = (ck_args.get("dataset", "antmoving"), args.dataset)
        if mism:
            raise SystemExit(f"resume config mismatch (checkpoint vs args): {mism}")
        # inherit best checkpoint from source run directory into this run directory
        src_best = os.path.join(os.path.dirname(rp), "best.pt")
        dst_best = os.path.join(out_abs, "best.pt")
        if os.path.exists(src_best) and os.path.abspath(src_best) != os.path.abspath(dst_best) and not os.path.exists(dst_best):
            import shutil
            shutil.copy2(src_best, dst_best)
        model.load_state_dict(resume_ck["model"])
        if resume_ck.get("optimizer") is not None:
            opt.load_state_dict(resume_ck["optimizer"])
        if resume_ck.get("scheduler") is not None:
            sched.load_state_dict(resume_ck["scheduler"])
        if resume_ck.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(resume_ck["scaler"])
        restore_rng_state(resume_ck.get("rng"))
        start_epoch = int(resume_ck.get("epoch", -1)) + 1
        _best_ap_ck = resume_ck.get("best_ap")
        _best_ep_ck = resume_ck.get("best_epoch")
        _val_ck = resume_ck.get("val_AP50_95")
        _is_best_ck = (_best_ep_ck is not None and resume_ck.get("epoch") == _best_ep_ck) or (
            _val_ck is not None and (_best_ap_ck is None or _val_ck >= _best_ap_ck))
        if not os.path.exists(os.path.join(out_abs, "best.pt")) and _is_best_ck:
            _atomic_torch_save(resume_ck, os.path.join(out_abs, "best.pt"))
        elif not os.path.exists(os.path.join(out_abs, "best.pt")):
            print("WARNING: resume checkpoint is not the historical best and no best.pt found in source/out dir; best.pt will be created when a new best epoch is reached", flush=True)

    def _sha(path):
        try:
            return hashlib.sha256(open(path, "rb").read()).hexdigest()
        except Exception:
            return None
    src_hashes = {n: _sha(os.path.join(ROOT_DIR, *p)) for n, p in {
        "sampling.py": ("src", "visage", "sampling.py"), "data.py": ("src", "visage", "data.py"),
        "evaluator.py": ("src", "visage", "evaluator.py"), "train_pilot.py": ("scripts", "train_pilot.py")}.items()}
    cfg = {k: v for k, v in vars(args).items()}
    git_sha, git_dirty = _git_info()
    cfg.update({"params": int(n_params), "classes": CLASSES, "torch": torch.__version__, "cuda": torch.version.cuda,
                "amp": bool(amp_enabled), "amp_mode": args.amp_mode, "channels_last": bool(args.channels_last), "photometric": args.photometric, "model_yaml": args.model_yaml,
                "tf32_matmul_allow": bool(torch.backends.cuda.matmul.allow_tf32),
                "tf32_cudnn_allow": bool(torch.backends.cudnn.allow_tf32),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "src_sha256": src_hashes, "git_commit": git_sha, "git_dirty": git_dirty, "cache_npy_path": cache_path,
                "start_epoch": start_epoch, "init_weights_info": init_weights_info,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "device_actual": str(device),
                "train_n": len(rows_train), "val_n": len(rows_val), "started": datetime.datetime.now().isoformat(timespec="seconds")})
    tmp_cfg = os.path.join(args.out, "config.json.tmp")
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp_cfg, os.path.join(args.out, "config.json"))

    best_ap = float(resume_ck.get("best_ap", resume_ck.get("val_AP50_95", -1.0))) if resume_ck is not None else -1.0
    best_epoch = int(resume_ck.get("best_epoch", resume_ck.get("epoch", -1))) if resume_ck is not None else -1
    t_start = time.time()
    peak_mem = 0.0
    for epoch in range(start_epoch, args.epochs):
        ds_tr.set_epoch(epoch)
        if epoch_shm is not None:
            epoch_shm.buf.cast("i")[0] = int(epoch)
        model.train()
        loss_acc = torch.zeros((), device=device); nb = 0; t_ep = time.time()
        for batch in loader_tr:
            imgs = batch["img"].to(device, non_blocking=True).float()
            if args.channels_last:
                imgs = imgs.to(memory_format=torch.channels_last)
            # adapter already /255; no further normalization
            target = {"img": imgs, "cls": batch["cls"].to(device), "bboxes": batch["bboxes"].to(device), "batch_idx": batch["batch_idx"].to(device)}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                preds = model(target["img"])
                loss, items = model.loss(target, preds)
                loss = loss.sum()
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            loss_acc += loss.detach(); nb += 1
        tl = float(loss_acc.detach().cpu())
        lr_used = float(opt.param_groups[0]["lr"])
        sched.step()
        if device.type == "cuda":
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / (1024 ** 2))
        rec = {"epoch": epoch, "train_loss": tl / max(nb, 1), "lr": lr_used, "sec": round(time.time() - t_ep, 2)}
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            val_metrics = predict_and_eval(model, rows_val, args.condition, args.dataset_root, device, batch_size=max(args.batch, 64),
                                           workers=args.workers, conf=args.eval_conf, iou=args.eval_iou, max_det=args.max_det,
                                           difficult_ignore=False, R=args.imgsz, seed=args.seed, split="val", eval_pack=val_eval_pack, classes=CLASSES)
            rec["val_AP50_95"] = val_metrics["AP50_95_macro"]; rec["val_AP50"] = val_metrics["AP50_macro"]
            rec["val_per_class"] = {c: val_metrics["per_class"][c]["AP50_95"] for c in CLASSES}
            val_ap = val_metrics["AP50_95_macro"]
            is_best = val_ap > best_ap
            if is_best:
                best_ap = val_ap; best_epoch = epoch
            ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                  "rng_state": torch.get_rng_state(), "rng": get_rng_state(device),
                  "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                  "epoch": epoch, "condition": args.condition, "seed": args.seed,
                  "val_AP50_95": val_ap, "best_ap": best_ap, "best_epoch": best_epoch, "args": cfg}
            _atomic_torch_save(ck, os.path.join(args.out, "last.pt"))
            if is_best:
                _atomic_torch_save(ck, os.path.join(args.out, "best.pt"))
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
        pack = build_eval_pack(rs, args.condition, args.dataset_root, R=args.imgsz, batch_size=max(args.batch, 64), workers=args.workers, classes=CLASSES, annotation_loader=annotation_loader)
        prim_pred_path = os.path.join(args.out, f"preds_{split_name}_primary.json")
        m = predict_and_eval(model, rs, args.condition, args.dataset_root, device, batch_size=max(args.batch, 64),
                             workers=args.workers, conf=args.eval_conf, iou=args.eval_iou, max_det=args.max_det,
                             difficult_ignore=False, R=args.imgsz, seed=args.seed, split=split_name, ckpt_path=best_path,
                             save_preds=prim_pred_path, eval_pack=pack, classes=CLASSES)
        final["evaluations"][f"{split_name}|primary"] = m
        # difficult-ignore sensitivity reuses exactly the same predictions (no duplicate GPU inference)
        dts_primary = json.load(open(prim_pred_path, encoding="utf-8"))["predictions"]
        m_di = EV.evaluate_coco(pack["imgs"], pack["gts"], dts_primary, max_dets=args.max_det, difficult_ignore=True, classes=CLASSES)
        final["evaluations"][f"{split_name}|diffignore"] = m_di
    mf_tmp = os.path.join(args.out, "metrics_final.json.tmp")
    with open(mf_tmp, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    os.replace(mf_tmp, os.path.join(args.out, "metrics_final.json"))
    try:
        if epoch_shm is not None:
            epoch_shm.close(); epoch_shm.unlink()
    except Exception:
        pass
    print("FINAL", json.dumps({"best_epoch": best_epoch, "best_val_AP50_95": best_ap, "train_seconds": final["train_seconds"],
                               **{k: v["AP50_95_macro"] for k, v in final["evaluations"].items() if k.endswith("|primary")}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
