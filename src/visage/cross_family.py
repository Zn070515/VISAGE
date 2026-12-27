# -*- coding: utf-8 -*-
"""Unified cross-family detector adapter for VISAGE.

Supports three distinct object-detection families under one protocol-locked interface:
  1. `yolo11n` / `yolov8n`      : One-stage anchor-free lightweight CNN (Ultralytics, BN, NMS)
  2. `fasterrcnn_r50_v2`        : Two-stage RPN + RoIAlign CNN (Torchvision ResNet50-FPN-v2, trainable BN, NMS)
  3. `rtdetr_l`                 : Hybrid CNN-Transformer DETR (Ultralytics HGNetV2 BN stem + Transformer LN, NMS-free)

Every family exposes:
  - `obs_layers`: 3 strictly sequential early stem BatchNorm2d layers (L_obs)
  - `act_layers`: 2 strictly sequential actuation BatchNorm2d layers (L_act = [obs[1], obs[2]])
  - `infer_dets_batch(...)`: unified (K, 6) [x1, y1, x2, y2, score, cls_0based] pixel detections in [0, R]
  - `raw_probe_batch(...)`: raw pre-threshold / pre-NMS or pre-selection decoder head probe
"""
from __future__ import annotations

import os
import types
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn


FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "yolo11n": {
        "paradigm": "1-stage anchor-free CNN",
        "norm_type": "BatchNorm2d",
        "postproc": "NMS",
        "obs_layers": ["model.0.bn", "model.1.bn", "model.2.cv1.bn"],
        "act_layers": ["model.1.bn", "model.2.cv1.bn"],
        "yaml": "yolo11n.yaml",
    },
    "yolov8n": {
        "paradigm": "1-stage anchor-free CNN",
        "norm_type": "BatchNorm2d",
        "postproc": "NMS",
        "obs_layers": ["model.0.bn", "model.1.bn", "model.2.cv1.bn"],
        "act_layers": ["model.1.bn", "model.2.cv1.bn"],
        "yaml": "yolov8n.yaml",
    },
    "yolo11m": {
        "paradigm": "1-stage anchor-free CNN (medium scale)",
        "norm_type": "BatchNorm2d",
        "postproc": "NMS",
        "obs_layers": ["model.0.bn", "model.1.bn", "model.2.cv1.bn"],
        "act_layers": ["model.1.bn", "model.2.cv1.bn"],
        "yaml": "yolo11m.yaml",
    },
    "fasterrcnn_r50_v2": {
        "paradigm": "2-stage RPN+RoIAlign CNN",
        "norm_type": "BatchNorm2d (trainable, 0 FrozenBN)",
        "postproc": "NMS",
        "obs_layers": [
            "backbone.body.bn1",
            "backbone.body.layer1.0.bn1",
            "backbone.body.layer1.0.bn2",
        ],
        "act_layers": [
            "backbone.body.layer1.0.bn1",
            "backbone.body.layer1.0.bn2",
        ],
    },
    "retinanet_r50_v2": {
        "paradigm": "1-stage anchor-based Focal-Loss CNN",
        "norm_type": "BatchNorm2d (trainable, 0 FrozenBN)",
        "postproc": "NMS",
        "obs_layers": [
            "backbone.body.bn1",
            "backbone.body.layer1.0.bn1",
            "backbone.body.layer1.0.bn2",
        ],
        "act_layers": [
            "backbone.body.layer1.0.bn1",
            "backbone.body.layer1.0.bn2",
        ],
    },
    "fcos_r50": {
        "paradigm": "1-stage anchor-free ResNet-FPN CNN",
        "norm_type": "BatchNorm2d (trainable, 0 FrozenBN)",
        "postproc": "NMS",
        "obs_layers": [
            "backbone.body.bn1",
            "backbone.body.layer1.0.bn1",
            "backbone.body.layer1.0.bn2",
        ],
        "act_layers": [
            "backbone.body.layer1.0.bn1",
            "backbone.body.layer1.0.bn2",
        ],
    },
    "fasterrcnn_convnext_t": {
        "paradigm": "2-stage RPN+RoIAlign BN-free ConvNeXt-FPN",
        "norm_type": "LayerNorm2d ONLY (0 BatchNorm2d)",
        "postproc": "NMS",
        "obs_layers": [],
        "act_layers": [],
    },
    "rtdetr_l": {
        "paradigm": "Hybrid CNN-Transformer (DETR)",
        "norm_type": "HGNetV2 BN stem + Transformer LN",
        "postproc": "NMS-free (Hungarian)",
        "obs_layers": [
            "model.0.stem1.bn",
            "model.0.stem3.bn",
            "model.0.stem4.bn",
        ],
        "act_layers": [
            "model.0.stem3.bn",
            "model.0.stem4.bn",
        ],
        "yaml": "rtdetr-l.yaml",
    },
}


def _unfreeze_frozen_bn(module: nn.Module) -> int:
    """Convert FrozenBatchNorm2d modules into identically initialized standard trainable nn.BatchNorm2d."""
    count = 0
    for name, child in list(module.named_children()):
        if "FrozenBatchNorm" in type(child).__name__:
            bn = nn.BatchNorm2d(child.weight.shape[0], eps=getattr(child, "eps", 1e-5))
            with torch.no_grad():
                bn.weight.copy_(child.weight)
                bn.bias.copy_(child.bias)
                bn.running_mean.copy_(child.running_mean)
                bn.running_var.copy_(child.running_var)
            setattr(module, name, bn)
            count += 1
        else:
            count += _unfreeze_frozen_bn(child)
    return count


def get_family_spec(family: str) -> dict[str, Any]:
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unsupported family {family!r}; expected one of {list(FAMILY_SPECS)}")
    return FAMILY_SPECS[family]


def build_cross_family_model(
    family: str,
    nc: int,
    imgsz: int,
    classes: list[str] | None = None,
    pretrained: bool = True,
    init_weights: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct a cross-family detector configured to preserve exact (R, R) VISAGE tensors."""
    spec = get_family_spec(family)
    init_info: dict[str, Any] = {"family": family, "pretrained": bool(pretrained)}

    if family in ("yolo11n", "yolov8n", "yolo11m"):
        from ultralytics.nn.tasks import DetectionModel

        model = DetectionModel(spec["yaml"], ch=3, nc=nc, verbose=False)
        model.args = types.SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, nbs=64)
        model.nc = nc
        if classes is not None:
            model.names = {i: c for i, c in enumerate(classes)}
        if pretrained:
            wp = init_weights or os.path.join("work", "pretrained", f"{family}.pt")
            if wp and os.path.exists(wp):
                wck = torch.load(wp, map_location="cpu", weights_only=False)
                wm = wck["model"] if isinstance(wck, dict) and "model" in wck else wck
                wm = wm.float() if hasattr(wm, "float") else wm
                wsd = wm.state_dict() if hasattr(wm, "state_dict") else wm
                msd = model.state_dict()
                loaded = 0
                for k, v in wsd.items():
                    if k in msd and hasattr(v, "shape") and tuple(msd[k].shape) == tuple(v.shape):
                        msd[k] = v.detach().clone()
                        loaded += 1
                model.load_state_dict(msd)
                init_info["loaded_keys"] = loaded
                init_info["weights_path"] = wp
        return model, init_info

    if family == "retinanet_r50_v2":
        import torchvision.models.detection as det
        from torchvision.models.detection.retinanet import (
            RetinaNetClassificationHead,
            RetinaNet_ResNet50_FPN_V2_Weights,
        )

        weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = det.retinanet_resnet50_fpn_v2(
            weights=weights,
            weights_backbone=None,
            trainable_backbone_layers=5,
            min_size=int(imgsz),
            max_size=int(imgsz),
            score_thresh=0.001,
            nms_thresh=0.7,
            detections_per_img=300,
        )
        in_c = model.backbone.out_channels
        na = model.head.classification_head.num_anchors
        # Torchvision RetinaNet uses 1-based labels (0=bg in COCO 91), or 0-based with num_classes=nc;
        # use num_classes = nc + 1 with 1-based labels (matching Faster R-CNN & FCOS cleanly).
        model.head.classification_head = RetinaNetClassificationHead(in_c, na, int(nc) + 1)
        n_bn = sum(1 for _, m in model.named_modules() if isinstance(m, nn.BatchNorm2d))
        n_fbn = sum(1 for _, m in model.named_modules() if "FrozenBatchNorm" in type(m).__name__)
        if n_fbn > 0:
            raise RuntimeError(f"Expected 0 FrozenBatchNorm in retinanet_r50_v2, found {n_fbn}")
        init_info["n_bn2d"] = n_bn
        init_info["n_frozen_bn"] = n_fbn
        return model, init_info

    if family == "fcos_r50":
        import torchvision.models.detection as det
        from torchvision.models.detection.fcos import (
            FCOSClassificationHead,
            FCOS_ResNet50_FPN_Weights,
        )

        weights = FCOS_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        model = det.fcos_resnet50_fpn(
            weights=weights,
            weights_backbone=None,
            trainable_backbone_layers=5,
            min_size=int(imgsz),
            max_size=int(imgsz),
            score_thresh=0.001,
            nms_thresh=0.7,
            detections_per_img=300,
        )
        in_c = model.backbone.out_channels
        na = model.head.classification_head.num_anchors
        model.head.classification_head = FCOSClassificationHead(in_c, na, int(nc) + 1)
        # Torchvision FCOS COCO weights default to FrozenBatchNorm2d; convert to identically initialized BatchNorm2d
        n_unfrozen = _unfreeze_frozen_bn(model)
        n_bn = sum(1 for _, m in model.named_modules() if isinstance(m, nn.BatchNorm2d))
        n_fbn = sum(1 for _, m in model.named_modules() if "FrozenBatchNorm" in type(m).__name__)
        if n_fbn > 0:
            raise RuntimeError(f"Expected 0 FrozenBatchNorm in fcos_r50, found {n_fbn}")
        init_info["n_bn2d"] = n_bn
        init_info["n_frozen_bn"] = n_fbn
        init_info["n_unfrozen_bn"] = n_unfrozen
        return model, init_info

    if family == "fasterrcnn_r50_v2":
        import torchvision.models.detection as det
        from torchvision.models.detection.faster_rcnn import (
            FastRCNNPredictor,
            FasterRCNN_ResNet50_FPN_V2_Weights,
        )

        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = det.fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            weights_backbone=None,
            trainable_backbone_layers=5,
            min_size=int(imgsz),
            max_size=int(imgsz),
            box_score_thresh=0.001,
            box_nms_thresh=0.7,
            box_detections_per_img=300,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, int(nc) + 1)
        # Verify zero FrozenBN so early stem BN adaptation is genuine
        n_bn = sum(1 for _, m in model.named_modules() if isinstance(m, nn.BatchNorm2d))
        n_fbn = sum(1 for _, m in model.named_modules() if "FrozenBatchNorm" in type(m).__name__)
        if n_fbn > 0:
            raise RuntimeError(f"Expected 0 FrozenBatchNorm layers in fasterrcnn_r50_v2, found {n_fbn}")
        init_info["n_bn2d"] = n_bn
        init_info["n_frozen_bn"] = n_fbn
        return model, init_info

    if family == "fasterrcnn_convnext_t":
        import torchvision.models as tvm
        from torchvision.models.detection import FasterRCNN
        from torchvision.models.detection.backbone_utils import BackboneWithFPN
        from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

        bb_weights = tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        bb = tvm.convnext_tiny(weights=bb_weights).features
        fpn = BackboneWithFPN(
            bb,
            return_layers={"1": "0", "3": "1", "5": "2", "7": "3"},
            in_channels_list=[96, 192, 384, 768],
            out_channels=256,
            extra_blocks=LastLevelMaxPool(),
        )
        model = FasterRCNN(
            fpn,
            num_classes=int(nc) + 1,
            min_size=int(imgsz),
            max_size=int(imgsz),
            box_score_thresh=0.001,
            box_nms_thresh=0.7,
            box_detections_per_img=300,
        )
        n_bn = sum(1 for _, m in model.named_modules() if isinstance(m, nn.BatchNorm2d))
        n_ln = sum(1 for _, m in model.named_modules() if isinstance(m, nn.LayerNorm))
        init_info["n_bn2d"] = n_bn
        init_info["n_ln"] = n_ln
        return model, init_info

    if family == "rtdetr_l":
        from ultralytics.nn.tasks import RTDETRDetectionModel

        model = RTDETRDetectionModel("rtdetr-l.yaml", ch=3, nc=int(nc), verbose=False)
        model.nc = int(nc)
        if classes is not None:
            model.names = {i: c for i, c in enumerate(classes)}
        if pretrained:
            wp = init_weights or os.path.join("work", "pretrained", "rtdetr-l.pt")
            if not os.path.exists(wp):
                raise FileNotFoundError(f"RT-DETR pretrained checkpoint not found: {wp}")
            wck = torch.load(wp, map_location="cpu", weights_only=False)
            wm = wck["model"].float() if hasattr(wck["model"], "float") else wck["model"]
            wsd = wm.state_dict() if hasattr(wm, "state_dict") else wm
            msd = model.state_dict()
            loaded, skipped = 0, []
            for k, v in wsd.items():
                if k in msd and hasattr(v, "shape") and tuple(msd[k].shape) == tuple(v.shape):
                    msd[k] = v.detach().clone()
                    loaded += 1
                else:
                    skipped.append(k)
            model.load_state_dict(msd)
            # Standard Focal/VFL prior-probability bias init (p=0.01 -> -4.595) on freshly reinitialized class heads
            prior_bias = float(np.log(0.01 / 0.99))
            dec = model.model[-1]
            if hasattr(dec, "enc_score_head") and dec.enc_score_head.bias is not None:
                nn.init.constant_(dec.enc_score_head.bias, prior_bias)
            if hasattr(dec, "dec_score_head"):
                for head in dec.dec_score_head:
                    if head.bias is not None:
                        nn.init.constant_(head.bias, prior_bias)
            init_info.update({
                "weights_path": wp,
                "loaded_keys": loaded,
                "total_keys": len(msd),
                "skipped_keys": len(skipped),
                "cls_prior_bias": round(prior_bias, 4),
            })
        return model, init_info

    raise ValueError(f"Unhandled family: {family}")


def load_trained_cross_family(
    ckpt_path: str,
    device: torch.device,
    classes_hint: list[str] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a checkpoint saved by `train_cross_family.py` or `train_pilot.py`."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck.get("args", {}) or {}
    family = ck.get("family") or args.get("family")
    if family is None:
        myaml = str(args.get("model_yaml", "yolo11n.yaml"))
        if "11m" in myaml:
            family = "yolo11m"
        elif "v8" in myaml or "8n" in myaml:
            family = "yolov8n"
        else:
            family = "yolo11n"
    classes = ck.get("classes") or classes_hint
    nc = int(ck.get("nc") or (len(classes) if classes else 5))
    imgsz = int(args.get("imgsz", 640))
    model, _ = build_cross_family_model(
        family=family, nc=nc, imgsz=imgsz, classes=classes, pretrained=False,
    )
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    meta = {
        "family": family,
        "nc": nc,
        "imgsz": imgsz,
        "classes": classes,
        "args": args,
        "spec": get_family_spec(family),
    }
    return model, meta


def batch_to_frcnn_inputs(
    batch: dict[str, Any],
    imgsz: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Convert VISAGE `collate_train` batch (normalized cxcywh, 0-based cls) to Faster R-CNN format."""
    imgs = batch["img"].to(device, non_blocking=True)
    B = imgs.shape[0]
    bidx = batch["batch_idx"]
    cls_all = batch["cls"].view(-1).long()
    boxes_all = batch["bboxes"]

    images = [imgs[i] for i in range(B)]
    targets: list[dict[str, torch.Tensor]] = []
    R = float(imgsz)
    for i in range(B):
        sel = bidx == i
        if sel.any():
            b = boxes_all[sel]  # cx, cy, w, h in [0, 1]
            c = cls_all[sel] + 1  # Faster R-CNN reserves 0 for background
            cx, cy, bw, bh = b[:, 0] * R, b[:, 1] * R, b[:, 2] * R, b[:, 3] * R
            x1 = torch.clamp(cx - 0.5 * bw, 0.0, R)
            y1 = torch.clamp(cy - 0.5 * bh, 0.0, R)
            x2 = torch.clamp(cx + 0.5 * bw, 0.0, R)
            y2 = torch.clamp(cy + 0.5 * bh, 0.0, R)
            valid = (x2 - x1 > 1.0) & (y2 - y1 > 1.0)
            if valid.any():
                xyxy = torch.stack([x1[valid], y1[valid], x2[valid], y2[valid]], dim=1).to(device, non_blocking=True)
                lbl = c[valid].to(device, non_blocking=True)
            else:
                xyxy = torch.zeros((0, 4), dtype=torch.float32, device=device)
                lbl = torch.zeros((0,), dtype=torch.int64, device=device)
        else:
            xyxy = torch.zeros((0, 4), dtype=torch.float32, device=device)
            lbl = torch.zeros((0,), dtype=torch.int64, device=device)
        targets.append({"boxes": xyxy, "labels": lbl})
    return images, targets


@torch.no_grad()
def infer_dets_list_adapter(
    model: nn.Module,
    family: str,
    x_tensor: torch.Tensor,
    R: int,
    nc: int,
    device: torch.device,
    conf: float = 0.05,
    iou: float = 0.7,
    max_det: int = 300,
    batch_size: int = 16,
) -> list[np.ndarray]:
    """Run eval inference on (N, 3, R, R) float32 [0, 1] tensor.

    Returns list of length N, each element ndarray of shape (K, 6):
        [x1, y1, x2, y2, score, cls_0based] in pixel coordinates [0, R].
    """
    model.eval()
    per_img: list[np.ndarray] = []

    if family in ("yolo11n", "yolov8n", "yolo11m"):
        from ultralytics.utils.nms import non_max_suppression

        for i in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[i:i + batch_size].to(device, non_blocking=True)
            out = model(xb)
            if isinstance(out, (list, tuple)):
                out = out[0]
            dets = non_max_suppression(out, conf_thres=conf, iou_thres=iou, max_det=max_det, nc=nc)
            for d in dets:
                if d is not None and len(d) > 0:
                    arr = d.detach().cpu().numpy().astype(np.float32)
                    arr[:, [0, 2]] = np.clip(arr[:, [0, 2]], 0.0, float(R))
                    arr[:, [1, 3]] = np.clip(arr[:, [1, 3]], 0.0, float(R))
                    valid = (arr[:, 2] > arr[:, 0]) & (arr[:, 3] > arr[:, 1])
                    per_img.append(arr[valid])
                else:
                    per_img.append(np.zeros((0, 6), dtype=np.float32))
        return per_img

    if family in ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t", "retinanet_r50_v2", "fcos_r50"):
        is_frcnn = family in ("fasterrcnn_r50_v2", "fasterrcnn_convnext_t")
        if is_frcnn:
            prev_thresh = model.roi_heads.score_thresh
            prev_nms = model.roi_heads.nms_thresh
            prev_max = model.roi_heads.detections_per_img
            model.roi_heads.score_thresh = float(conf)
            model.roi_heads.nms_thresh = float(iou)
            model.roi_heads.detections_per_img = int(max_det)
        else:
            prev_thresh = model.score_thresh
            prev_nms = model.nms_thresh
            prev_max = model.detections_per_img
            model.score_thresh = float(conf)
            model.nms_thresh = float(iou)
            model.detections_per_img = int(max_det)
        try:
            use_bf16 = (device.type == "cuda")
            for i in range(0, x_tensor.shape[0], batch_size):
                xb = x_tensor[i:i + batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    outs = model(xb)
                for o in outs:
                    boxes = o["boxes"].detach().float().cpu().numpy().astype(np.float32)
                    scores = o["scores"].detach().float().cpu().numpy().astype(np.float32)
                    labels = (o["labels"].detach().float().cpu().numpy().astype(np.float32) - 1.0)
                    if boxes.shape[0] == 0:
                        per_img.append(np.zeros((0, 6), dtype=np.float32))
                        continue
                    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(R))
                    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(R))
                    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]) & (labels >= 0) & (labels < nc)
                    if not valid.any():
                        per_img.append(np.zeros((0, 6), dtype=np.float32))
                        continue
                    arr = np.concatenate([boxes[valid], scores[valid, None], labels[valid, None]], axis=1)
                    per_img.append(arr[:max_det])
        finally:
            if is_frcnn:
                model.roi_heads.score_thresh = prev_thresh
                model.roi_heads.nms_thresh = prev_nms
                model.roi_heads.detections_per_img = prev_max
            else:
                model.score_thresh = prev_thresh
                model.nms_thresh = prev_nms
                model.detections_per_img = prev_max
        return per_img

    if family == "rtdetr_l":
        Rf = float(R)
        use_bf16 = (device.type == "cuda")
        for i in range(0, x_tensor.shape[0], batch_size):
            xb = x_tensor[i:i + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(xb)
            preds = out[0] if isinstance(out, (list, tuple)) else out  # (B, 300, 6): [cx, cy, w, h, score, cls]
            preds_np = preds.detach().float().cpu().numpy().astype(np.float32)
            for p in preds_np:
                keep = p[:, 4] >= float(conf)
                p = p[keep]
                if p.shape[0] == 0:
                    per_img.append(np.zeros((0, 6), dtype=np.float32))
                    continue
                cx, cy, bw, bh = p[:, 0] * Rf, p[:, 1] * Rf, p[:, 2] * Rf, p[:, 3] * Rf
                x1 = np.clip(cx - 0.5 * bw, 0.0, Rf)
                y1 = np.clip(cy - 0.5 * bh, 0.0, Rf)
                x2 = np.clip(cx + 0.5 * bw, 0.0, Rf)
                y2 = np.clip(cy + 0.5 * bh, 0.0, Rf)
                valid = (x2 > x1) & (y2 > y1) & (p[:, 5] >= 0) & (p[:, 5] < nc)
                if not valid.any():
                    per_img.append(np.zeros((0, 6), dtype=np.float32))
                    continue
                arr = np.stack([x1[valid], y1[valid], x2[valid], y2[valid], p[valid, 4], p[valid, 5]], axis=1)
                ord_idx = np.argsort(-arr[:, 4], kind="mergesort")[:max_det]
                per_img.append(arr[ord_idx])
        return per_img

    raise ValueError(f"Unsupported family: {family}")


@torch.no_grad()
def predict_dets_compact_adapter(
    model: nn.Module,
    family: str,
    eval_pack: dict[str, Any],
    id_map: dict[Any, int],
    R: int,
    nc: int,
    device: torch.device,
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 300,
) -> np.ndarray:
    """Predict compact float32 COCO array (N_det, 7): [img_id_1idx, x1, y1, w, h, score, cat_id_1idx]."""
    model.eval()
    chunks: list[np.ndarray] = []
    loader = eval_pack["loader"]
    for batch in loader:
        xb = batch["img"]
        dets_list = infer_dets_list_adapter(
            model, family, xb, R=R, nc=nc, device=device,
            conf=conf, iou=iou, max_det=max_det, batch_size=xb.shape[0],
        )
        for img_id_str, arr in zip(batch["image_id"], dets_list):
            if arr.shape[0] == 0:
                continue
            iid = float(id_map[img_id_str])
            k = arr.shape[0]
            out_chunk = np.empty((k, 7), dtype=np.float32)
            out_chunk[:, 0] = iid
            out_chunk[:, 1] = arr[:, 0]
            out_chunk[:, 2] = arr[:, 1]
            out_chunk[:, 3] = arr[:, 2] - arr[:, 0]
            out_chunk[:, 4] = arr[:, 3] - arr[:, 1]
            out_chunk[:, 5] = arr[:, 4]
            out_chunk[:, 6] = np.rint(arr[:, 5]) + 1.0  # 1-indexed COCO category ID
            chunks.append(out_chunk)
    if not chunks:
        return np.zeros((0, 7), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def evaluate_raw_head_probe(
    model: nn.Module,
    family: str,
    eval_pack: dict[str, Any],
    classes: list[str],
    R: int,
    device: torch.device,
    iou_thr: float = 0.5,
    score_thr: float = 0.25,
) -> dict[str, Any]:
    """Pillar 1 raw detection-head probe (pre-threshold / pre-NMS or raw DETR decoder queries).

    Measures for every GT object g:
      - raw_coverage: fraction of GT boxes with >=1 candidate box at IoU >= 0.5
      - score_med   : conditional median peak target-class score over raw-covered GT boxes
      - joint_cov   : unconditional fraction of GT boxes with IoU >= 0.5 AND peak target-class score >= 0.25
    """
    model.eval()
    c2i = {c: i for i, c in enumerate(classes)}
    gts_by_img: dict[str, list[tuple[int, list[float]]]] = {}
    for g in eval_pack["gts"]:
        gts_by_img.setdefault(g["image_id"], []).append((c2i[g["class_name"]], g["bbox_xyxy"]))

    n_gt = 0
    n_raw_cov = 0
    n_joint = 0
    cond_scores: list[float] = []
    per_cls: dict[str, dict[str, Any]] = {c: {"n_gt": 0, "n_raw": 0, "n_joint": 0, "scores": []} for c in classes}

    loader = eval_pack["loader"]
    Rf = float(R)
    for batch in loader:
        xb = batch["img"].to(device, non_blocking=True)
        img_ids = batch["image_id"]

        if family == "rtdetr_l":
            # Direct raw 300 decoder queries (NMS-free): out[1][0]=(1, B, 300, 4) cxcywh, out[1][1]=(1, B, 300, nc) logits
            out = model(xb)
            dec_boxes = out[1][0][-1].detach().float().cpu().numpy()  # (B, 300, 4) norm cxcywh
            dec_probs = torch.sigmoid(out[1][1][-1].float()).detach().cpu().numpy()  # (B, 300, nc)
            for bi, iid in enumerate(img_ids):
                gts = gts_by_img.get(iid, [])
                if not gts:
                    continue
                b = dec_boxes[bi]
                cx, cy, bw, bh = b[:, 0] * Rf, b[:, 1] * Rf, b[:, 2] * Rf, b[:, 3] * Rf
                cand_xyxy = np.stack([
                    np.clip(cx - 0.5 * bw, 0.0, Rf),
                    np.clip(cy - 0.5 * bh, 0.0, Rf),
                    np.clip(cx + 0.5 * bw, 0.0, Rf),
                    np.clip(cy + 0.5 * bh, 0.0, Rf),
                ], axis=1)
                probs = dec_probs[bi]  # (300, nc)
                for cid, gbox in gts:
                    cname = classes[cid]
                    n_gt += 1
                    per_cls[cname]["n_gt"] += 1
                    ious = _iou_one_to_many(gbox, cand_xyxy)
                    hit = ious >= iou_thr
                    if np.any(hit):
                        n_raw_cov += 1
                        per_cls[cname]["n_raw"] += 1
                        s_peak = float(np.max(probs[hit, cid]))
                        cond_scores.append(s_peak)
                        per_cls[cname]["scores"].append(s_peak)
                        if s_peak >= score_thr:
                            n_joint += 1
                            per_cls[cname]["n_joint"] += 1

        elif family == "fasterrcnn_r50_v2":
            # Evaluate low-threshold (conf=0.0001, max_det=1000) post-RoI candidates before confidence thresholding
            dets_list = infer_dets_list_adapter(
                model, family, xb.cpu(), R=R, nc=len(classes), device=device,
                conf=0.0001, iou=0.7, max_det=1000, batch_size=xb.shape[0],
            )
            for arr, iid in zip(dets_list, img_ids):
                gts = gts_by_img.get(iid, [])
                if not gts:
                    continue
                cand_xyxy = arr[:, :4] if arr.shape[0] > 0 else np.zeros((0, 4), dtype=np.float32)
                cand_scores = arr[:, 4] if arr.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
                cand_cls = arr[:, 5].astype(np.int64) if arr.shape[0] > 0 else np.zeros((0,), dtype=np.int64)
                for cid, gbox in gts:
                    cname = classes[cid]
                    n_gt += 1
                    per_cls[cname]["n_gt"] += 1
                    if cand_xyxy.shape[0] == 0:
                        continue
                    ious = _iou_one_to_many(gbox, cand_xyxy)
                    hit = ious >= iou_thr
                    if np.any(hit):
                        n_raw_cov += 1
                        per_cls[cname]["n_raw"] += 1
                        same_cls = hit & (cand_cls == cid)
                        s_peak = float(np.max(cand_scores[same_cls])) if np.any(same_cls) else 0.0
                        cond_scores.append(s_peak)
                        per_cls[cname]["scores"].append(s_peak)
                        if s_peak >= score_thr:
                            n_joint += 1
                            per_cls[cname]["n_joint"] += 1
        else:
            # Fallback for YOLO: low-threshold detections
            dets_list = infer_dets_list_adapter(
                model, family, xb.cpu(), R=R, nc=len(classes), device=device,
                conf=0.0001, iou=0.7, max_det=1000, batch_size=xb.shape[0],
            )
            for arr, iid in zip(dets_list, img_ids):
                gts = gts_by_img.get(iid, [])
                if not gts:
                    continue
                cand_xyxy = arr[:, :4] if arr.shape[0] > 0 else np.zeros((0, 4), dtype=np.float32)
                cand_scores = arr[:, 4] if arr.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
                cand_cls = arr[:, 5].astype(np.int64) if arr.shape[0] > 0 else np.zeros((0,), dtype=np.int64)
                for cid, gbox in gts:
                    cname = classes[cid]
                    n_gt += 1
                    per_cls[cname]["n_gt"] += 1
                    if cand_xyxy.shape[0] == 0:
                        continue
                    ious = _iou_one_to_many(gbox, cand_xyxy)
                    hit = ious >= iou_thr
                    if np.any(hit):
                        n_raw_cov += 1
                        per_cls[cname]["n_raw"] += 1
                        same_cls = hit & (cand_cls == cid)
                        s_peak = float(np.max(cand_scores[same_cls])) if np.any(same_cls) else 0.0
                        cond_scores.append(s_peak)
                        per_cls[cname]["scores"].append(s_peak)
                        if s_peak >= score_thr:
                            n_joint += 1
                            per_cls[cname]["n_joint"] += 1

    per_cls_out = {}
    for c, d in per_cls.items():
        if d["n_gt"] == 0:
            continue
        per_cls_out[c] = {
            "n_gt": d["n_gt"],
            "raw_cov_pct": round(100.0 * d["n_raw"] / d["n_gt"], 2),
            "score_med": round(float(np.median(d["scores"])), 4) if d["scores"] else 0.0,
            "joint_cov_pct": round(100.0 * d["n_joint"] / d["n_gt"], 2),
        }

    return {
        "n_gt": int(n_gt),
        "raw_cov_pct": round(100.0 * n_raw_cov / max(n_gt, 1), 2),
        "score_med": round(float(np.median(cond_scores)), 4) if cond_scores else 0.0,
        "joint_cov_pct": round(100.0 * n_joint / max(n_gt, 1), 2),
        "per_class": per_cls_out,
    }


def _iou_one_to_many(gbox: list[float], boxes: np.ndarray) -> np.ndarray:
    gx1, gy1, gx2, gy2 = gbox
    ix1 = np.maximum(gx1, boxes[:, 0])
    iy1 = np.maximum(gy1, boxes[:, 1])
    ix2 = np.minimum(gx2, boxes[:, 2])
    iy2 = np.minimum(gy2, boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    ga = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
    ba = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(ga + ba - inter, 1e-12)
