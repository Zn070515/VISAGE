# -*- coding: utf-8 -*-
"""VISAGE deterministic sampling geometry (P2 preregistered v0.2).

All functions are pure and CPU-deterministic. Channel order convention:
- rgb_full  -> model channels [R, G, B]  (uint8 code values scaled 0..255)
- ycc conds -> model channels [Y, Cr, Cb] (OpenCV BGR2YCrCb, ITU-R BT.601 full range, uint8 code values 0..255)
Model normalization is ONLY x / 255.0, applied in the adapter, never here.

Box convention: VOC XML integer box (xmin,ymin,xmax,ymax) is treated as continuous edges
in image pixel-edge coordinates [0,W]x[0,H], converted to half-open xyxy WITHOUT +-1.
"""
from __future__ import annotations
import math
from typing import Dict, List, Tuple
import numpy as np
import cv2

R_DEFAULT = 160
PAD_VALUE = 128
CONST_VALUE = 128.0

# (space, Y side, Cr side, Cb side, primary)
CONDITIONS: Dict[str, dict] = {
    "rgb_full":    dict(space="RGB",   Y=160, Cr=160, Cb=160, B=76800, primary=True,  constant_channels=()),
    "ycc_full":    dict(space="YCrCb", Y=160, Cr=160, Cb=160, B=76800, primary=True,  constant_channels=()),
    "luma_only":   dict(space="YCrCb", Y=160, Cr=0,   Cb=0,   B=25600, primary=False, constant_channels=("Cr", "Cb")),
    "chroma_only": dict(space="YCrCb", Y=0,   Cr=160, Cb=160, B=51200, primary=False, constant_channels=("Y",)),
    "luma75":      dict(space="YCrCb", Y=160, Cr=126, Cb=126, B=57352, primary=True,  constant_channels=()),
    "balanced75":  dict(space="YCrCb", Y=139, Cr=139, Cb=139, B=57963, primary=True,  constant_channels=()),
    "chroma75":    dict(space="YCrCb", Y=80,  Cr=160, Cb=160, B=57600, primary=True,  constant_channels=()),
    "luma50":      dict(space="YCrCb", Y=160, Cr=80,  Cb=80,  B=38400, primary=False, constant_channels=()),
}
CONDITION_IDS = list(CONDITIONS.keys())


def letterbox_geometry(W: int, H: int, R: int = R_DEFAULT) -> dict:
    """Pure geometry of letterbox(W,H,R) without allocating or resizing an image."""
    s = R / float(max(W, H))
    nw = max(1, int(round(W * s)))
    nh = max(1, int(round(H * s)))
    ox = (R - nw) // 2
    oy = (R - nh) // 2
    return dict(R=R, W=W, H=H, scale=s, sx=nw / float(W), sy=nh / float(H), nw=nw, nh=nh, ox=ox, oy=oy,
                pad_top=oy, pad_bottom=R - oy - nh, pad_left=ox, pad_right=R - ox - nw)


def letterbox(bgr: np.ndarray, R: int = R_DEFAULT, fill: int = PAD_VALUE):
    """AREA-resize longest side to R and center-pad to RxR with constant fill (uint8)."""
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("letterbox expects uint8 HxWx3 BGR/RGB array")
    H, W = bgr.shape[:2]
    geom = letterbox_geometry(W, H, R)
    nw, nh, ox, oy = geom["nw"], geom["nh"], geom["ox"], geom["oy"]
    canvas = np.full((R, R, 3), fill, dtype=np.uint8)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas, geom


def _decl_channel(plane: np.ndarray, side: int) -> np.ndarray:
    """INTER_AREA downsample to (side, side), then INTER_LINEAR restore to plane size (float32)."""
    R = plane.shape[0]
    if side <= 0:
        raise ValueError("side<=0 is handled by caller as constant channel")
    if side >= R:
        return plane.copy()
    small = cv2.resize(plane.astype(np.float32), (side, side), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (R, R), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def sample_condition(bgr: np.ndarray, condition_id: str, R: int = R_DEFAULT) -> np.ndarray:
    """Return float32 tensor (3, R, R): [R,G,B] for rgb_full else [Y,Cr,Cb]; code values 0..255."""
    if condition_id not in CONDITIONS:
        raise KeyError(condition_id)
    cfg = CONDITIONS[condition_id]
    if cfg["space"] == "RGB":
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canvas, _ = letterbox(rgb, R)
        return canvas.astype(np.float32).transpose(2, 0, 1)
    canvas, _ = letterbox(bgr, R)
    ycc = cv2.cvtColor(canvas, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y0, Cr0, Cb0 = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    planes = []
    for name, base, side in (("Y", Y0, cfg["Y"]), ("Cr", Cr0, cfg["Cr"]), ("Cb", Cb0, cfg["Cb"])):
        if side == 0:
            planes.append(np.full_like(base, CONST_VALUE, dtype=np.float32))
        elif side >= R:
            planes.append(base.astype(np.float32).copy())
        else:
            planes.append(_decl_channel(base, side))
    return np.stack(planes, axis=0).astype(np.float32)


def budget_of(condition_id: str) -> int:
    c = CONDITIONS[condition_id]
    if c["space"] == "RGB":
        return 3 * R_DEFAULT * R_DEFAULT
    return sum((c[k] ** 2) if c[k] > 0 else 0 for k in ("Y", "Cr", "Cb"))


# ---------------- box geometry (continuous xyxy, no +-1) ----------------
def flip_boxes_xyxy(boxes: np.ndarray, W: float) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    if len(b) == 0:
        return b
    x1 = b[:, 0].copy()
    b[:, 0] = W - b[:, 2]
    b[:, 2] = W - x1
    return b


def boxes_to_letterbox(boxes: np.ndarray, geom: dict) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    if len(b) == 0:
        return b
    sx = geom["sx"] if "sx" in geom else geom["scale"]; sy = geom["sy"] if "sy" in geom else geom["scale"]
    ox, oy = geom["ox"], geom["oy"]
    b[:, [0, 2]] = b[:, [0, 2]] * sx + ox
    b[:, [1, 3]] = b[:, [1, 3]] * sy + oy
    return b


def boxes_from_letterbox(boxes: np.ndarray, geom: dict) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    if len(b) == 0:
        return b
    sx = geom["sx"] if "sx" in geom else geom["scale"]; sy = geom["sy"] if "sy" in geom else geom["scale"]
    ox, oy = geom["ox"], geom["oy"]
    b[:, [0, 2]] = (b[:, [0, 2]] - ox) / sx
    b[:, [1, 3]] = (b[:, [1, 3]] - oy) / sy
    return b


def clip_boxes(boxes: np.ndarray, W: float, H: float) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    if len(b) == 0:
        return b
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0.0, W)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0.0, H)
    return b


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(b) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    out = b.copy()
    out[:, 2] = b[:, 2] - b[:, 0]
    out[:, 3] = b[:, 3] - b[:, 1]
    return out


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(b) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    out = b.copy()
    out[:, 2] = b[:, 0] + b[:, 2]
    out[:, 3] = b[:, 1] + b[:, 3]
    return out


def norm_xyxy_to_xywh(boxes: np.ndarray, W: float, H: float) -> np.ndarray:
    """Ultralytics-style normalized xywh in [0,1] from continuous xyxy."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(b) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    xc = (b[:, 0] + b[:, 2]) / 2.0 / W
    yc = (b[:, 1] + b[:, 3]) / 2.0 / H
    w = (b[:, 2] - b[:, 0]) / W
    h = (b[:, 3] - b[:, 1]) / H
    return np.stack([xc, yc, w, h], axis=1)

def sample_condition_content_first(bgr: np.ndarray, condition_id: str, R: int = R_DEFAULT) -> np.ndarray:
    """Sensitivity protocol (R06): sample/degrade ONLY the valid content region, then pad with constant 128.

    Padding rows/cols stay exact 128 for every channel (no AREA/LINEAR mixing across content/padding boundary).
    For degraded YCrCb channels the content plane (nw x nh) is downsampled to (round(side*nw/R), round(side*nh/R))
    with INTER_AREA and restored to (nw, nh) with INTER_LINEAR, then placed in a 128-filled R x R canvas.
    """
    if condition_id not in CONDITIONS:
        raise KeyError(condition_id)
    cfg = CONDITIONS[condition_id]
    H, W = bgr.shape[:2]
    geom = letterbox_geometry(W, H, R)
    nw, nh, ox, oy = geom["nw"], geom["nh"], geom["ox"], geom["oy"]
    content = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    if cfg["space"] == "RGB":
        rgb = cv2.cvtColor(content, cv2.COLOR_BGR2RGB).astype(np.float32)
        out = np.full((3, R, R), float(PAD_VALUE), dtype=np.float32)
        out[:, oy:oy + nh, ox:ox + nw] = rgb.transpose(2, 0, 1)
        return out
    ycc = cv2.cvtColor(content, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y0, Cr0, Cb0 = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    out = np.full((3, R, R), float(PAD_VALUE), dtype=np.float32)
    for k, (name, base, side) in enumerate((("Y", Y0, cfg["Y"]), ("Cr", Cr0, cfg["Cr"]), ("Cb", Cb0, cfg["Cb"]))):
        if side == 0:
            plane = np.full((nh, nw), CONST_VALUE, dtype=np.float32)
        elif side >= R:
            plane = base.astype(np.float32).copy()
        else:
            sw = max(1, int(round(side * nw / float(R)))); sh = max(1, int(round(side * nh / float(R))))
            small = cv2.resize(base, (sw, sh), interpolation=cv2.INTER_AREA)
            plane = cv2.resize(small, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        out[k, oy:oy + nh, ox:ox + nw] = plane
    return out
