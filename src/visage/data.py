# -*- coding: utf-8 -*-
"""Thin explicit-tensor Dataset adapter for VISAGE P2.

Bypasses Ultralytics default image loader / Format (which flips BGR->RGB) and all
framework augmentations. Every tensor is produced by visage.sampling and only scaled by /255.0.
"""
from __future__ import annotations
import os, math, random
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from . import sampling as S

CLASSES = ["baseball", "bear_brown", "bear_white", "sandbag_blue", "sandbag_red"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def parse_voc_objects(xml_path: str, W: int, H: int):
    root = ET.parse(xml_path).getroot()
    out = []
    for o in root.findall("object"):
        nm = (o.findtext("name") or "").strip()
        if nm not in CLASS_TO_ID:
            raise ValueError(f"unknown class {nm!r} in {xml_path}")
        bb = o.find("bndbox")
        x1, y1, x2, y2 = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        valid = (x2 > x1 and y2 > y1 and 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H)
        if not valid:
            continue
        out.append((CLASS_TO_ID[nm], x1, y1, x2, y2, 1 if (o.findtext("difficult") or "0").strip() == "1" else 0))
    return out


def load_split_manifest(manifest_csv: str, split_csv: str, split_col: str = "split", split_value: str = "train"):
    import csv
    rows = {}
    with open(manifest_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if str(r["include"]).lower() != "true":
                continue
            rows[r["image_id"]] = r
    with open(split_csv, encoding="utf-8-sig") as f:
        keep = [r["image_id"] for r in csv.DictReader(f) if r[split_col] == split_value]
    return [rows[i] for i in keep if i in rows]


class VisageDataset(Dataset):
    """Returns exact float32 tensor (3,160,160) already /255.0; labels normalized xywh w.r.t. 160x160."""

    def __init__(self, rows, dataset_root, condition_id, train=False, hflip=0.0, seed=42, cache_boxes=True, R=160):
        assert condition_id in S.CONDITIONS
        self.rows = sorted(rows, key=lambda r: r["image_id"])
        self.root = dataset_root
        self.condition_id = condition_id
        self.train = train
        self.hflip = float(hflip)
        self.seed = int(seed)
        self.R = int(R)
        if self.R % 32 != 0:
            raise ValueError(f"R={self.R} must be a multiple of 32 for YOLO stride compatibility")
        self.epoch = 0
        self._boxes = {}
        if cache_boxes:
            for r in self.rows:
                self._boxes[r["image_id"]] = self._parse_boxes(r)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def _parse_boxes(self, r):
        W, H = int(float(r["width"])), int(float(r["height"]))
        xml_path = os.path.join(self.root, os.path.splitext(r["relative_image_path"])[0] + ".xml")
        return parse_voc_objects(xml_path, W, H)

    def __len__(self):
        return len(self.rows)

    def _flip_decision(self, idx):
        if not (self.train and self.hflip > 0):
            return False
        rr = random.Random((self.seed * 1000003) ^ (self.epoch * 9176) ^ int(idx))
        return rr.random() < self.hflip

    def __getitem__(self, idx):
        r = self.rows[idx]
        W, H = int(float(r["width"])), int(float(r["height"]))
        p = os.path.join(self.root, r["relative_image_path"])
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(p)
        if r["image_id"] not in self._boxes:
            self._boxes[r["image_id"]] = self._parse_boxes(r)
        objs = self._boxes[r["image_id"]]
        flip = self._flip_decision(idx)
        if flip:
            bgr = bgr[:, ::-1].copy()
        t = S.sample_condition(bgr, self.condition_id, self.R)
        # ONLY normalization: x / 255.0 (float32), no mean/std, no channel reorder
        tt = torch.from_numpy(np.ascontiguousarray(t / np.float32(255.0)))
        geom = S.letterbox(np.zeros((H, W, 3), dtype=np.uint8), self.R)[1]  # geometry depends only on W,H,R
        boxes = np.array([[x1, y1, x2, y2] for (_, x1, y1, x2, y2, _) in objs], dtype=np.float64).reshape(-1, 4)
        cls = np.array([c for (c, *_rest) in objs], dtype=np.int64)
        if flip and len(boxes):
            boxes = S.flip_boxes_xyxy(boxes, W)
        if len(boxes):
            lb = S.boxes_to_letterbox(boxes, geom)
            norm = S.norm_xyxy_to_xywh(lb, float(self.R), float(self.R)).astype(np.float32)
        else:
            norm = np.zeros((0, 4), dtype=np.float32)
        return {
            "img": tt,
            "cls": torch.from_numpy(cls).reshape(-1, 1).float(),
            "bboxes": torch.from_numpy(norm),
            "image_id": r["image_id"],
            "n_boxes": len(objs),
        }


def collate_train(batch):
    imgs = torch.stack([b["img"] for b in batch], 0)
    cls = torch.cat([b["cls"] for b in batch], 0)
    bboxes = torch.cat([b["bboxes"] for b in batch], 0)
    batch_idx = torch.cat([torch.full((b["n_boxes"],), i, dtype=torch.int64) for i, b in enumerate(batch)], 0)
    return {"img": imgs, "cls": cls, "bboxes": bboxes, "batch_idx": batch_idx,
            "image_id": [b["image_id"] for b in batch]}


def collate_eval(batch):
    return {"img": torch.stack([b["img"] for b in batch], 0), "image_id": [b["image_id"] for b in batch]}
