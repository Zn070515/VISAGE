# -*- coding: utf-8 -*-
"""Thin explicit-tensor Dataset adapter for VISAGE P2.

Bypasses Ultralytics default image loader / Format (which flips BGR->RGB) and all
framework augmentations. Every tensor is produced by visage.sampling and only scaled by /255.0.
"""
from __future__ import annotations
import os, math, random, json
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from . import sampling as S

CLASSES = ["baseball", "bear_brown", "bear_white", "sandbag_blue", "sandbag_red"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def parse_voc_objects(xml_path: str, W: int, H: int, classes=None):
    class_to_id = {c: i for i, c in enumerate(classes)} if classes is not None else CLASS_TO_ID
    root = ET.parse(xml_path).getroot()
    out = []
    for o in root.findall("object"):
        nm = (o.findtext("name") or "").strip()
        if nm not in class_to_id:
            raise ValueError(f"unknown class {nm!r} in {xml_path}")
        bb = o.find("bndbox")
        x1, y1, x2, y2 = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        valid = (x2 > x1 and y2 > y1 and 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H)
        if not valid:
            continue
        out.append((class_to_id[nm], x1, y1, x2, y2, 1 if (o.findtext("difficult") or "0").strip() == "1" else 0))
    return out


def load_split_manifest(manifest_csv: str, split_csv: str, split_col: str = "split", split_value: str = "train"):
    """Strictly load split rows; fail fast on duplicate/missing IDs or cross-split group leakage."""
    import csv, collections
    rows = {}
    with open(manifest_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            iid = r["image_id"]
            if iid in rows:
                raise ValueError(f"duplicate image_id in manifest: {iid}")
            if str(r["include"]).lower() == "true":
                rows[iid] = r
    keep = []
    split_by_id = {}
    groups_by_split = collections.defaultdict(set)
    with open(split_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            iid = r["image_id"]
            sp = r[split_col]
            if iid in split_by_id and split_by_id[iid] != sp:
                raise ValueError(f"image_id {iid} appears in multiple splits: {split_by_id[iid]} vs {sp}")
            if iid in split_by_id and split_by_id[iid] == sp:
                raise ValueError(f"duplicate image_id in split {sp}: {iid}")
            split_by_id[iid] = sp
            grp = r.get("group_id")
            if grp and iid in rows:
                groups_by_split[sp].add(grp)
            if sp == split_value:
                if iid not in rows:
                    raise ValueError(f"split image_id missing from manifest(include=true): {iid}")
                keep.append(iid)
    # cross-split group leakage check (only among actually assigned splits)
    seen = {}
    for sp, gs in groups_by_split.items():
        for g in gs:
            if g in seen and seen[g] != sp:
                raise ValueError(f"group {g} crosses splits {seen[g]} and {sp}")
            seen[g] = sp
    if split_value in ("train", "val", "id_test") and not keep:
        raise ValueError(f"split {split_value!r} is empty")
    return [rows[i] for i in keep]


class VisageDataset(Dataset):
    """Returns exact float32 tensor (3,160,160) already /255.0; labels normalized xywh w.r.t. 160x160."""

    def __init__(self, rows, dataset_root, condition_id, train=False, hflip=0.0, seed=42, cache_boxes=True, R=160, protocol="letterbox", photometric="none", epoch_shm_name=None, cache_npy_path=None, classes=None, annotation_loader=None):
        assert condition_id in S.CONDITIONS
        self.classes = list(classes) if classes is not None else list(CLASSES)
        self.class_to_id = {c: i for i, c in enumerate(self.classes)}
        self.annotation_loader = annotation_loader
        self.rows = sorted(rows, key=lambda r: r["image_id"])
        self.root = dataset_root
        self.condition_id = condition_id
        self.train = train
        self.hflip = float(hflip)
        self.seed = int(seed)
        self.R = int(R)
        self.protocol = protocol
        self.photometric = photometric
        if photometric not in ("none", "brightness", "contrast", "chroma", "combined"):
            raise ValueError(f"unknown photometric augmentation {photometric!r}")
        self.epoch_shm_name = epoch_shm_name
        self._shm = None
        self.cache_npy_path = cache_npy_path
        self._cache = None
        self._cache_pos = None
        if cache_npy_path is not None and photometric != "none":
            raise ValueError("memmap cache cannot be combined with photometric augmentation (needs original pixels)")
        if cache_npy_path is not None and train and hflip > 0:
            # cache stores tensors sampled before flip; this equals flip-then-sample only when horizontal padding is symmetric
            for _r in self.rows:
                _g = S.letterbox_geometry(int(float(_r["width"])), int(float(_r["height"])), self.R)
                if _g["pad_left"] != _g["pad_right"]:
                    raise ValueError("cached training with hflip requires symmetric horizontal padding; image_id=%s has pad_left=%d pad_right=%d"
                                     % (_r["image_id"], _g["pad_left"], _g["pad_right"]))
        if protocol not in ("letterbox", "content_first"):
            raise ValueError(f"unknown sampling protocol {protocol!r}")
        if self.R % 32 != 0:
            raise ValueError(f"R={self.R} must be a multiple of 32 for YOLO stride compatibility")
        self._geoms = {}
        self.epoch = 0
        self._boxes = {}
        if cache_boxes:
            for r in self.rows:
                self._boxes[r["image_id"]] = self._parse_boxes(r)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def _parse_boxes(self, r):
        W, H = int(float(r["width"])), int(float(r["height"]))
        if self.annotation_loader is not None:
            return self.annotation_loader(r, self.class_to_id)
        xml_path = os.path.join(self.root, os.path.splitext(r["relative_image_path"])[0] + ".xml")
        return parse_voc_objects(xml_path, W, H, classes=self.classes)

    def _geom(self, W, H):
        key = (W, H)
        if key not in self._geoms:
            self._geoms[key] = S.letterbox_geometry(W, H, self.R)
        return self._geoms[key]

    def __len__(self):
        return len(self.rows)

    def _current_epoch(self):
        if self.epoch_shm_name:
            if self._shm is None:
                from multiprocessing import shared_memory
                self._shm = shared_memory.SharedMemory(name=self.epoch_shm_name)
            return int(self._shm.buf[:4].cast("i")[0])
        return int(self.epoch)

    def _apply_photometric(self, bgr, rng):
        mode = self.photometric
        if mode == "none":
            return bgr
        x = bgr.astype(np.float32)
        do_b = mode in ("brightness", "combined")
        do_c = mode in ("contrast", "combined")
        do_s = mode in ("chroma", "combined")
        if do_b:
            x = x * rng.uniform(0.6, 1.4)
        if do_c:
            m = float(x.mean())
            x = (x - m) * rng.uniform(0.7, 1.3) + m
        if do_s:
            # luma-weighted gray (BGR weights 0.114/0.587/0.299; matches cv2.COLOR_BGR2GRAY), preserving brightness
            gray = (0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2])[..., None]
            x = gray + rng.uniform(0.5, 1.5) * (x - gray)
        return np.clip(x, 0, 255).astype(np.uint8)

    def __getitem__(self, idx):
        r = self.rows[idx]
        W, H = int(float(r["width"])), int(float(r["height"]))
        if r["image_id"] not in self._boxes:
            self._boxes[r["image_id"]] = self._parse_boxes(r)
        objs = self._boxes[r["image_id"]]
        ep = self._current_epoch()
        rng_aug = random.Random((self.seed * 1000003) ^ (ep * 9176) ^ int(idx))
        flip = bool(self.train and self.hflip > 0 and rng_aug.random() < self.hflip)
        if self.cache_npy_path is not None:
            if self._cache is None:
                self._cache = np.load(self.cache_npy_path, mmap_mode="r")
                meta = json.load(open(self.cache_npy_path + ".json", encoding="utf-8"))
                self._cache_pos = {iid: i for i, iid in enumerate(meta["row_ids"])}
            if r["image_id"] not in self._cache_pos:
                raise KeyError(f"image_id {r['image_id']} missing from cache {self.cache_npy_path}")
            t = np.array(self._cache[self._cache_pos[r["image_id"]]], dtype=np.float32, copy=True)
            if flip:
                t = t[:, :, ::-1].copy()
        else:
            p = os.path.join(self.root, r["relative_image_path"])
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(p)
            if self.train and self.photometric != "none":
                bgr = self._apply_photometric(bgr, rng_aug)
            if flip:
                bgr = bgr[:, ::-1].copy()
            if self.protocol == "content_first":
                t = S.sample_condition_content_first(bgr, self.condition_id, self.R)
            else:
                t = S.sample_condition(bgr, self.condition_id, self.R)
        # ONLY normalization: x / 255.0 (float32), no mean/std, no channel reorder
        tt = torch.from_numpy(np.ascontiguousarray(t / np.float32(255.0)))
        geom = self._geom(W, H)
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
