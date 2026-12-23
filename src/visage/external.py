# -*- coding: utf-8 -*-
"""External dataset specifications and unified dataset resolver (no download included)."""
from __future__ import annotations
import os, json
from typing import Tuple
from .specs import DatasetSpec
from . import data as D

# TiROD (Pasti et al., JIRS 2026; code Apache-2.0; dataset via Zenodo/HF, license/version to verify before download).
# Canonical class names as provided by pastifra/TiROD annotations (category ids 1..13; spelling kept as in dataset).
TIROD_CLASSES: Tuple[str, ...] = (
    "bag", "bottle", "cardboard box", "chair", "potted plant", "traffic cone", "trashcan",
    "ball", "broom", "garden hose", "bucket", "bycicle", "gardening tool",
)
TIROD_SPEC = DatasetSpec(
    name="TiROD",
    class_names=TIROD_CLASSES,
    data_root="data/TiROD",
    manifest_csv="deliverables/tirod_manifest.csv",
    split_csv="deliverables/tirod_split.csv",
    bbox_convention="coco_xywh_to_xyxy",
)

# BDD100K Detection 2020 (Yu et al., CVPR 2020; UC Berkeley / BAIR Open Research Commons License).
# Official 10-class detection taxonomy (distractors: other person / other vehicle / trailer excluded explicitly).
BDD100K_CLASSES: Tuple[str, ...] = (
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
)
BDD100K_SPEC = DatasetSpec(
    name="BDD100K",
    class_names=BDD100K_CLASSES,
    data_root="data/BDD100K",
    manifest_csv="deliverables/bdd100k_manifest.csv",
    split_csv="deliverables/bdd100k_split.csv",
    bbox_convention="bdd_box2d_xyxy",
)

SUPPORTED_DATASETS: Tuple[str, ...] = ("antmoving", "tirod", "bdd100k")


class JsonlAnnotationLoader:
    """Picklable JSONL annotation loader for DataLoader workers (lazy-loaded per worker process)."""

    def __init__(self, annotation_jsonl: str):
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
            raise KeyError(f"JSONL annotation missing for image_id {r['image_id']}")
        W, H = int(float(r["width"])), int(float(r["height"]))
        out = []
        for ob in rec["objects"]:
            nm = ob["class_name"]
            if nm not in class_to_id:
                raise ValueError(f"unknown class {nm!r} in {self.annotation_jsonl}")
            x1, y1, x2, y2 = [float(v) for v in ob["bbox_xyxy"]]
            if not (x2 > x1 and y2 > y1 and 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
                continue
            out.append((class_to_id[nm], x1, y1, x2, y2, int(ob.get("difficult", 0))))
        return out


def resolve_dataset(
    dataset: str,
    root_dir: str,
    manifest_csv: str | None = None,
    split_csv: str | None = None,
    dataset_root: str | None = None,
    annotation_jsonl: str | None = None,
):
    """Resolve canonical paths, class taxonomy, and annotation loader for a registered dataset."""
    ds = (dataset or "antmoving").strip().lower()
    if ds == "antmoving":
        return {
            "dataset": "antmoving",
            "classes": list(D.CLASSES),
            "manifest_csv": manifest_csv or os.path.join(root_dir, "deliverables", "data_manifest.csv"),
            "split_csv": split_csv or os.path.join(root_dir, "deliverables", "split_candidate.csv"),
            "dataset_root": dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(root_dir, "data", "AntMoving_Dataset_Clean")),
            "annotation_jsonl": None,
            "annotation_loader": None,
            "data_version_json": os.path.join(root_dir, "deliverables", "data_version.json"),
            "default_eval_splits": "val,id_test,venue_exploratory",
            "default_domain_splits": ["val", "venue_exploratory"],
        }
    if ds == "tirod":
        ann = annotation_jsonl or os.path.join(root_dir, "deliverables", "tirod_annotations.jsonl")
        return {
            "dataset": "tirod",
            "classes": list(TIROD_CLASSES),
            "manifest_csv": manifest_csv or os.path.join(root_dir, "deliverables", "tirod_manifest.csv"),
            "split_csv": split_csv or os.path.join(root_dir, "deliverables", "tirod_split.csv"),
            "dataset_root": dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(root_dir, "data", "TiROD")),
            "annotation_jsonl": ann,
            "annotation_loader": JsonlAnnotationLoader(ann),
            "data_version_json": os.path.join(root_dir, "deliverables", "tirod_data_version.json"),
            "default_eval_splits": "val,id_test,venue_high,venue_low,venue_fog,venue_rain",
            "default_domain_splits": ["val", "venue_high"],
        }
    if ds == "bdd100k":
        ann = annotation_jsonl or os.path.join(root_dir, "deliverables", "bdd100k_annotations.jsonl")
        return {
            "dataset": "bdd100k",
            "classes": list(BDD100K_CLASSES),
            "manifest_csv": manifest_csv or os.path.join(root_dir, "deliverables", "bdd100k_manifest.csv"),
            "split_csv": split_csv or os.path.join(root_dir, "deliverables", "bdd100k_split.csv"),
            "dataset_root": dataset_root or os.environ.get("VISAGE_DATA_ROOT", os.path.join(root_dir, "data", "BDD100K")),
            "annotation_jsonl": ann,
            "annotation_loader": JsonlAnnotationLoader(ann),
            "data_version_json": os.path.join(root_dir, "deliverables", "bdd100k_data_version.json"),
            "default_eval_splits": "val,id_test,venue_night",
            "default_domain_splits": ["val", "calib_night"],
        }
    raise ValueError(f"unsupported dataset {dataset!r}; expected one of {SUPPORTED_DATASETS}")


def tirod_split_notes():
    return ("TiROD: 5 environments x 2 illumination (+Fog/Rain variants for Domains2-5) = 25 folders; ~16.9k images 640x480 @8fps; "
            "do NOT use official random frame-level 80/10/10 for static detection; tirod_v1 protocol (scripts/prepare_tirod.py) holds out all of Domain5 "
            "and splits Domains1-4 High by contiguous time blocks with embargo; 13 classes cannot be merged with AntMoving 5-class head; upstream code pins torch<2.0.")
