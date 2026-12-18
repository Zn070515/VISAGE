# -*- coding: utf-8 -*-
"""External dataset specifications (no download included; data must be obtained under its own license)."""
from dataclasses import dataclass
from typing import Tuple
from .specs import DatasetSpec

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

def tirod_split_notes():
    return ("TiROD: 5 environments x 2 illumination (+Fog/Rain variants for Domains2-5) = 25 folders; ~16.9k images 640x480 @8fps; "
            "do NOT use official random frame-level 80/10/10 for static detection; tirod_v1 protocol (scripts/prepare_tirod.py) holds out all of Domain5 "
            "and splits Domains1-4 High by contiguous time blocks with embargo; 13 classes cannot be merged with AntMoving 5-class head; upstream code pins torch<2.0.")
