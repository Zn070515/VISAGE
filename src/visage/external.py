# -*- coding: utf-8 -*-
"""External dataset specifications (no download included; data must be obtained under its own license)."""
from dataclasses import dataclass
from typing import Tuple
from .specs import DatasetSpec

# TiROD (Pasti et al., JIRS 2026; code Apache-2.0; dataset via Zenodo/HF, license/version to verify before download).
TIROD_CLASSES: Tuple[str, ...] = (
    "Bag", "Ball", "Bicycle", "Bottle", "Broom", "Bucket", "Box", "Chair",
    "Garden hose", "Garden tool", "Potted plant", "Traffic cone", "Trashcan",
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
    return ("TiROD: 5 environments x 2 illumination = 10 continual tasks; ~17.4k images 640x480 @8fps; "
            "do NOT use official random frame-level 80/10/10 for static detection; split by sequence/environment; "
            "13 classes cannot be hard-merged with AntMoving 5-class head; upstream code pins torch<2.0.")
