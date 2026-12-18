# -*- coding: utf-8 -*-
"""Lightweight dataset/sampling/run specifications (optional config objects; default behavior unchanged)."""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class DatasetSpec:
    name: str = "AntMoving-clean"
    class_names: Tuple[str, ...] = ("baseball", "bear_brown", "bear_white", "sandbag_blue", "sandbag_red")
    data_root: str = "data/AntMoving_Dataset_Clean"
    manifest_csv: str = "deliverables/data_manifest.csv"
    split_csv: str = "deliverables/split_candidate.csv"
    bbox_convention: str = "continuous_xyxy_no_pm1"


@dataclass(frozen=True)
class SamplingSpec:
    condition_id: str = "rgb_full"
    R: int = 160
    protocol: str = "letterbox"  # or "content_first"
    pad_value: int = 128
    normalize: str = "x/255.0"


@dataclass(frozen=True)
class RunSpec:
    run_id: str = "pilot"
    seed: int = 42
    epochs: int = 20
    batch_size: int = 64
    imgsz: int = 160
    hflip: float = 0.5
    optimizer: str = "SGD"
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 5e-4
    warmup_epochs: float = 3.0
    extra: dict = field(default_factory=dict)
