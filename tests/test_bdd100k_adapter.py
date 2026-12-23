# -*- coding: utf-8 -*-
"""Synthetic end-to-end unit tests for the BDD100K dataset adapter, preparer, and single-pass BN hooks.

Requires NO real BDD100K download; constructs minimal synthetic 1280x720 images and Detection 2020 JSONs
in a temporary directory to verify:
  1. Official 10-class taxonomy & explicit distractor exclusion (`other person`/`other vehicle`/`trailer`).
  2. Prefix-grouped disjoint split assignment (`train`/`val`/`calib_day`/`calib_night`/`id_test`/`venue_night`)
     and exclusion of `dawn/dusk` and `undefined`.
  3. Exact symmetric letterbox geometry at R=320 and R=640 (`1280x720 -> 320x180 + pad70` / `640x360 + pad140`).
  4. `VisageDataset` + `JsonlAnnotationLoader` end-to-end tensor/box loading and `resolve_dataset("bdd100k")`.
  5. Mathematical equivalence (<1e-5) of single-pass multi-hook BN stats vs per-layer sequential calls on
     independent single layers.
"""
from __future__ import annotations
import os, sys, json, subprocess
import numpy as np
import cv2
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from visage import sampling as S, data as D, external as X


def _write_dummy_jpg(path: str, val: int, W: int = 1280, H: int = 720):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = np.full((H, W, 3), val, dtype=np.uint8)
    cv2.imwrite(path, img)


def test_bdd100k_letterbox_exact_symmetry():
    g320 = S.letterbox_geometry(1280, 720, 320)
    assert g320["nw"] == 320 and g320["nh"] == 180
    assert g320["pad_left"] == 0 and g320["pad_right"] == 0
    assert g320["pad_top"] == 70 and g320["pad_bottom"] == 70

    g640 = S.letterbox_geometry(1280, 720, 640)
    assert g640["nw"] == 640 and g640["nh"] == 360
    assert g640["pad_left"] == 0 and g640["pad_right"] == 0
    assert g640["pad_top"] == 140 and g640["pad_bottom"] == 140


def test_prepare_bdd100k_and_dataset_adapter(tmp_path):
    root = tmp_path / "BDD100K"
    tr_img = root / "images" / "100k" / "train"
    va_img = root / "images" / "100k" / "val"
    lbl_dir = root / "labels" / "det_20"
    lbl_dir.mkdir(parents=True)

    tr_records = []
    # 12 daytime images (6 prefixes x 2 frames), 4 night images, 2 dawn/dusk, 1 undefined
    for p in range(6):
        for f in range(2):
            nm = f"aaa0000{p}-0000000{f}.jpg"
            _write_dummy_jpg(str(tr_img / nm), 180)
            tr_records.append({
                "name": nm,
                "attributes": {"weather": "clear", "scene": "city street", "timeofday": "daytime"},
                "labels": [
                    {"category": "car", "box2d": {"x1": 100.0, "y1": 200.0, "x2": 300.0, "y2": 400.0}},
                    {"category": "other vehicle", "box2d": {"x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 50.0}},
                    {"category": "trailer", "box2d": {"x1": 20.0, "y1": 20.0, "x2": 60.0, "y2": 60.0}},
                ],
            })
    for i in range(4):
        nm = f"bbb0000{i}-00000001.jpg"
        _write_dummy_jpg(str(tr_img / nm), 40)
        tr_records.append({
            "name": nm,
            "attributes": {"weather": "clear", "scene": "highway", "timeofday": "night"},
            "labels": [{"category": "pedestrian", "box2d": {"x1": 50.0, "y1": 100.0, "x2": 120.0, "y2": 300.0}}],
        })
    for tod, nm in [("dawn/dusk", "ccc00001-00000001.jpg"), ("undefined", "ccc00002-00000001.jpg")]:
        _write_dummy_jpg(str(tr_img / nm), 100)
        tr_records.append({"name": nm, "attributes": {"weather": "clear", "scene": "city street", "timeofday": tod}, "labels": []})

    va_records = []
    for i, tod in enumerate(["daytime", "daytime", "night", "night", "dawn/dusk"]):
        nm = f"ddd0000{i}-00000001.jpg"
        _write_dummy_jpg(str(va_img / nm), 160 if tod == "daytime" else 35)
        va_records.append({
            "name": nm,
            "attributes": {"weather": "clear", "scene": "city street", "timeofday": tod},
            "labels": [
                {"category": "traffic sign", "box2d": {"x1": 400.0, "y1": 100.0, "x2": 480.0, "y2": 180.0}},
                {"category": "other person", "box2d": {"x1": 10.0, "y1": 10.0, "x2": 40.0, "y2": 60.0}},
            ],
        })

    (lbl_dir / "det_train.json").write_text(json.dumps(tr_records), encoding="utf-8")
    (lbl_dir / "det_val.json").write_text(json.dumps(va_records), encoding="utf-8")

    out_dir = tmp_path / "deliverables"
    res = subprocess.run([
        sys.executable, os.path.join(ROOT, "scripts", "prepare_bdd100k.py"),
        "--root", str(root), "--out-dir", str(out_dir),
        "--n_train", "6", "--n_val", "2", "--n_calib_day", "2", "--n_calib_night", "3",
        "--seed", "20261223",
    ], capture_output=True, text=True, check=True)
    summary = json.loads(res.stdout)
    assert summary["split_counts"]["train"] == 6
    assert summary["split_counts"]["val"] == 2
    assert summary["split_counts"]["calib_day"] == 2
    assert summary["split_counts"]["calib_night"] == 3
    assert summary["split_counts"]["id_test"] == 2
    assert summary["split_counts"]["venue_night"] == 2

    dv = json.loads((out_dir / "bdd100k_data_version.json").read_text(encoding="utf-8"))
    assert tuple(dv["classes"]) == X.BDD100K_CLASSES
    assert dv["parse_stats"]["official_train"]["distractor_boxes_excluded"]["other vehicle"] == 12
    assert dv["parse_stats"]["official_train"]["distractor_boxes_excluded"]["trailer"] == 12
    assert dv["parse_stats"]["official_val"]["distractor_boxes_excluded"]["other person"] == 5

    # Verify strict load_split_manifest & VisageDataset with JsonlAnnotationLoader
    ds_cfg = X.resolve_dataset(
        "bdd100k", ROOT,
        manifest_csv=str(out_dir / "bdd100k_manifest.csv"),
        split_csv=str(out_dir / "bdd100k_split.csv"),
        dataset_root=str(root),
        annotation_jsonl=str(out_dir / "bdd100k_annotations.jsonl"),
    )
    assert len(ds_cfg["classes"]) == 10
    for sp in ("train", "val", "calib_day", "calib_night", "id_test", "venue_night"):
        rows = D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value=sp)
        ds = D.VisageDataset(rows, ds_cfg["dataset_root"], "rgb_full", train=(sp == "train"), R=320,
                             classes=ds_cfg["classes"], annotation_loader=ds_cfg["annotation_loader"])
        item = ds[0]
        assert tuple(item["img"].shape) == (3, 320, 320)
        assert item["cls"].shape[0] == 1  # distractors excluded, only 1 valid box


def test_single_pass_multi_hook_matches_per_layer():
    import bn_ablation as AB
    from bn_safety_observables import exact_stats_multi_layer_single_pass

    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1, bias=False),
        torch.nn.BatchNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 12, 3, padding=1, bias=False),
        torch.nn.BatchNorm2d(12),
    ).eval()
    x = torch.randn(10, 3, 32, 32)
    layers = ["1", "4"]
    multi = exact_stats_multi_layer_single_pass(net, x, torch.device("cpu"), layers, batch_size=4)
    for ln in layers:
        m_ref, v_ref = AB.exact_stats_for_layer(net, x, torch.device("cpu"), ln, batch_size=4)
        m_got, v_got = multi[ln]
        assert torch.allclose(m_ref, m_got, atol=1e-5, rtol=1e-5)
        assert torch.allclose(v_ref, v_got, atol=1e-5, rtol=1e-5)


def test_bdd100k_blind_default_and_canonical_synth_scale():
    from bdd100k_eval_suite import apply_content_brightness_scale, ScaledContentViewDataset

    cfg = X.resolve_dataset("bdd100k", ROOT)
    assert cfg["default_eval_splits"] == "val", "BDD100K training must default to val-only to prevent accidental unblinding"

    # Verify canonical content brightness scaling preserves letterbox padding (114/255) and matches ScaledContentViewDataset bit-for-bit
    arr = torch.full((2, 3, 320, 320), 114, dtype=torch.uint8)
    arr[:, :, 70:250, 0:320] = 200
    cbox = (70, 250, 0, 320)
    scaled_batch = apply_content_brightness_scale(arr, 0.55, cbox)
    assert torch.allclose(scaled_batch[:, :, :70, :], torch.tensor(114.0 / 255.0))
    assert torch.allclose(scaled_batch[:, :, 250:, :], torch.tensor(114.0 / 255.0))
    assert torch.allclose(scaled_batch[:, :, 70:250, :], torch.tensor(110.0 / 255.0))

    class _DummyBase:
        def __init__(self, t):
            self.arr = t
            self.rows = [{"image_id": f"im{i}", "height": 720, "width": 1280} for i in range(t.shape[0])]
        def __len__(self):
            return self.arr.shape[0]

    ds = ScaledContentViewDataset(_DummyBase(arr), 0.55, *cbox)
    assert torch.equal(ds[0]["img"], scaled_batch[0])
    assert torch.equal(ds[1]["img"], scaled_batch[1])
