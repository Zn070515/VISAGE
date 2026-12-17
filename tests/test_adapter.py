# -*- coding: utf-8 -*-
"""T4 integration test: explicit-tensor adapter preserves channel order and exact /255 normalization."""
import os, sys
import pytest
import numpy as np
import cv2
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from visage import sampling as S
from visage import data as D

ROOT = os.environ.get("VISAGE_DATA_ROOT", os.path.join(os.path.dirname(__file__), "..", "data", "AntMoving_Dataset_Clean"))
MAN = os.environ.get("VISAGE_DATA_MANIFEST", "deliverables/data_manifest.csv")
SPL = os.environ.get("VISAGE_SPLIT_CSV", "deliverables/split_candidate.csv")

pytestmark = pytest.mark.skipif(not (os.path.isdir(ROOT) and os.path.isfile(MAN) and os.path.isfile(SPL)), reason="private dataset/manifests not included in public repository")


def _rows(n=3):
    rows = D.load_split_manifest(MAN, SPL, split_value="train")
    # find rows covering 320x240 and 640x480 if possible
    by = {}
    for r in rows:
        key = (r["width"], r["height"])
        if key not in by:
            by[key] = r
        if len(by) >= 2 and len(rows) >= 0:
            pass
    picks = list(by.values())[:2]
    for r in rows:
        if len(picks) >= n:
            break
        if r not in picks:
            picks.append(r)
    return picks


def test_t4_adapter_exact_tensor_all_conditions():
    rows = _rows(3)
    for cid in S.CONDITION_IDS:
        ds = D.VisageDataset(rows, ROOT, cid, train=False)
        assert len(ds) == len(rows)
        for i, r in enumerate(ds.rows):
            out = ds[i]
            bgr = cv2.imread(os.path.join(ROOT, r["relative_image_path"]), cv2.IMREAD_COLOR)
            expected = S.sample_condition(bgr, cid)
            got = out["img"].numpy() * np.float32(255.0)
            assert out["img"].shape == (3, 160, 160) and out["img"].dtype == torch.float32
            assert np.allclose(got, expected, atol=1e-4), cid
            # normalization is exactly /255 only
            assert float(out["img"].min()) >= 0.0 and float(out["img"].max()) <= 1.0
        if cid == "luma_only":
            out = ds[0]; assert torch.allclose(out["img"][1], torch.full_like(out["img"][1], 128.0 / 255.0))
            assert torch.allclose(out["img"][2], torch.full_like(out["img"][2], 128.0 / 255.0))
        if cid == "chroma_only":
            out = ds[0]; assert torch.allclose(out["img"][0], torch.full_like(out["img"][0], 128.0 / 255.0))
        if cid in ("ycc_full", "luma75", "balanced75", "chroma75"):
            # channel 0 is Y, not R: compare to cvtColor output
            bgr = cv2.imread(os.path.join(ROOT, ds.rows[0]["relative_image_path"]), cv2.IMREAD_COLOR)
            canvas, _ = S.letterbox(bgr)
            ycc = cv2.cvtColor(canvas, cv2.COLOR_BGR2YCrCb).astype(np.float32)
            if cid in ("ycc_full",):
                assert np.allclose(ds[0]["img"].numpy() * 255.0, ycc.transpose(2, 0, 1), atol=1e-4)


def test_t4_eval_deterministic_and_no_augmentation():
    rows = _rows(3)
    ds = D.VisageDataset(rows, ROOT, "luma75", train=False)
    a = ds[0]["img"].clone(); b = ds[0]["img"].clone()
    assert torch.equal(a, b)
    # even with train=True hflip=1.0, flipping both image and boxes is deterministic given epoch/seed
    ds2 = D.VisageDataset(rows, ROOT, "luma75", train=True, hflip=1.0, seed=42)
    ds2.set_epoch(0)
    x1 = ds2[0]; x2 = ds2[0]
    assert torch.equal(x1["img"], x2["img"])
    # flip of pixel values corresponds to horizontal mirror of the non-augmented sampled tensor
    ds_eval = D.VisageDataset(rows, ROOT, "luma75", train=False)
    t0 = ds_eval[0]["img"]
    assert torch.allclose(x1["img"], torch.flip(t0, dims=[2]), atol=1e-5)


def test_t4_conditions_differ_and_labels_consistent():
    rows = _rows(1)
    ds_a = D.VisageDataset(rows, ROOT, "luma75", train=False)
    ds_b = D.VisageDataset(rows, ROOT, "chroma75", train=False)
    assert not torch.allclose(ds_a[0]["img"], ds_b[0]["img"])
    # labels identical across conditions
    assert torch.equal(ds_a[0]["bboxes"], ds_b[0]["bboxes"])
    assert torch.equal(ds_a[0]["cls"], ds_b[0]["cls"])
    # boxes normalized xywh within [0,1], positive
    bb = ds_a[0]["bboxes"].numpy()
    assert (bb[:, 2] > 0).all() and (bb[:, 3] > 0).all()
    assert (bb >= 0).all() and (bb <= 1).all()
    # collate works and batch keeps exact tensor
    batch = D.collate_train([ds_a[0], ds_a[0]])
    assert batch["img"].shape == (2, 3, 160, 160)
    assert batch["bboxes"].shape[1] == 4 and batch["batch_idx"].shape[0] == batch["cls"].shape[0]
