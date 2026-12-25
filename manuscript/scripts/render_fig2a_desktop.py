#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Desktop Helper: Render Real Fig. 2 Panel A (Deterministic Single AntMoving val Sample).

Run this script on the desktop workstation where `data/AntMoving_Dataset_Clean`,
`deliverables/{data_manifest,split_candidate}.csv`, and `runs/p2_pilot/rgb_full_s42/best.pt`
are present.

Protocol guarantees (fixing prior P0-1 silent-fallback bug):
  1. Calls the exact experimental transform `fg_bg_mask_controls.intervene_ctrl(bgr, gt_boxes, mode, image_id=img_id)`
     with ZERO silent fallback to the original image.
  2. Asserts non-trivial pixel modification (mean absolute BGR diff > 1.0) for every variant != "none".
  3. Selects a single `val` image containing `bear_white` deterministically (median largest `bear_white`
     GT box area across `val`, NOT cherry-picked best-case).
  4. Saves full provenance sidecar JSON (`manuscript/figures/fig2a_provenance.json`) with image_id,
     checkpoint SHA-256, GT boxes, per-variant mean pixel delta, and predicted boxes/scores, explicitly
     recording that visualization uses `conf_thres=0.25` (distinct from COCOeval's `conf_thres=0.001`).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

VARIANTS = ["none", "bg_gray", "bg_gray_soft", "bg_gray_dilate", "gray_random_boxes"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_counterfactual_strict(bgr: np.ndarray, gt_boxes: list[tuple[float, float, float, float]],
                                variant: str, image_id: str, min_mean_abs_diff: float = 1.0) -> tuple[np.ndarray, float]:
    """Invoke exact `fg_bg_mask_controls.intervene_ctrl` and verify actual image change."""
    import fg_bg_mask_controls as FGM

    if not hasattr(FGM, "intervene_ctrl"):
        raise RuntimeError("fg_bg_mask_controls.intervene_ctrl not found; refusing silent fallback.")
    img_v = FGM.intervene_ctrl(bgr, gt_boxes, variant, image_id=image_id)
    mean_diff = float(np.mean(np.abs(img_v.astype(np.float32) - bgr.astype(np.float32))))
    if variant != "none" and mean_diff <= min_mean_abs_diff:
        raise RuntimeError(
            f"Counterfactual variant '{variant}' produced negligible image change "
            f"(mean_abs_diff={mean_diff:.4f} <= {min_mean_abs_diff}); aborting."
        )
    return img_v, mean_diff


def main():
    ap = argparse.ArgumentParser(description="Render real Fig. 2(a) counterfactual sample panel on desktop.")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "p2_pilot", "rgb_full_s42", "best.pt"))
    ap.add_argument("--vis-conf", type=float, default=0.25,
                    help="Display-only confidence threshold (COCOeval uses 0.001).")
    ap.add_argument("--out-png", default=os.path.join(ROOT, "manuscript", "figures", "fig2a_real_panel.png"))
    ap.add_argument("--out-meta", default=os.path.join(ROOT, "manuscript", "figures", "fig2a_provenance.json"))
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        print(f"ERROR: Checkpoint not found: {args.ckpt}", file=sys.stderr)
        print("Run this script on the desktop workstation with local runs/ and private AntMoving data.", file=sys.stderr)
        sys.exit(1)

    import cv2
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from visage import data as D, sampling as S, external as X
    from train_pilot import build_model
    from ultralytics.utils.nms import non_max_suppression

    ds_cfg = X.resolve_dataset("antmoving", ROOT)
    rows = sorted(D.load_split_manifest(ds_cfg["manifest_csv"], ds_cfg["split_csv"], split_value="val"),
                  key=lambda r: r["image_id"])
    c2i = {c: i for i, c in enumerate(ds_cfg["classes"])}
    white_id = c2i["bear_white"]

    # Deterministic selection: image whose largest bear_white GT box has median area across val
    cands = []
    for r in rows:
        W, H = int(float(r["width"])), int(float(r["height"]))
        xml_p = os.path.join(ds_cfg["dataset_root"], os.path.splitext(r["relative_image_path"])[0] + ".xml")
        objs = D.parse_voc_objects(xml_p, W, H, classes=ds_cfg["classes"])
        wb = [o for o in objs if o[0] == white_id]
        if wb:
            max_area = max((o[3] - o[1]) * (o[4] - o[2]) for o in wb)
            cands.append((max_area, r["image_id"], r, objs))
    if not cands:
        raise RuntimeError("No bear_white GT candidates found in AntMoving val split.")
    cands.sort(key=lambda t: (t[0], t[1]))
    median_area, img_id, row, objs = cands[len(cands) // 2]

    img_path = os.path.join(ds_cfg["dataset_root"], row["relative_image_path"])
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {img_path}")
    gt_boxes = [(float(o[1]), float(o[2]), float(o[3]), float(o[4])) for o in objs]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(len(ds_cfg["classes"]), "yolo11n.yaml").to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    H0, W0 = bgr.shape[:2]
    geom = S.letterbox_geometry(W0, H0, 160)
    fig, axes = plt.subplots(1, len(VARIANTS), figsize=(10.5, 2.55))

    provenance = {
        "image_id": img_id,
        "relative_image_path": row["relative_image_path"],
        "selection_rule": "median largest bear_white GT box area across AntMoving val",
        "median_bear_white_area_px2": float(median_area),
        "n_val_candidates": len(cands),
        "checkpoint_path": os.path.relpath(args.ckpt, ROOT),
        "checkpoint_sha256": sha256_file(args.ckpt),
        "transform_interface": "scripts/fg_bg_mask_controls.py:intervene_ctrl",
        "vis_conf_thres": float(args.vis_conf),
        "cocoeval_conf_thres": 0.001,
        "gt_boxes_xyxy": gt_boxes,
        "bear_white_gt_boxes_xyxy": [
            [float(o[1]), float(o[2]), float(o[3]), float(o[4])] for o in objs if o[0] == white_id
        ],
        "variants": {},
    }

    for ax, v in zip(axes, VARIANTS):
        img_v, mean_diff = apply_counterfactual_strict(bgr, gt_boxes, v, image_id=img_id)
        rgb_vis = cv2.cvtColor(img_v, cv2.COLOR_BGR2RGB)
        t = S.sample_condition(img_v, "rgb_full", 160) / np.float32(255.0)
        with torch.no_grad():
            pred = model(torch.from_numpy(np.ascontiguousarray(t))[None].to(device))
            pred = pred[0] if isinstance(pred, (list, tuple)) else pred
            dets = non_max_suppression(pred, conf_thres=args.vis_conf, iou_thres=0.7, max_det=300, nc=len(ds_cfg["classes"]))[0]
        ax.imshow(rgb_vis)
        for o in objs:
            if o[0] == white_id:
                ax.add_patch(plt.Rectangle((o[1], o[2]), o[3] - o[1], o[4] - o[2],
                                           fill=False, edgecolor="#009E73", linestyle="--", linewidth=1.4))
        white_preds = []
        if dets is not None and len(dets) > 0:
            arr = dets.detach().cpu().numpy()
            orig_b = S.boxes_from_letterbox(arr[:, :4], geom)
            for b, sc, cl in zip(orig_b, arr[:, 4], arr[:, 5]):
                if int(cl) == white_id:
                    white_preds.append({"bbox_xyxy": [round(float(x), 2) for x in b], "score": round(float(sc), 4)})
                    ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                               fill=False, edgecolor="#E69F00", linewidth=1.6))
                    ax.text(b[0], max(0, b[1] - 4), f"white {sc:.2f}", color="#E69F00", fontsize=6.5, fontweight="bold")
        provenance["variants"][v] = {
            "mean_abs_bgr_diff": round(mean_diff, 4),
            "n_bear_white_preds_vis": len(white_preds),
            "bear_white_preds_vis": white_preds,
        }
        ax.set_title(v, fontsize=8)
        ax.axis("off")

    fig.suptitle(
        f"Deterministic median-area bear_white val sample (id={img_id}) | dashed green=GT, solid orange=pred (vis conf>={args.vis_conf:.2f})",
        fontsize=7.6,
    )
    os.makedirs(os.path.dirname(args.out_png), exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    print(f"Rendered verified real Fig. 2A panel -> {args.out_png}")
    print(f"Wrote provenance sidecar -> {args.out_meta}")


if __name__ == "__main__":
    main()
