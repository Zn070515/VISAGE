#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Desktop Helper: Render Real Fig. 2 Panel A (Deterministic Single AntMoving val Sample).

Run this script on the desktop workstation where `data/AntMoving_Dataset_Clean`,
`deliverables/{data_manifest,split_candidate}.csv`, and `runs/p2_pilot/rgb_full_s42/best.pt`
are present. It selects a single `val` image containing `bear_white` deterministically
(median GT box area among images with >=1 `bear_white` GT, NOT cherry-picked best-case),
runs the 5 deterministic color counterfactuals (`none`, `bg_gray`, `bg_gray_soft`,
`bg_gray_dilate`, `gray_random_boxes`), overlays GT boxes (dashed green) vs. predicted
`bear_white` boxes (solid orange, conf>=0.25), and writes `manuscript/figures/fig2a_real_panel.png`.
Re-running `manuscript/scripts/generate_figures.py` will then automatically embed it into Fig. 2.
"""
from __future__ import annotations
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def main():
    ck_path = os.path.join(ROOT, "runs", "p2_pilot", "rgb_full_s42", "best.pt")
    if not os.path.exists(ck_path):
        print(f"Checkpoint not found: {ck_path}")
        print("Run this script on the desktop workstation with local runs/ and private AntMoving data.")
        sys.exit(1)

    import cv2
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from visage import data as D, sampling as S, external as X
    from train_pilot import build_model
    import fg_bg_mask_controls as FGM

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
    cands.sort(key=lambda t: (t[0], t[1]))
    _, img_id, row, objs = cands[len(cands) // 2]

    bgr = cv2.imread(os.path.join(ds_cfg["dataset_root"], row["relative_image_path"]), cv2.IMREAD_COLOR)
    gt_boxes = [(o[1], o[2], o[3], o[4]) for o in objs]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model = build_model(len(ds_cfg["classes"]), "yolo11n.yaml").to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    from ultralytics.utils.nms import non_max_suppression

    variants = ["none", "bg_gray", "bg_gray_soft", "bg_gray_dilate", "gray_random_boxes"]
    fig, axes = plt.subplots(1, len(variants), figsize=(10.5, 2.5))
    rng = np.random.default_rng(42)
    for ax, v in zip(axes, variants):
        img_v = FGM.apply_variant(bgr, gt_boxes, v, rng) if hasattr(FGM, "apply_variant") else bgr.copy()
        rgb_vis = cv2.cvtColor(img_v, cv2.COLOR_BGR2RGB)
        t = S.sample_condition(img_v, "rgb_full", 160) / 255.0
        with torch.no_grad():
            pred = model(torch.from_numpy(t)[None].to(device))
            pred = pred[0] if isinstance(pred, (list, tuple)) else pred
            dets = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.7, max_det=300, nc=5)[0]
        ax.imshow(rgb_vis)
        H0, W0 = bgr.shape[:2]
        geom = S.letterbox_geometry(W0, H0, 160)
        for o in objs:
            if o[0] == white_id:
                ax.add_patch(plt.Rectangle((o[1], o[2]), o[3] - o[1], o[4] - o[2],
                                           fill=False, edgecolor="#009E73", linestyle="--", linewidth=1.4))
        if dets is not None and len(dets) > 0:
            arr = dets.detach().cpu().numpy()
            orig_b = S.boxes_from_letterbox(arr[:, :4], geom)
            for b, sc, cl in zip(orig_b, arr[:, 4], arr[:, 5]):
                if int(cl) == white_id:
                    ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                               fill=False, edgecolor="#E69F00", linewidth=1.6))
                    ax.text(b[0], max(0, b[1] - 4), f"white {sc:.2f}", color="#E69F00", fontsize=6.5, fontweight="bold")
        ax.set_title(v, fontsize=8); ax.axis("off")

    fig.suptitle(f"Deterministic median-area bear_white val sample (id={img_id}) | dashed green=GT, solid orange=pred", fontsize=8)
    out_p = os.path.join(ROOT, "manuscript", "figures", "fig2a_real_panel.png")
    fig.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Rendered real Fig. 2A panel -> {out_p}")


if __name__ == "__main__":
    main()
