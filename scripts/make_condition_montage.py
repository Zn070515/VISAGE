# -*- coding: utf-8 -*-
"""Save fixed-batch visual montage of all 8 sampling conditions (train/val only; not venue/confirmatory)."""
import argparse, os, sys, json
import numpy as np
import cv2
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from visage import sampling as S

CLASSES = ["baseball", "bear_brown", "bear_white", "sandbag_blue", "sandbag_red"]


def ycc_to_display_bgr(t):
    ycc = np.clip(t.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def rgb_to_display_bgr(t):
    rgb = np.clip(t.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="deliverables")
    ap.add_argument("--dataset-root", default=os.environ.get("VISAGE_DATA_ROOT", "data/AntMoving_Dataset_Clean"))
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="work/smoke/montage_conditions.jpg")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    import pandas as pd
    sc = pd.read_csv(os.path.join(args.split_dir, "split_candidate.csv"))
    dm = pd.read_csv(os.path.join(args.split_dir, "data_manifest.csv"))[["image_id", "relative_image_path"]]
    sub = sc[sc.split == args.split].merge(dm, on="image_id", how="left").copy()
    # stratified fixed pick: cover classes/sources deterministically
    order = sub.sort_values(["source", "class_set", "image_id"]).reset_index(drop=True)
    idx = np.linspace(0, len(order) - 1, args.n).round().astype(int)
    picks = order.iloc[idx]
    conds = S.CONDITION_IDS
    cell = 160
    W = len(conds) * (cell + 4) + 4
    H = len(picks) * (cell + 26) + 40
    canvas = Image.new("RGB", (W, H), (24, 24, 24))
    d = ImageDraw.Draw(canvas)
    for ci, c in enumerate(conds):
        d.text((4 + ci * (cell + 4) + 4, 8), f"{c} (B={S.budget_of(c)})", fill=(255, 255, 255))
    rec = []
    for ri, (_, r) in enumerate(picks.iterrows()):
        p = os.path.join(args.dataset_root, r["relative_image_path"])
        bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        assert bgr is not None, p
        y0 = 34 + ri * (cell + 26)
        d.text((4, y0 - 14), f"{r['image_id']} | {r['source']} | {r['class_set']}", fill=(220, 220, 220))
        for ci, c in enumerate(conds):
            t = S.sample_condition(bgr, c)
            vis = rgb_to_display_bgr(t) if c == "rgb_full" else ycc_to_display_bgr(t)
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            canvas.paste(Image.fromarray(vis_rgb), (4 + ci * (cell + 4), y0))
            # tensor stats for first row
            if ri == 0:
                rec.append({"image_id": r["image_id"], "condition": c, "shape": list(t.shape), "dtype": str(t.dtype),
                            "min": float(t.min()), "max": float(t.max()), "mean": float(t.mean()), "std": float(t.std())})
    canvas.save(args.out, quality=92)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"picked": picks[["image_id", "source", "class_set"]].to_dict(orient="records"), "row0_tensor_stats": rec}, f, ensure_ascii=False, indent=2)
    print("saved", args.out, "picks", len(picks))


if __name__ == "__main__":
    main()
