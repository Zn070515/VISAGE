# -*- coding: utf-8 -*-
"""Prepare TiROD (external dataset) for VISAGE: manifest, annotation JSONL and frame-isolated splits.

Protocol `tirod_v1` (pre-registered external validation design, written before any model is trained on TiROD):
- Environment-level hold-out: all of Domain5 is OOD (never used in train/val/id_test).
- Training/ID splits come only from Domains 1-4, condition `High` (normal illumination/weather):
  each folder's frame sequence is split by CONTIGUOUS TIME BLOCKS, not random frames:
  frames [0, 70%] train, embargo gap, (70%, 85%] val, embargo gap, (85%, 100%] id_test,
  with a 1% length embargo (at least 10 frames) at each boundary to avoid adjacent-frame leakage.
- Whole Domain5 folders are each a separate OOD evaluation split:
  venue_high (Domain5/High), venue_low (Domain5/Low), venue_fog (Domain5/*Fog), venue_rain (Domain5/*Rain).
- Domains1-4 non-High conditions are marked split `aux_condition_shift` (not part of primary train/eval;
  they share frame numbers/scenes with High condition and must not be used as independent samples).
- `group_id` is a 30-frame contiguous block within a folder/split (groups never cross splits).
- TiROD has 13 classes; class taxonomy is kept as provided by the dataset (cannot be merged into AntMoving 5 classes).
"""
import os, sys, re, csv, json, hashlib, argparse, datetime, collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIROD_CLASSES = ["bag", "bottle", "cardboard box", "chair", "potted plant", "traffic cone", "trashcan",
                 "ball", "broom", "garden hose", "bucket", "bycicle", "gardening tool"]
CONDITIONS = ["High", "Low", "High_Fog", "High_Rain", "Low_Fog", "Low_Rain"]
ALL_DOMAINS = ["Domain1", "Domain2", "Domain3", "Domain4", "Domain5"]
# Folders that actually ship annotations in the Hugging Face release (16 of 30 domain/condition folders).
EXPECTED_ANNOTATED_FOLDERS = (
    "Domain1/High", "Domain1/Low",
    "Domain2/High", "Domain2/Low",
    "Domain3/High", "Domain3/Low",
    "Domain4/High", "Domain4/High_Fog", "Domain4/High_Rain", "Domain4/Low",
    "Domain5/High", "Domain5/High_Fog", "Domain5/High_Rain",
    "Domain5/Low", "Domain5/Low_Fog", "Domain5/Low_Rain",
)
KNOWN_UNANNOTATED_FOLDERS = tuple(sorted(
    {f"{d}/{c}" for d in ALL_DOMAINS for c in CONDITIONS} - set(EXPECTED_ANNOTATED_FOLDERS)
))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_num(name):
    m = re.search(r"frame(\d+)", name)
    return int(m.group(1)) if m else None


def split_for_domain_high(frames, block_size=30, train_frac=0.70, val_frac=0.15):
    """Assign contiguous 30-frame blocks to train/val/id_test for Domains1-4 High.

    Splits are made at block granularity; one full 30-frame block is dropped as an embargo between
    adjacent splits, so a temporal block (group_id) never crosses a split boundary.
    """
    fs = sorted(frames)
    if not fs:
        return {}
    blocks = sorted({(fr - 1) // block_size for fr in fs})
    nb = len(blocks)
    cut1 = int(round(train_frac * nb))
    cut2 = int(round((train_frac + val_frac) * nb))
    if not (cut1 >= 2 and cut2 >= cut1 + 2 and cut2 < nb):
        raise ValueError(f"too few 30-frame blocks (nb={nb}; cut1={cut1}, cut2={cut2}) to create non-empty train/val/id_test splits with one-block embargoes")
    train_blocks = set(blocks[:max(0, cut1 - 1)])
    val_blocks = set(blocks[cut1:max(cut1, cut2 - 1)])
    id_blocks = set(blocks[cut2:])
    out = {}
    for fr in fs:
        bi = (fr - 1) // block_size
        if bi in train_blocks:
            sp = "train"
        elif bi in val_blocks:
            sp = "val"
        elif bi in id_blocks:
            sp = "id_test"
        else:
            sp = None  # embargo block -> excluded from primary splits
        out[fr] = sp
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "TiROD"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "deliverables"))
    ap.add_argument("--allow_partial", action="store_true")
    args = ap.parse_args()

    ann_by_folder = {}
    for domain in ALL_DOMAINS:
        for cond in CONDITIONS:
            folder = os.path.join(args.root, domain, cond)
            annp = os.path.join(folder, "annotations", "combined_annotations.json")
            if os.path.exists(annp):
                ann_by_folder[(domain, cond)] = (folder, annp)
    present_folders = {f"{d}/{c}" for (d, c) in ann_by_folder}
    missing_expected = [f for f in EXPECTED_ANNOTATED_FOLDERS if f not in present_folders]
    # Known upstream-unannotated folders are ignored by design; expected annotated folders missing => incomplete download.
    if missing_expected and not args.allow_partial:
        raise SystemExit(f"missing {len(missing_expected)} expected annotated TiROD folders: {missing_expected}")
    unannotated = sorted(KNOWN_UNANNOTATED_FOLDERS)

    rows = []
    ann_out = []
    split_rows = []
    per_split = collections.Counter()
    for (domain, cond), (folder, annp) in sorted(ann_by_folder.items()):
        d = json.load(open(annp, encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d.get("categories", [])}
        img_by_id = {im["id"]: im for im in d["images"]}
        anns_by_img = collections.defaultdict(list)
        for a in d.get("annotations", []):
            anns_by_img[a["image_id"]].append(a)
        frame_set = sorted({frame_num(im["file_name"]) for im in d["images"] if frame_num(im["file_name"]) is not None})
        if (domain, cond) in [("Domain1", "High"), ("Domain2", "High"), ("Domain3", "High"), ("Domain4", "High")]:
            frame_split = split_for_domain_high(frame_set)
        else:
            frame_split = None
        for im in sorted(d["images"], key=lambda x: (frame_num(x["file_name"]) or 0, x["file_name"])):
            fn = im["file_name"]
            fr = frame_num(fn)
            if (domain, cond) in [("Domain1", "High"), ("Domain2", "High"), ("Domain3", "High"), ("Domain4", "High")]:
                sp = frame_split.get(fr)
            elif domain == "Domain5":
                if cond == "High":
                    sp = "venue_high"
                elif cond == "Low":
                    sp = "venue_low"
                elif cond.endswith("_Fog"):
                    sp = "venue_fog"
                elif cond.endswith("_Rain"):
                    sp = "venue_rain"
                else:
                    sp = "venue_other"
            else:
                sp = "aux_condition_shift"
            rel = os.path.join(domain, cond, "images", "test" if False else "", fn)  # resolve below
            # actual image path search
            cand1 = os.path.join(domain, cond, "images", fn)
            cand2 = os.path.join(domain, cond, "images", "train", fn)
            cand3 = os.path.join(domain, cond, "images", "val", fn)
            cand4 = os.path.join(domain, cond, "images", "test", fn)
            for cand in (cand1, cand2, cand3, cand4):
                if os.path.exists(os.path.join(args.root, cand)):
                    rel = cand
                    break
            else:
                rel = cand1
            objs = []
            raw_anns = anns_by_img.get(im["id"], [])
            for a in raw_anns:
                x, y, w, h = [float(v) for v in a["bbox"]]
                x1, y1, x2, y2 = x, y, x + w, y + h
                W, H = int(im.get("width", 640)), int(im.get("height", 480))
                if not (x2 > x1 and y2 > y1 and 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
                    continue
                objs.append({"class_name": cats.get(a["category_id"], str(a["category_id"])), "bbox_xyxy": [x1, y1, x2, y2],
                             "difficult": int(a.get("iscrowd", 0)),
                             "attributes": a.get("attributes", {})})
            iid = f"{domain}_{cond}_{fr if fr is not None else fn}"
            # lineage-aware IDs (split is derived from temporal_group_id, never encoded into the group ID)
            cond_base = "High" if cond.startswith("High") else ("Low" if cond.startswith("Low") else cond)
            suffix = str(fr) if fr is not None else os.path.splitext(fn)[0]
            capture_id = f"{domain}/{cond}"
            frame_id = f"{domain}/{cond}/frame{suffix}"
            lineage_id = f"{domain}/{cond_base}/frame{suffix}"
            grp = f"{domain}/{cond}/seg{((fr - 1) // 30) if fr is not None else os.path.splitext(fn)[0]}"
            row = {
                "image_id": iid, "relative_image_path": rel.replace("\\", "/"),
                "relative_xml_path": "", "md5": "", "width": int(im.get("width", 640)), "height": int(im.get("height", 480)),
                "source": f"TiROD/{domain}/{cond}", "class_set": "|".join(sorted(set(o["class_name"] for o in objs))),
                "n_valid": len(objs), "n_invalid": len(raw_anns) - len(objs), "provenance_status": "tirod", "group_id": grp,
                "group_reason": "contiguous_30frame_block", "quality_flags": "", "include": "True",
                "exclusion_reason": "", "domain": domain, "condition": cond, "frame_num": fr,
                "capture_id": capture_id, "frame_id": frame_id, "lineage_id": lineage_id, "temporal_group_id": grp,
            }
            rows.append(row)
            ann_out.append({"image_id": iid, "width": row["width"], "height": row["height"],
                            "relative_image_path": row["relative_image_path"], "objects": objs})
            if sp is not None:
                split_rows.append({"image_id": iid, "split": sp if sp != "aux_condition_shift" else "aux_condition_shift", "group_id": grp,
                                   "domain": domain, "condition": cond, "capture_id": capture_id, "frame_id": frame_id, "lineage_id": lineage_id})
                per_split[sp] += 1
    missing_images = [r["image_id"] for r in rows if not os.path.exists(os.path.join(args.root, r["relative_image_path"]))]
    if missing_images and not args.allow_partial:
        raise SystemExit(f"{len(missing_images)} image files missing under {args.root} (download incomplete); first: {missing_images[:5]}")
    os.makedirs(args.out_dir, exist_ok=True)
    manp = os.path.join(args.out_dir, "tirod_manifest.csv")
    fields = ["image_id", "relative_image_path", "relative_xml_path", "md5", "width", "height", "source", "class_set",
              "n_valid", "n_invalid", "provenance_status", "group_id", "group_reason", "quality_flags", "include",
              "exclusion_reason", "domain", "condition", "frame_num", "capture_id", "frame_id", "lineage_id", "temporal_group_id"]
    with open(manp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    annp_out = os.path.join(args.out_dir, "tirod_annotations.jsonl")
    with open(annp_out, "w", encoding="utf-8") as f:
        for a in ann_out:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    splp = os.path.join(args.out_dir, "tirod_split.csv")
    with open(splp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "split", "group_id", "domain", "condition", "capture_id", "frame_id", "lineage_id"])
        w.writeheader()
        for r in split_rows:
            w.writerow(r)
    dv = {"data_version": "tirod_v1_2026-12-18_r3", "protocol": "tirod_v1", "classes": TIROD_CLASSES,
          "id_semantics": {"capture_id": "domain/condition folder", "frame_id": "domain/condition/frameN",
                           "lineage_id": "domain/(High|Low)/frameN (weather Fog/Rain derived from same frame share lineage_id)",
                           "temporal_group_id": "domain/condition/30-frame block; split is derived from these groups and blocks never cross splits"},
          "folders": sorted([f"{d}/{c}" for (d, c) in ann_by_folder]),
          "expected_annotated_folders": list(EXPECTED_ANNOTATED_FOLDERS),
          "missing_expected_annotated": missing_expected,
          "unannotated_folders_ignored": unannotated,
          "n_images": len(rows), "split_counts": dict(per_split),
          "rule": "Domain5 all conditions OOD (weather Fog/Rain share lineage with High/Low frames); Domains1-4 High split at 30-frame block granularity into 70/15/15 with one full 30-frame embargo block between adjacent splits; group_id=30-frame block independent of split.",
          "files_sha256": {"manifest": sha256_file(manp), "annotations": sha256_file(annp_out), "split": sha256_file(splp)},
          "created": datetime.datetime.now().isoformat(timespec="seconds")}
    dvp = os.path.join(args.out_dir, "tirod_data_version.json")
    json.dump(dv, open(dvp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"n_images": len(rows), "n_missing_images": len(missing_images), "split_counts": dict(per_split), "manifest": manp, "split": splp,
                      "annotations": annp_out, "data_version": dvp}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
