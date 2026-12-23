# -*- coding: utf-8 -*-
"""Prepare BDD100K (Detection 2020) for VISAGE: manifest, annotation JSONL, locked splits & audit.

Pre-registered external confirmatory protocol (`bdd100k_v1_day2night`):
- Official 10-class Detection 2020 taxonomy (`BDD100K_CLASSES`); distractor categories
  (`other person`, `other vehicle`, `trailer`) are explicitly excluded and audited.
- Official `train` split provides strictly disjoint subsets (grouped by 8-hex prefix so clips
  sharing a prefix never cross splits):
    - `train`       : ~10,000 daytime images (source training)
    - `val`         : ~1,500 daytime images (source dev / checkpoint selection / floor check)
    - `calib_day`   : ~1,000 daytime images (unlabeled source pool for synthetic dark calibration)
    - `calib_night` : ~1,000 night images (unlabeled target calibration pool)
- Official `val` split is strictly isolated as final test sets:
    - `id_test`     : ALL official val `timeofday == "daytime"` images
    - `venue_night` : ALL official val `timeofday == "night"` images
- `dawn/dusk` and `undefined` (or missing) timeofday images are excluded and reported separately.
- Emits SHA-256 checksums for source archives (when provided) and all generated manifests/splits,
  plus a comprehensive class-support / box-scale / weather / scene / prefix-overlap audit JSON.
"""
from __future__ import annotations
import os, sys, csv, json, hashlib, argparse, datetime, collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

BDD100K_CLASSES = (
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
)
BDD100K_CLASS_SET = set(BDD100K_CLASSES)
KNOWN_DISTRACTORS = frozenset({"other person", "other vehicle", "trailer"})
LEGACY_2018_MAP = {
    "person": "pedestrian",
    "motor": "motorcycle",
    "bike": "bicycle",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_sha256_from_rows(split_rows) -> str:
    pairs = sorted((r["image_id"], r["split"]) for r in split_rows)
    return hashlib.sha256("\n".join(f"{a}\t{b}" for a, b in pairs).encode()).hexdigest()


def _find_label_json(root: str, split_name: str, explicit: str | None) -> str:
    if explicit:
        if not os.path.exists(explicit):
            raise SystemExit(f"label JSON not found: {explicit}")
        return explicit
    cands = [
        os.path.join(root, "labels", "det_20", f"det_{split_name}.json"),
        os.path.join(root, "bdd100k", "labels", "det_20", f"det_{split_name}.json"),
        os.path.join(root, "det_20", f"det_{split_name}.json"),
        os.path.join(root, f"det_{split_name}.json"),
    ]
    for p in cands:
        if os.path.exists(p):
            return p
    raise SystemExit(f"could not locate det_{split_name}.json under {root}; tried {cands}")


def _find_image_dir(root: str, split_name: str, explicit: str | None) -> str:
    if explicit:
        if not os.path.isdir(explicit):
            raise SystemExit(f"image dir not found: {explicit}")
        return explicit
    cands = [
        os.path.join(root, "images", "100k", split_name),
        os.path.join(root, "bdd100k", "images", "100k", split_name),
        os.path.join(root, "100k", split_name),
        os.path.join(root, split_name),
    ]
    for p in cands:
        if os.path.isdir(p):
            return p
    raise SystemExit(f"could not locate 100k/{split_name} image dir under {root}; tried {cands}")


def _prefix_of(name: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0]
    return stem.split("-")[0] if "-" in stem else stem


def _iter_raw_records(source_path: str, src_split: str):
    """Yield normalized raw records from either a det_20 JSON list, a directory of per-image JSONs,
    or a zip archive containing `100k/{src_split}/*.json`."""
    import zipfile
    if os.path.isfile(source_path) and source_path.lower().endswith(".zip"):
        prefix = f"100k/{src_split}/"
        with zipfile.ZipFile(source_path) as zf:
            names = sorted(n for n in zf.namelist() if n.startswith(prefix) and n.endswith(".json"))
            for n in names:
                j = json.loads(zf.read(n))
                nm = str(j["name"])
                if not nm.lower().endswith(".jpg"):
                    nm = nm + ".jpg"
                lbs = []
                for fr in (j.get("frames") or []):
                    lbs.extend(fr.get("objects") or [])
                yield {"name": nm, "attributes": j.get("attributes") or {}, "labels": lbs}
    elif os.path.isdir(source_path):
        for fn in sorted(os.listdir(source_path)):
            if not fn.endswith(".json"):
                continue
            j = json.load(open(os.path.join(source_path, fn), encoding="utf-8"))
            nm = str(j["name"])
            if not nm.lower().endswith(".jpg"):
                nm = nm + ".jpg"
            lbs = []
            for fr in (j.get("frames") or []):
                lbs.extend(fr.get("objects") or [])
            yield {"name": nm, "attributes": j.get("attributes") or {}, "labels": lbs}
    else:
        raw = json.load(open(source_path, encoding="utf-8"))
        if not isinstance(raw, list):
            raise SystemExit(f"unexpected JSON format in {source_path}: expected list")
        for rec in raw:
            yield rec


def _parse_records(json_path: str, img_dir: str, root: str, src_split: str,
                   verify_dims: bool = True, allow_legacy_names: bool = False):
    """Parse det_20 JSON or per-image JSON archive into normalized records + exclusion/distractor counters."""
    from PIL import Image
    raw_iter = _iter_raw_records(json_path, src_split)

    records = []
    seen_names = set()
    total_raw = 0
    dup_names = 0
    missing_imgs = 0
    distractor_counts = collections.Counter()
    invalid_box_count = 0
    timeofday_counts = collections.Counter()

    for rec in raw_iter:
        total_raw += 1
        name = str(rec["name"])
        if name in seen_names:
            dup_names += 1
            continue
        seen_names.add(name)

        attrs = rec.get("attributes") or {}
        tod = str(attrs.get("timeofday", "undefined") or "undefined").strip().lower()
        weather = str(attrs.get("weather", "undefined") or "undefined").strip().lower()
        scene = str(attrs.get("scene", "undefined") or "undefined").strip().lower()
        timeofday_counts[tod] += 1

        img_abs = os.path.join(img_dir, name)
        if not os.path.exists(img_abs):
            missing_imgs += 1
            continue
        if verify_dims:
            with Image.open(img_abs) as im:
                W, H = im.size
        else:
            W, H = 1280, 720
        rel_path = os.path.relpath(img_abs, root).replace("\\", "/")

        objs = []
        n_invalid = 0
        for lb in (rec.get("labels") or []):
            b2d = lb.get("box2d")
            if not b2d:
                continue
            cat = str(lb.get("category", "")).strip()
            if cat in KNOWN_DISTRACTORS:
                distractor_counts[cat] += 1
                continue
            if cat not in BDD100K_CLASS_SET:
                if allow_legacy_names and cat in LEGACY_2018_MAP:
                    cat = LEGACY_2018_MAP[cat]
                else:
                    raise SystemExit(f"unexpected category {cat!r} in {json_path} ({name})")
            x1 = float(b2d["x1"]); y1 = float(b2d["y1"])
            x2 = float(b2d["x2"]); y2 = float(b2d["y2"])
            # clamp tiny float overshoots within [0, W] x [0, H] only if within 1px tolerance
            if -1.0 <= x1 < 0.0: x1 = 0.0
            if -1.0 <= y1 < 0.0: y1 = 0.0
            if W < x2 <= W + 1.0: x2 = float(W)
            if H < y2 <= H + 1.0: y2 = float(H)
            if not (x2 > x1 and y2 > y1 and 0.0 <= x1 < x2 <= W and 0.0 <= y1 < y2 <= H):
                n_invalid += 1
                invalid_box_count += 1
                continue
            lb_attr = lb.get("attributes") or {}
            objs.append({
                "class_name": cat,
                "bbox_xyxy": [x1, y1, x2, y2],
                "difficult": 0,
                "attributes": {
                    "occluded": bool(lb_attr.get("occluded", False)),
                    "truncated": bool(lb_attr.get("truncated", False)),
                },
            })

        stem = os.path.splitext(name)[0]
        iid = f"bdd_{src_split}_{stem}"
        prefix = _prefix_of(name)
        records.append({
            "image_id": iid,
            "name": name,
            "src_split": src_split,
            "relative_image_path": rel_path,
            "width": int(W),
            "height": int(H),
            "timeofday": tod,
            "weather": weather,
            "scene": scene,
            "prefix": prefix,
            "group_id": f"{src_split}/{prefix}",
            "objects": objs,
            "n_invalid": n_invalid,
        })

    stats = {
        "total_json_records": total_raw,
        "parsed_records": len(records),
        "duplicate_names_skipped": dup_names,
        "missing_images_skipped": missing_imgs,
        "timeofday_counts": dict(sorted(timeofday_counts.items())),
        "distractor_boxes_excluded": dict(sorted(distractor_counts.items())),
        "invalid_boxes_dropped": invalid_box_count,
    }
    return records, stats


def _assign_grouped_buckets(recs, targets: list[tuple[str, int]], seed: int):
    """Deterministically assign prefix-grouped records into disjoint target buckets.

    All images sharing a prefix stay in the same bucket, preventing cross-split prefix leakage.
    """
    by_prefix = collections.defaultdict(list)
    for r in sorted(recs, key=lambda x: x["image_id"]):
        by_prefix[r["prefix"]].append(r)
    prefixes = sorted(by_prefix.keys())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(prefixes))
    assigned = {}
    counts = {name: 0 for name, _ in targets}
    t_idx = 0
    for idx in order:
        p = prefixes[int(idx)]
        grp = by_prefix[p]
        while t_idx < len(targets) and counts[targets[t_idx][0]] >= targets[t_idx][1]:
            t_idx += 1
        if t_idx >= len(targets):
            break
        bname = targets[t_idx][0]
        for r in grp:
            assigned[r["image_id"]] = bname
        counts[bname] += len(grp)
    return assigned, counts


def _scale_bin_at_R(bbox_xyxy, W: int, H: int, R: int) -> str:
    scale = min(R / float(W), R / float(H))
    bw = max(0.0, (bbox_xyxy[2] - bbox_xyxy[0]) * scale)
    bh = max(0.0, (bbox_xyxy[3] - bbox_xyxy[1]) * scale)
    area = bw * bh
    if area < 64.0:
        return "<8px"
    if area < 256.0:
        return "8-16px"
    if area < 1024.0:
        return "16-32px"
    return ">=32px"


def _audit_split(recs, R_list=(320, 640)):
    cls_boxes = collections.Counter()
    cls_imgs = collections.Counter()
    weather = collections.Counter()
    scene = collections.Counter()
    scales = {str(R): collections.Counter() for R in R_list}
    total_boxes = 0
    zero_box_imgs = 0
    for r in recs:
        weather[r["weather"]] += 1
        scene[r["scene"]] += 1
        objs = r["objects"]
        if not objs:
            zero_box_imgs += 1
        seen_c = set()
        for o in objs:
            c = o["class_name"]
            cls_boxes[c] += 1
            seen_c.add(c)
            total_boxes += 1
            for R in R_list:
                scales[str(R)][_scale_bin_at_R(o["bbox_xyxy"], r["width"], r["height"], R)] += 1
        for c in seen_c:
            cls_imgs[c] += 1
    return {
        "n_images": len(recs),
        "n_unique_prefixes": len({r["prefix"] for r in recs}),
        "n_zero_box_images": zero_box_imgs,
        "n_boxes_total": total_boxes,
        "boxes_per_class": {c: int(cls_boxes[c]) for c in BDD100K_CLASSES},
        "images_with_class": {c: int(cls_imgs[c]) for c in BDD100K_CLASSES},
        "low_support_classes_lt30": [c for c in BDD100K_CLASSES if cls_boxes[c] < 30],
        "weather_counts": dict(sorted(weather.items())),
        "scene_counts": dict(sorted(scene.items())),
        "box_scale_bins_by_R": {k: dict(v) for k, v in scales.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "BDD100K"))
    ap.add_argument("--train_json", default=None)
    ap.add_argument("--val_json", default=None)
    ap.add_argument("--train_img_dir", default=None)
    ap.add_argument("--val_img_dir", default=None)
    ap.add_argument("--images_zip", default=None, help="optional path to official images zip for SHA-256 provenance")
    ap.add_argument("--labels_zip", default=None, help="optional path to official labels zip for SHA-256 provenance")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "deliverables"))
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--n_train", type=int, default=10000)
    ap.add_argument("--n_val", type=int, default=1500)
    ap.add_argument("--n_calib_day", type=int, default=1000)
    ap.add_argument("--n_calib_night", type=int, default=1000)
    ap.add_argument("--no_verify_dims", action="store_true")
    ap.add_argument("--provenance_tag", default="bdd100k_det_20", help="provenance label stored in manifest/data_version")
    ap.add_argument("--allow_legacy_names", action="store_true")
    args = ap.parse_args()

    train_json = _find_label_json(args.root, "train", args.train_json)
    val_json = _find_label_json(args.root, "val", args.val_json)
    train_img_dir = _find_image_dir(args.root, "train", args.train_img_dir)
    val_img_dir = _find_image_dir(args.root, "val", args.val_img_dir)

    tr_recs, tr_parse = _parse_records(train_json, train_img_dir, args.root, "train",
                                       verify_dims=not args.no_verify_dims,
                                       allow_legacy_names=args.allow_legacy_names)
    va_recs, va_parse = _parse_records(val_json, val_img_dir, args.root, "val",
                                       verify_dims=not args.no_verify_dims,
                                       allow_legacy_names=args.allow_legacy_names)

    # Audit cross-official-split prefix overlap
    tr_prefixes = {r["prefix"] for r in tr_recs}
    va_prefixes = {r["prefix"] for r in va_recs}
    cross_prefixes = sorted(tr_prefixes & va_prefixes)

    tr_day = [r for r in tr_recs if r["timeofday"] == "daytime"]
    tr_night = [r for r in tr_recs if r["timeofday"] == "night"]
    va_day = [r for r in va_recs if r["timeofday"] == "daytime"]
    va_night = [r for r in va_recs if r["timeofday"] == "night"]

    day_assign, _ = _assign_grouped_buckets(
        tr_day,
        [("train", args.n_train), ("val", args.n_val), ("calib_day", args.n_calib_day)],
        seed=args.seed,
    )
    used_train_day_prefixes = {r["prefix"] for r in tr_day if r["image_id"] in day_assign}
    tr_night_disjoint = [r for r in tr_night if r["prefix"] not in used_train_day_prefixes]
    train_day_night_prefix_excluded = len(tr_night) - len(tr_night_disjoint)
    night_assign, _ = _assign_grouped_buckets(
        tr_night_disjoint,
        [("calib_night", args.n_calib_night)],
        seed=args.seed + 1,
    )
    val_day_prefixes = {r["prefix"] for r in va_day}
    val_night_prefixes = {r["prefix"] for r in va_night}
    val_day_night_prefix_overlap = sorted(val_day_prefixes & val_night_prefixes)
    for r in va_day:
        r["group_id"] = f"val/daytime/{r['prefix']}"
    for r in va_night:
        r["group_id"] = f"val/night/{r['prefix']}"

    active_splits = collections.defaultdict(list)
    manifest_rows = []
    split_rows = []
    ann_out = []

    def _emit(rec, split_name: str):
        objs = rec["objects"]
        row = {
            "image_id": rec["image_id"],
            "relative_image_path": rec["relative_image_path"],
            "relative_xml_path": "",
            "md5": "",
            "width": rec["width"],
            "height": rec["height"],
            "source": f"BDD100K/{rec['src_split']}",
            "class_set": "|".join(sorted({o["class_name"] for o in objs})),
            "n_valid": len(objs),
            "n_invalid": rec["n_invalid"],
            "provenance_status": args.provenance_tag,
            "group_id": rec["group_id"],
            "group_reason": "bdd100k_src_split_prefix",
            "quality_flags": "",
            "include": "True",
            "exclusion_reason": "",
            "timeofday": rec["timeofday"],
            "weather": rec["weather"],
            "scene": rec["scene"],
            "src_split": rec["src_split"],
            "prefix": rec["prefix"],
        }
        manifest_rows.append(row)
        split_rows.append({
            "image_id": rec["image_id"],
            "split": split_name,
            "group_id": rec["group_id"],
            "timeofday": rec["timeofday"],
            "weather": rec["weather"],
            "scene": rec["scene"],
            "src_split": rec["src_split"],
            "prefix": rec["prefix"],
        })
        ann_out.append({
            "image_id": rec["image_id"],
            "width": rec["width"],
            "height": rec["height"],
            "relative_image_path": rec["relative_image_path"],
            "objects": objs,
        })
        active_splits[split_name].append(rec)

    for r in sorted(tr_day, key=lambda x: x["image_id"]):
        sp = day_assign.get(r["image_id"])
        if sp:
            _emit(r, sp)
    for r in sorted(tr_night, key=lambda x: x["image_id"]):
        sp = night_assign.get(r["image_id"])
        if sp:
            _emit(r, sp)
    for r in sorted(va_day, key=lambda x: x["image_id"]):
        _emit(r, "id_test")
    for r in sorted(va_night, key=lambda x: x["image_id"]):
        _emit(r, "venue_night")

    # Sanity assertion: zero cross-split group leakage
    grp_seen = {}
    for sr in split_rows:
        g, sp = sr["group_id"], sr["split"]
        if g in grp_seen and grp_seen[g] != sp:
            raise SystemExit(f"FATAL: group {g} leaked across {grp_seen[g]} and {sp}")
        grp_seen[g] = sp

    os.makedirs(args.out_dir, exist_ok=True)
    manp = os.path.join(args.out_dir, "bdd100k_manifest.csv")
    man_fields = [
        "image_id", "relative_image_path", "relative_xml_path", "md5", "width", "height",
        "source", "class_set", "n_valid", "n_invalid", "provenance_status", "group_id",
        "group_reason", "quality_flags", "include", "exclusion_reason",
        "timeofday", "weather", "scene", "src_split", "prefix",
    ]
    with open(manp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=man_fields)
        w.writeheader()
        w.writerows(manifest_rows)

    splp = os.path.join(args.out_dir, "bdd100k_split.csv")
    spl_fields = ["image_id", "split", "group_id", "timeofday", "weather", "scene", "src_split", "prefix"]
    with open(splp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=spl_fields)
        w.writeheader()
        w.writerows(split_rows)

    annp = os.path.join(args.out_dir, "bdd100k_annotations.jsonl")
    with open(annp, "w", encoding="utf-8") as f:
        for a in ann_out:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    split_audits = {sp: _audit_split(recs) for sp, recs in sorted(active_splits.items())}
    supported_both = [
        c for c in BDD100K_CLASSES
        if split_audits.get("id_test", {}).get("boxes_per_class", {}).get(c, 0) >= 30
        and split_audits.get("venue_night", {}).get("boxes_per_class", {}).get(c, 0) >= 30
    ]

    archives_sha = {}
    if args.images_zip and os.path.exists(args.images_zip):
        archives_sha["images_zip"] = {"path": os.path.basename(args.images_zip), "sha256": sha256_file(args.images_zip)}
    if args.labels_zip and os.path.exists(args.labels_zip):
        archives_sha["labels_zip"] = {"path": os.path.basename(args.labels_zip), "sha256": sha256_file(args.labels_zip)}

    dv = {
        "data_version": "bdd100k_v1_day2night_2026-12-23",
        "protocol": "bdd100k_v1_day2night",
        "provenance_tag": args.provenance_tag,
        "license": "UC Berkeley / BAIR Open Research Commons License (non-commercial academic/research use)",
        "classes": list(BDD100K_CLASSES),
        "supported_classes_ge30_both_test": supported_both,
        "distractors_excluded": sorted(KNOWN_DISTRACTORS),
        "seed": int(args.seed),
        "targets": {
            "train": args.n_train, "val": args.n_val,
            "calib_day": args.n_calib_day, "calib_night": args.n_calib_night,
        },
        "parse_stats": {"official_train": tr_parse, "official_val": va_parse},
        "cross_official_train_val_prefix_overlap_count": len(cross_prefixes),
        "cross_official_train_val_prefix_overlap_sample": cross_prefixes[:20],
        "train_night_excluded_for_day_prefix_overlap": train_day_night_prefix_excluded,
        "val_day_night_prefix_overlap_count": len(val_day_night_prefix_overlap),
        "split_counts": {sp: len(recs) for sp, recs in sorted(active_splits.items())},
        "split_sha256": split_sha256_from_rows(split_rows),
        "files_sha256": {
            "manifest": sha256_file(manp),
            "split": sha256_file(splp),
            "annotations": sha256_file(annp),
        },
        "source_archives": archives_sha,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    dvp = os.path.join(args.out_dir, "bdd100k_data_version.json")
    json.dump(dv, open(dvp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    auditp = os.path.join(args.out_dir, "bdd100k_audit.json")
    audit_payload = {
        "data_version": dv["data_version"],
        "split_sha256": dv["split_sha256"],
        "parse_stats": dv["parse_stats"],
        "cross_official_train_val_prefix_overlap_count": len(cross_prefixes),
        "train_night_excluded_for_day_prefix_overlap": train_day_night_prefix_excluded,
        "val_day_night_prefix_overlap_count": len(val_day_night_prefix_overlap),
        "supported_classes_ge30_both_test": supported_both,
        "splits": split_audits,
    }
    json.dump(audit_payload, open(auditp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(json.dumps({
        "data_version": dv["data_version"],
        "split_sha256": dv["split_sha256"],
        "split_counts": dv["split_counts"],
        "supported_classes_ge30_both_test": supported_both,
        "cross_official_prefix_overlap": len(cross_prefixes),
        "manifest": manp, "split": splp, "annotations": annp,
        "data_version_json": dvp, "audit_json": auditp,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
