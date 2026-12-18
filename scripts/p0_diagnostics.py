# -*- coding: utf-8 -*-
"""P2-Diagnostic P0: re-evaluate saved predictions with final evaluator + TIDE + explicit matching diagnostics.
Read-only on dataset; writes runs/p2_pilot/diagnostics and deliverables summaries.
"""
import os, sys, json, hashlib, math, statistics
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import evaluator as EV, data as D, sampling as S

CLASSES = D.CLASSES
CID = D.CLASS_TO_ID
ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))
CONDS = ["rgb_full", "ycc_full", "luma75", "balanced75", "chroma75"]
SPLITS = ["val", "id_test", "venue_exploratory"]
SQL = [0.5, 0.75]


def load_split_rows(split):
    return D.load_split_manifest(os.path.join(ROOT, "deliverables", "data_manifest.csv"),
                                 os.path.join(ROOT, "deliverables", "split_candidate.csv"), split_value=split)


def gt_for_rows(rows, R=160):
    """list per image: {"image_id":..., "objects":[(class_name, xyxy_R, difficult)]}"""
    out = []
    for r in rows:
        W, H = int(float(r["width"])), int(float(r["height"]))
        xmlf = os.path.join(ROOT_DATA, os.path.splitext(r["relative_image_path"])[0] + ".xml")
        objs = D.parse_voc_objects(xmlf, W, H)
        geom = S.letterbox_geometry(W, H, R)
        lst = []
        for (ci, x1, y1, x2, y2, diff) in objs:
            b = S.boxes_to_letterbox(np.array([[x1, y1, x2, y2]], dtype=np.float64), geom)[0]
            lst.append((CLASSES[ci], [float(b[0]), float(b[1]), float(b[2]), float(b[3])], int(diff)))
        out.append({"image_id": r["image_id"], "objects": lst})
    return out


def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1); inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]); ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    den = aa + ba - inter
    return inter / den if den > 0 else 0.0


def match_image(gts, dts, tau, bg=0.1, class_aware=True):
    """gts: list (class, box, diff); dts: list (class, box, score).
    Returns dict with matched pairs, fp categories, fn categories."""
    G, Dn = len(gts), len(dts)
    I = np.zeros((G, Dn), dtype=np.float64)
    for i, (_, gb, _) in enumerate(gts):
        for j, (_, db, _) in enumerate(dts):
            I[i, j] = iou_xyxy(gb, db)
    matched_g = set(); matched_d = set(); tp_pairs = []
    if class_aware:
        order = sorted(range(Dn), key=lambda j: -dts[j][2])
        for j in order:
            best_i, best_v = -1, 0.0
            for i in range(G):
                if i in matched_g: continue
                if gts[i][0] != dts[j][0]: continue
                if I[i, j] > best_v:
                    best_v = I[i, j]; best_i = i
            if best_i >= 0 and best_v >= tau:
                matched_g.add(best_i); matched_d.add(j); tp_pairs.append((best_i, j, best_v))
    else:
        pairs = sorted([(I[i, j], i, j) for i in range(G) for j in range(Dn) if I[i, j] > 0], key=lambda x: (-x[0], -dts[x[2]][2]))
        for v, i, j in pairs:
            if v < tau: break
            if i in matched_g or j in matched_d: continue
            matched_g.add(i); matched_d.add(j); tp_pairs.append((i, j, v))
    fp = {"duplicate": [], "wrong_class": [], "localization": [], "background": []}
    for j in range(Dn):
        if j in matched_d: continue
        dc, db, ds = dts[j]
        # already matched GT with same class & IoU>=tau -> duplicate
        dup = any((i in matched_g) and gts[i][0] == dc and I[i, j] >= tau for i in range(G))
        if dup:
            fp["duplicate"].append(j); continue
        # overlaps any GT of different class with IoU>=tau
        wrong = any(gts[i][0] != dc and I[i, j] >= tau for i in range(G))
        if wrong:
            fp["wrong_class"].append(j); continue
        # near miss same class unmatched GT with IoU in [bg,tau)
        loc = any((i not in matched_g) and gts[i][0] == dc and bg <= I[i, j] < tau for i in range(G))
        if loc:
            fp["localization"].append(j); continue
        fp["background"].append(j)
    fn = {"wrong_class_overlap": [], "localization_nearmiss": [], "not_detected": []}
    for i in range(G):
        if i in matched_g: continue
        gc, gb, gd = gts[i]
        if any(dts[j][0] != gc and I[i, j] >= tau for j in range(Dn)):
            fn["wrong_class_overlap"].append(i)
        elif any(dts[j][0] == gc and bg <= I[i, j] < tau for j in range(Dn)):
            fn["localization_nearmiss"].append(i)
        else:
            fn["not_detected"].append(i)
    return {"I": I, "tp": tp_pairs, "fp": fp, "fn": fn, "matched_g": matched_g, "matched_d": matched_d}


def max_bipartite_matching_size(adj, n_left, n_right):
    """Maximum cardinality bipartite matching (augmenting path DFS). adj: dict left->list right."""
    match_r = {}
    def dfs(u, seen):
        for v in adj.get(u, []):
            if v in seen: continue
            seen.add(v)
            if v not in match_r or dfs(match_r[v], seen):
                match_r[v] = u
                return True
        return False
    cnt = 0
    for u in range(n_left):
        if dfs(u, set()):
            cnt += 1
    return cnt


def explicit_diagnostics(rows, gt_images, preds, tau=0.5, bg=0.1):
    pred_by_img = {r["image_id"]: [] for r in rows}
    for p in preds:
        if p["image_id"] in pred_by_img:
            pred_by_img[p["image_id"]].append((p["class_name"], p["bbox_xyxy"], float(p["score"])))
    counts = {c: {"gt": 0, "tponly": 0, "fp_wrong_class": 0, "fp_duplicate": 0, "fp_localization": 0, "fp_background": 0,
                  "fn_wrong_class_overlap": 0, "fn_localization_nearmiss": 0, "fn_not_detected": 0,
                  "preds": 0, "preds_ge_025": 0, "tp_scores": [], "max_score": None,
                  "max_iou_any": [], "max_iou_same": [], "tp_iou": [], "tp_center_err": [], "gt_highconf_hit": 0} for c in CLASSES}
    cg_match_total = 0; cg_match_correct = 0; cg_tp_ious = []; cg_all_ious = []; cg_maxmatch = 0
    for img in gt_images:
        imid = img["image_id"]; gts = img["objects"]; dts = pred_by_img.get(imid, [])
        # class-aware at tau
        res = match_image(gts, dts, tau, bg, class_aware=True)
        # class-agnostic at tau
        ca = match_image(gts, dts, tau, bg, class_aware=False)
        for (gi, dj, iouv) in res["tp"]:
            gc, gb, gd = gts[gi]; dc, db, ds = dts[dj]
            c = counts[gc]; c["tponly"] += 1; c["tp_scores"].append(ds); c["tp_iou"].append(iouv)
            gcx, gcy = (gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2; gw, gh = max(gb[2] - gb[0], 1e-6), max(gb[3] - gb[1], 1e-6)
            dcx, dcy = (db[0] + db[2]) / 2, (db[1] + db[3]) / 2
            c["tp_center_err"].append(math.hypot((dcx - gcx) / gw, (dcy - gcy) / gh))
        for j in res["fp"]["wrong_class"]: counts[dts[j][0]]["fp_wrong_class"] += 1
        for j in res["fp"]["duplicate"]: counts[dts[j][0]]["fp_duplicate"] += 1
        for j in res["fp"]["localization"]: counts[dts[j][0]]["fp_localization"] += 1
        for j in res["fp"]["background"]: counts[dts[j][0]]["fp_background"] += 1
        for i in res["fn"]["wrong_class_overlap"]: counts[gts[i][0]]["fn_wrong_class_overlap"] += 1
        for i in res["fn"]["localization_nearmiss"]: counts[gts[i][0]]["fn_localization_nearmiss"] += 1
        for i in res["fn"]["not_detected"]: counts[gts[i][0]]["fn_not_detected"] += 1
        for i, (gc, gb, gd) in enumerate(gts):
            c = counts[gc]; c["gt"] += 1
            same = [res["I"][i, j] for j in range(len(dts)) if dts[j][0] == gc]
            anyc = [res["I"][i, j] for j in range(len(dts))]
            c["max_iou_same"].append(max(same) if same else 0.0)
            c["max_iou_any"].append(max(anyc) if anyc else 0.0)
            if any(dts[j][0] == gc and dts[j][2] >= 0.25 and res["I"][i, j] >= tau for j in range(len(dts))):
                c["gt_highconf_hit"] += 1
        # class-agnostic maximum-cardinality matching (ignore class, IoU>=tau)
        adj = {i: [j for j in range(len(dts)) if ca["I"][i, j] >= tau] for i in range(len(gts))}
        cg_maxmatch += max_bipartite_matching_size(adj, len(gts), len(dts))
        # class-agnostic matched classification accuracy + iou
        for (gi, dj, iouv) in ca["tp"]:
            cg_match_total += 1; cg_all_ious.append(iouv)
            if gts[gi][0] == dts[dj][0]:
                cg_match_correct += 1; cg_tp_ious.append(iouv)
        for j, (dc, db, ds) in enumerate(dts):
            c = counts[dc]; c["preds"] += 1
            if ds >= 0.25: c["preds_ge_025"] += 1
            c["max_score"] = ds if c["max_score"] is None else max(c["max_score"], ds)
    # aggregate per class
    summary = {}
    for c in CLASSES:
        x = counts[c]; gt = max(x["gt"], 1); preds_n = max(x["preds"], 1)
        def q(arr, p):
            return float(np.percentile(arr, p)) if len(arr) else None
        def frac_lt(arr, th):
            return float(np.mean([v < th for v in arr])) if arr else None
        def frac_between(arr, lo, hi):
            return float(np.mean([(lo <= v < hi) for v in arr])) if arr else None
        summary[c] = {
            "n_gt": x["gt"], "n_pred": x["preds"], "pred_ge_025": x["preds_ge_025"], "pred_max_score": x["max_score"],
            "tp_class_aware": x["tponly"], "recall_class_aware": x["tponly"] / gt,
            "fp_wrong_class": x["fp_wrong_class"], "fp_duplicate": x["fp_duplicate"], "fp_localization": x["fp_localization"], "fp_background": x["fp_background"],
            "fn_wrong_class_overlap": x["fn_wrong_class_overlap"], "fn_localization_nearmiss": x["fn_localization_nearmiss"], "fn_not_detected": x["fn_not_detected"],
            "tp_iou_mean": float(np.mean(x["tp_iou"])) if x["tp_iou"] else None,
            "tp_iou_median": q(x["tp_iou"], 50),
            "tp_center_err_median": q(x["tp_center_err"], 50),
            "tp_center_err_p90": q(x["tp_center_err"], 90),
            "tp_score_median": q(x["tp_scores"], 50),
            "gt_maxiou_any_lt01_frac": frac_lt(x["max_iou_any"], 0.1),
            "gt_maxiou_any_01_05_frac": frac_between(x["max_iou_any"], 0.1, 0.5),
            "gt_maxiou_any_05_075_frac": frac_between(x["max_iou_any"], 0.5, 0.75),
            "gt_maxiou_any_ge075_frac": float(np.mean([v >= 0.75 for v in x["max_iou_any"]])) if x["max_iou_any"] else None,
            "gt_maxiou_same_lt01_frac": frac_lt(x["max_iou_same"], 0.1),
            "gt_maxiou_same_01_05_frac": frac_between(x["max_iou_same"], 0.1, 0.5),
            "gt_maxiou_same_05_075_frac": frac_between(x["max_iou_same"], 0.5, 0.75),
            "gt_maxiou_same_ge075_frac": float(np.mean([v >= 0.75 for v in x["max_iou_same"]])) if x["max_iou_same"] else None,
            "gt_maxiou_same_lt05_frac": frac_lt(x["max_iou_same"], 0.5),
            "gt_maxiou_same_ge05_frac": float(np.mean([v >= 0.5 for v in x["max_iou_same"]])) if x["max_iou_same"] else None,
            "highconf_recall_proxy": x["gt_highconf_hit"] / gt,
        }
    overall = {
        "tau": tau, "bg": bg,
        "class_agnostic_matched": cg_match_total, "class_agnostic_recall_over_gt": cg_match_total / max(sum(x["gt"] for x in counts.values()), 1),
        "class_agnostic_max_matching_recall_over_gt": cg_maxmatch / max(sum(x["gt"] for x in counts.values()), 1),
        "matched_classification_accuracy": (cg_match_correct / cg_match_total) if cg_match_total else None,
        "class_agnostic_matched_iou_median": float(np.median(cg_all_ious)) if cg_all_ious else None,
        "matched_class_correct_iou_median": float(np.median(cg_tp_ious)) if cg_tp_ious else None,
        "per_class": summary,
    }
    return overall


def run_tide(gt_images, preds, name, max_dets=300, pos_threshold=0.5, bg=0.1):
    from tidecv import TIDE, Data
    gt = Data("gt", max_dets=max_dets); pr = Data(name, max_dets=max_dets)
    for i, c in enumerate(CLASSES):
        gt.add_class(i, c); pr.add_class(i, c)
    for k, img in enumerate(gt_images):
        iid = k + 1
        gt.add_image(iid, img["image_id"]); pr.add_image(iid, img["image_id"])
        for (c, b, diff) in img["objects"]:
            box = [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
            # primary convention: difficult boxes are normal GT (do NOT use TIDE ignore regions; keeps consistency with evaluator/matcher)
            gt.add_ground_truth(iid, CID[c], box)
    img_ids = {img["image_id"]: k + 1 for k, img in enumerate(gt_images)}
    for p in preds:
        if p["image_id"] not in img_ids: continue
        b = p["bbox_xyxy"]
        pr.add_detection(img_ids[p["image_id"]], CID[p["class_name"]], float(p["score"]), [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])])
    t = TIDE(pos_threshold=pos_threshold, background_threshold=bg, mode="bbox")
    try:
        t.evaluate(gt, pr, name=name)
        main = {k: float(v) for k, v in t.get_main_errors()[name].items()}
        spec = {k: float(v) for k, v in t.get_special_errors()[name].items()}
        return {"pos_threshold": pos_threshold, "main_errors": main, "special_errors": spec}
    except Exception as e:
        return {"pos_threshold": pos_threshold, "error": f"{type(e).__name__}: {e}", "main_errors": None, "special_errors": None}


def main():
    outdir = os.path.join(ROOT, "runs", "p2_pilot", "diagnostics"); os.makedirs(outdir, exist_ok=True)
    evaluator_hash = hashlib.sha256(open(os.path.join(ROOT, "src", "visage", "evaluator.py"), "rb").read()).hexdigest()
    data = {}
    rows_by_split = {s: load_split_rows(s) for s in SPLITS}
    gt_by_split = {}
    for cond in CONDS:
        data[cond] = {}
        for split in SPLITS:
            ppath = os.path.join(ROOT, "runs", "p2_pilot", f"{cond}_s42", f"preds_{split}_primary.json")
            pj = json.load(open(ppath, encoding="utf-8"))
            preds = pj["predictions"]
            R = int(pj.get("R", 160))
            if split not in gt_by_split or gt_by_split[split][0] != R:
                gt_by_split[split] = (R, gt_for_rows(rows_by_split[split], R))
            gt_images_split = gt_by_split[split][1]
            # re-evaluate with final evaluator
            images = [{"image_id": im["image_id"], "width": R, "height": R} for im in gt_images_split]
            gts_flat = [{"image_id": im["image_id"], "class_name": c, "bbox_xyxy": b, "difficult": d} for im in gt_images_split for (c, b, d) in im["objects"]]
            m = EV.evaluate_coco(images, gts_flat, preds, max_dets=300, difficult_ignore=False)
            cfgp = os.path.join(ROOT, "runs", "p2_pilot", f"{cond}_s42", "config.json")
            cfg = json.load(open(cfgp, encoding="utf-8")) if os.path.exists(cfgp) else {}
            meta = {"R": R,
                    "conf_thr": pj.get("conf_thres", cfg.get("eval_conf", 0.001)),
                    "nms_iou": pj.get("nms_iou", cfg.get("eval_iou", 0.7)),
                    "max_det": pj.get("max_det", cfg.get("max_det", 300)),
                    "metadata_source": "preds_header" if "conf_thres" in pj else "run_config_or_default"}
            d = {"metrics_reeval": m, "evaluator_sha256": evaluator_hash,
                 "n_preds": len(preds), **meta, "tide": {}, "explicit": {}}
            for tau in SQL:
                d["tide"][f"tau{tau}"] = run_tide(gt_images_split, preds, name=cond, pos_threshold=tau, bg=0.1)
                d["explicit"][f"tau{tau}"] = explicit_diagnostics(rows_by_split[split], gt_images_split, preds, tau=tau, bg=0.1)
            data[cond][split] = d
            with open(os.path.join(outdir, f"p0_{cond}_{split}.json"), "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=2, default=float)
            print("done", cond, split, "AP50:95", round(m["AP50_95_macro"], 5), "tide", {k: round(v, 2) for k, v in d["tide"]["tau0.5"]["main_errors"].items()}, flush=True)
    # summary CSVs
    rows = []
    for cond in CONDS:
        for split in SPLITS:
            d = data[cond][split]; m = d["metrics_reeval"]
            row = {"condition": cond, "split": split, "AP50_95_macro": m["AP50_95_macro"], "AP50_macro": m["AP50_macro"], "AP75_macro": m["AP75_macro"],
                   "n_gt": m["n_gt"], "n_dt": m["n_dt"]}
            for tau in SQL:
                for k, v in d["tide"][f"tau{tau}"]["main_errors"].items(): row[f"tide_t{tau}_{k}"] = v
                for k, v in d["tide"][f"tau{tau}"]["special_errors"].items(): row[f"tide_t{tau}_{k}"] = v
                ex = d["explicit"][f"tau{tau}"]
                row[f"t{tau}_ca_recall"] = ex["class_agnostic_recall_over_gt"]
                row[f"t{tau}_matched_cls_acc"] = ex["matched_classification_accuracy"]
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "deliverables", "p0_error_decomposition.csv"), index=False, encoding="utf-8")
    # per-class venue table
    prows = []
    for cond in CONDS:
        for split in SPLITS:
            for tau in [0.5]:
                ex = data[cond][split]["explicit"][f"tau{tau}"]
                for c in CLASSES:
                    pc = ex["per_class"][c]
                    prows.append({"condition": cond, "split": split, "tau": tau, "class": c, **pc})
    pd.DataFrame(prows).to_csv(os.path.join(ROOT, "deliverables", "p0_per_class_diagnostics.csv"), index=False, encoding="utf-8")
    print("summary CSVs written")


if __name__ == "__main__":
    main()
