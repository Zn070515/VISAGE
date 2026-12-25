# -*- coding: utf-8 -*-
"""Automatically scan `runs/` to generate `deliverables/run_registry_full.csv`
and emit audited `deliverables/claim_ledger.csv` binding every manuscript claim to exact JSON artifacts.
"""
from __future__ import annotations
import os, sys, csv, json, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_run_registry_full(out_csv: str) -> int:
    runs_root = os.path.join(ROOT, "runs")
    rows = []
    # 1. Scan all training run directories containing config.json
    for cfg_path in sorted(glob.glob(os.path.join(runs_root, "**", "config.json"), recursive=True)):
        rdir = os.path.dirname(cfg_path)
        rel_dir = os.path.relpath(rdir, ROOT).replace("\\", "/")
        try:
            cfg = json.load(open(cfg_path, "r", encoding="utf-8"))
        except Exception:
            continue
        metrics_path = os.path.join(rdir, "metrics_final.json")
        has_metrics = os.path.exists(metrics_path)
        has_lock = os.path.exists(os.path.join(rdir, ".run.lock"))
        status = "completed" if has_metrics else ("interrupted_lock" if has_lock else "incomplete")
        val_ap = id_ap = venue_ap = venue_low_ap = ""
        if has_metrics:
            try:
                m = json.load(open(metrics_path, "r", encoding="utf-8"))
                ev = m.get("evaluations", {}) if isinstance(m.get("evaluations"), dict) else {}
                def _ap(*keys):
                    for k in keys:
                        v = ev.get(k) if k in ev else m.get(k)
                        if isinstance(v, dict):
                            raw = v.get("AP50_95_macro", v.get("primary_ap"))
                            if raw is not None:
                                fv = float(raw)
                                return round(fv * 100.0 if fv <= 1.0 else fv, 3)
                    return ""
                val_ap = _ap("val|primary", "val")
                id_ap = _ap("id_test|primary", "id_test")
                venue_ap = _ap("venue_exploratory|primary", "venue_high|primary", "venue_night|primary",
                               "venue_exploratory", "venue_high", "venue_night")
                venue_low_ap = _ap("venue_low|primary", "venue_low")
            except Exception:
                pass
        args = cfg.get("args", cfg)
        init_w = args.get("init_weights")
        is_pretrained = bool(args.get("pretrained", False) or (init_w is not None and str(init_w).strip() != ""))
        git_c = cfg.get("git_commit")
        git_c_str = "" if (git_c is None or str(git_c) == "None") else str(git_c)[:12]
        split_sha = cfg.get("split_sha256", args.get("split_sha256"))
        split_sha_str = "" if (split_sha is None or str(split_sha) == "None") else str(split_sha)[:16]
        rows.append({
            "run_id": rel_dir,
            "run_type": "training",
            "dataset": args.get("dataset", "antmoving"),
            "model_yaml": args.get("model_yaml", "yolo11n.yaml"),
            "condition": args.get("condition", ""),
            "photometric": args.get("photometric", "none") or "none",
            "pretrained": is_pretrained,
            "imgsz": args.get("imgsz", 160),
            "epochs": args.get("epochs", ""),
            "seed": args.get("seed", ""),
            "split_sha256": split_sha_str,
            "git_commit": git_c_str,
            "status": status,
            "val_ap_pct": val_ap,
            "id_test_ap_pct": id_ap,
            "venue_ap_pct": venue_ap,
            "venue_low_ap_pct": venue_low_ap,
            "artifact_path": os.path.relpath(metrics_path if has_metrics else cfg_path, ROOT).replace("\\", "/"),
        })

    # 2. Register major inference/diagnostic suites (Stage 1-2 confirmatory & POFA)
    diag_artifacts = [
        ("diag/bdd100k_r640_bootstrap_2000", "bdd100k", "yolo11n.yaml", "640", "runs/p2_bdd100k_r640/phase_c/bdd100k_r640_group_bootstrap_2000.json"),
        ("diag/cross_domain_safety_obs", "antmoving+tirod+bdd100k", "yolo11n.yaml", "160/640", "runs/cross_domain_safety_obs"),
        ("diag/prbn_v2_gate0", "antmoving+tirod+bdd100k", "yolo11n.yaml", "160/640", "runs/prbn_v2_gate0/gate0_results.json"),
        ("diag/prbn_v2_confirm_p0", "antmoving+tirod+bdd100k", "yolo11n.yaml", "160/640", "runs/prbn_v2_confirm/confirm_p0_results.json"),
        ("diag/p0_pofa_group_bootstrap_2000", "antmoving+tirod+bdd100k", "yolo11n.yaml", "160/640", "runs/prbn_v2_confirm/p0_pofa_group_bootstrap_2000.json"),
        ("diag/bc_gate0_probes_exp1_3", "antmoving+tirod+bdd100k", "yolo11n.yaml", "160/640", "runs/bc_gate0_probes/probes_s42_results.json"),
        ("diag/exp4_output_feedback", "antmoving+tirod+bdd100k", "yolo11n.yaml", "160/640", "runs/exp4_output_feedback/exp4_results.json"),
        ("diag/exp5_blind_validation", "antmoving+tirod+bdd100k", "yolo11n+yolov8n", "160/640", "runs/exp5_blind_validation/exp5_results.json"),
    ]
    for rid, ds, myaml, imgsz, apath in diag_artifacts:
        full_p = os.path.join(ROOT, apath)
        rows.append({
            "run_id": rid,
            "run_type": "diagnostic_suite",
            "dataset": ds,
            "model_yaml": myaml,
            "condition": "rgb_full",
            "photometric": "none/brightness",
            "pretrained": True,
            "imgsz": imgsz,
            "epochs": 0,
            "seed": "multi",
            "split_sha256": "locked",
            "git_commit": "",
            "status": "completed" if os.path.exists(full_p) else "pending",
            "val_ap_pct": "", "id_test_ap_pct": "", "venue_ap_pct": "", "venue_low_ap_pct": "",
            "artifact_path": apath,
        })

    fields = [
        "run_id", "run_type", "dataset", "model_yaml", "condition", "photometric",
        "pretrained", "imgsz", "epochs", "seed", "split_sha256", "git_commit",
        "status", "val_ap_pct", "id_test_ap_pct", "venue_ap_pct", "venue_low_ap_pct", "artifact_path",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def build_claim_ledger(out_csv: str) -> int:
    claims = [
        dict(
            claim_id="C01",
            proposed_claim="Input luminance-chroma sampling allocation (H1) does not reliably improve OOD detection on AntMoving (chroma75-luma75 = -0.77+-5.48 pp at 20ep, -3.00+-5.03 at 40ep, -1.87+-4.48 at 80ep); in-domain AP is condition-invariant.",
            evidence_level="exploratory_multiseed_10x",
            run_ids="runs/p2_pilot + runs/p2_seeds10 + runs/p2_epochs40 + runs/p2_epochs80",
            source_path="reports/MULTISEED10_REPORT.md; reports/P2_EPOCHS40_REPORT.md; reports/P2_EPOCHS80_REPORT.md",
            metric="AP50:95_macro_paired_diff",
            units="pp",
            scope="AntMoving R=160 YOLO11n scratch (10 seeds 20/40ep, 5 seeds 80ep)",
            alternative_explanation="Non-RGB pretrained models confounded by RGB-pretrained channel semantics",
            negative_evidence="H1 null across all epoch budgets and 2000-rep group bootstrap CI [-0.72,+2.57]",
            review_status="verified_against_reports",
        ),
        dict(
            claim_id="C02",
            proposed_claim="Intervention magnitude hierarchy: COCO pretraining (+29 pp venue) and training-time brightness augmentation (+7.29 pp AntMoving 5/5+; +0.45 pp p=0.005 BDD100K real night, zero ID cost) dominate input channel allocation by an order of magnitude.",
            evidence_level="confirmatory_external_bootstrap",
            run_ids="runs/p2_pretrained + runs/p2_pretrained_photo + runs/p2_bdd100k_r640",
            source_path="reports/P2_CLEAN_BASELINE.md; reports/P2_BDD100K_CONFIRMATORY_REPORT.md",
            metric="AP50:95_primary_paired_diff",
            units="pp",
            scope="AntMoving R=160 (5 seeds) & BDD100K R=640 9-cls sup (3 seeds, 2000-rep bootstrap)",
            alternative_explanation="40-epoch convergence controls on all 3 benchmarks rule out under-convergence",
            negative_evidence="Brightness requires knowing shift type at training time and retraining",
            review_status="verified_against_reports",
        ),
        dict(
            claim_id="C03",
            proposed_claim="Pre-NMS analysis reveals dual failure modes: scratch bear_white suffers joint regression+score collapse (raw05 9.1%), while pretrained models across AntMoving (97.6%), TiROD-640 (92-97%), and BDD100K real night (76.7%, rank1 91.7%) preserve localization and fail via class-score suppression.",
            evidence_level="cross_benchmark_mechanistic",
            run_ids="runs/p2_pilot/diagnostics/prenms_v2_pretrained + prenms_tirod_v3 + bdd100k_r640",
            source_path="reports/P2_PHASE3_MECHANISM_DIAGNOSTICS.md; reports/P2_BDD100K_CONFIRMATORY_REPORT.md",
            metric="raw_IoU>=0.5 / score_median / joint_pass",
            units="fraction",
            scope="AntMoving R=160, TiROD R=640, BDD100K R=640 (anchor count varies with R)",
            alternative_explanation="No ECE/reliability diagram computed; termed class-score suppression, not miscalibration",
            negative_evidence="TiROD rain degrades both localization and scores",
            review_status="verified_against_reports",
        ),
        dict(
            claim_id="C04",
            proposed_claim="On BDD100K real night, single-layer early BN rescues raw-head TP scores (0.3139->0.3255/0.3297, joint +1.49 pp) yet inflates low-confidence background FPs (det@0.05 = 1.228x), driving Post-NMS AP negative (-0.37 pp, p=0.004); training-time brightness reaches the same TP ceiling (0.3286) without FP inflation, producing 5/5 significant negative brightness x BN interactions under pure darkening (p<0.0005).",
            evidence_level="confirmatory_external_bootstrap",
            run_ids="runs/p2_bdd100k_r640/pre640_{none,brightness}_s{42,43,44}",
            source_path="reports/P2_BDD100K_CONFIRMATORY_REPORT.md; runs/p2_bdd100k_r640/bootstrap_r640_2000.json",
            metric="AP50:95_sup9 + PreNMS_score_med + det@0.05",
            units="pp / ratio",
            scope="BDD100K R=640 YOLO11n (3 seeds, 2000-rep exact group bootstrap)",
            alternative_explanation="Single detector architecture on BDD100K; real night combines multiple confounders",
            negative_evidence="On real night, interaction CIs cross zero (-0.07 to -0.14 pp) except synth055_m1 (-0.19 pp, p=0.049)",
            review_status="verified_against_reports",
        ),
        dict(
            claim_id="C05",
            proposed_claim="BN adaptation sensitivity is sharply localized to the earliest 1-2 backbone layers and shifts with initialization (scratch: model.0.bn with -34 pp ID drop; pretrained: model.1.bn / model.2.cv1.bn, N=8 group-stratified saturation with 0/10 failures, replicated across 5 seeds on YOLOv8n). Increasing calibration size 16x (N=8->128) on BDD100K does not eliminate alpha=1.0 negative transfer (structural bias, not finite-sample variance).",
            evidence_level="cross_arch_multiseed",
            run_ids="runs/p2_pilot/diagnostics/bn_* + runs/p2_yolov8n_antmoving + runs/p2_bdd100k_r640",
            source_path="reports/P2_PHASE3_MECHANISM_DIAGNOSTICS.md; reports/P2_CLEAN_BASELINE.md; reports/P2_BDD100K_CONFIRMATORY_REPORT.md",
            metric="AP50:95_macro",
            units="pp",
            scope="AntMoving YOLO11n (5 seeds) & YOLOv8n (5 seeds); BDD100K R=640 (3 seeds)",
            alternative_explanation="81-layer scan seed s42 included in 5-seed validation (mild selection-bias caveat)",
            negative_evidence="TiROD 640 5-fold OOF BN adaptation is consistently negative (model1 -3.22 pp, early -5.80 pp, 5/5 neg)",
            review_status="verified_against_reports",
        ),
        dict(
            claim_id="C06",
            proposed_claim="Three-domain strictly disjoint label-free observables (N_calib=32, N_eval=224) separate positive (AntMoving: lvr=-0.50/-0.40, tgt_ret=96.7%), mixed/neutral (BDD100K night: lvr=-0.63/-0.49, tgt_ret=88-90%), and destructive negative-transfer regimes (TiROD: opposite-sign activation variance explosion lvr=+0.62..+1.08, tgt_ret=42-50%).",
            evidence_level="exploratory_3domain_disjoint",
            run_ids="runs/cross_domain_safety_obs/*",
            source_path="reports/P2_BDD100K_CONFIRMATORY_REPORT.md",
            metric="log_var_ratio / tgt_ret@0.5 / det_ratio",
            units="log-ratio / fraction",
            scope="3 benchmarks x 3 seeds (exploratory mechanistic signature, not a 3-domain fitted classifier)",
            alternative_explanation="Only 3 distinct benchmark suites; TiROD Domain5 has 3 classes (1 unseen)",
            negative_evidence="Variance contraction (lvr < 0) alone does not distinguish AntMoving from BDD100K confounded night",
            review_status="verified_against_reports",
        ),
        dict(
            claim_id="C07",
            proposed_claim="Early BN adaptation exhibits intrinsic partial non-identifiability: even after strict luminance matching (max |d_luma|<=1.05%), photometric Jacobian A (split-half 0.7-4.9 deg) and semantic/texture confounder basis B overlap at 14-26 deg (B explains 81-85% of pure darkening). Moreover, identification != control: orthogonal inversion achieves lower parameter error while oblique inversion outperforms orthogonal end-to-end on 7/7 regimes.",
            evidence_level="verified_3domain_geometry_p0",
            run_ids="runs/prbn_v2_gate0/gate0_results.json + runs/prbn_v2_confirm/confirm_p0_results.json",
            source_path="reports/P3_PRBN_V2_GATE0_REPORT.md; reports/P3_PRBN_V2_CONFIRM_P0_REPORT.md",
            metric="principal_angle_deg / R2 / mean_L2_err / AP50:95",
            units="deg / ratio / pp",
            scope="4 models x 7 target regimes (Gate 0 s42; P0 3 seeds = 21 instances)",
            alternative_explanation="Linearized Jacobian around source operating point; real shifts include nonlinear contrast/glare",
            negative_evidence="Neither oblique nor orthogonal PR-BN v2 Pareto-dominates matched-norm scalar or fixed alpha=0.25",
            review_status="verified_against_json",
        ),
        dict(
            claim_id="C08",
            proposed_claim="Four structured BN/logit operator alternatives fail to Pareto-dominate uniform scalar interpolation: (i) oblique PR-BN v2 wins only 5/21 vs matched-norm scalar & 2/21 vs alpha=0.25 (while offering worst-class protection on TiROD High and 6/6 LOLO abstention on real nights), (ii) global logit debiasing is rank-invariant and local annular CFAR degrades 7/7 regimes, (iii) even supervised GT foreground BN oracle fails to beat global moments (7/7 stop-gate), and (iv) A/B/N channel-wise purity weighting loses to matched-norm scalar & inverted (1-w_c) controls on 6/7 regimes due to cross-channel scale coupling.",
            evidence_level="falsification_3seed_p0_and_s42_probes",
            run_ids="runs/prbn_v2_confirm/confirm_p0_results.json + runs/bc_gate0_probes/probes_s42_results.json",
            source_path="reports/P3_PRBN_V2_CONFIRM_P0_REPORT.md; reports/P3_BC_GATE0_PROBES_REPORT.md",
            metric="AP50:95_primary + per_class_AP",
            units="pp",
            scope="PR-BN v2: 3 seeds x 7 regimes (873 COCOevals); Exp 1-3: s42 x 7 regimes",
            alternative_explanation="Exp 1-3 evaluated on s42 only (sufficient for stop-gate falsification across 7 regimes)",
            negative_evidence="PR-BN v2 retains a valid niche on TiROD High worst-class protection (bucket -1.30 vs std -13.89 / matched -5.68 pp)",
            review_status="verified_against_json",
        ),
        dict(
            claim_id="C09",
            proposed_claim="Survivorship-bias-free unlabeled output feedback (uncond_score_delta) correlates strongly with true target AP gain across 21 instances (mean Spearman rho=+0.614, Kendall tau=+0.513), while unlabeled retention (tgt_ret_010 / src_ret_025) predicts source AP retention at rho=+0.928 / +0.918. Under true 3-fold LODO and equal total unlabeled budget (N=64), POFA-v1 beats all fixed baselines on the original 21 instances (+1.088/-0.253/wc +0.014 pp, 0/21 negative).",
            evidence_level="lodo_cv_and_equal_budget_n64",
            run_ids="runs/exp4_output_feedback/exp4_results.json + runs/exp5_blind_validation/exp5_results.json (Suite D)",
            source_path="reports/P3_POFA_EXP4_EXP5_REPORT.md; runs/prbn_v2_confirm/p0_pofa_group_bootstrap_2000.json",
            metric="Spearman_rho / AP50:95_primary / 2000-rep_group_bootstrap_CI",
            units="rho / pp",
            scope="12 checkpoints x 7 regimes = 21 instances; equal total unlabeled budget N=64 control",
            alternative_explanation="TiROD calibration/feedback split shares temporal groups (7-8 groups) due to 7-9 large blocks while eval is 100% group-disjoint",
            negative_evidence="Fixed prior thresholds still require calibration if deployed on radically different detection tasks",
            review_status="verified_against_json",
        ),
        dict(
            claim_id="C10",
            proposed_claim="Frozen POFA-v1 generalizes across 41 completely unseen blind instances (YOLOv8n 5-seed cross-architecture, TiROD 4 unseen weather conditions, BDD100K 4 unseen weather/compound-stress regimes) with 0/41 (0/62 overall) negative target AP regressions, cutting BDD100K source loss 4x vs phys_only_a050 (-0.122 vs -0.487 pp) and eliminating out_only_uncond's 7/41 blind regressions.",
            evidence_level="frozen_blind_cross_arch_validation",
            run_ids="runs/exp5_blind_validation/exp5_results.json (Suites A, B, C)",
            source_path="reports/P3_POFA_EXP4_EXP5_REPORT.md",
            metric="AP50:95_primary / min_d_tgt / worst_cls_delta",
            units="pp",
            scope="41 blind instances across 2 architectures & 3 benchmarks + equal-budget N=64 baselines",
            alternative_explanation="BDD100K day_rainy/night_rainy are stratified subsets of id_test/venue_night; TiROD Fog/Rain share frame lineage with High/Low; synth stress uses synthetic transforms",
            negative_evidence="Strict zero-regression conservatism abstains on TiROD High_Fog/Low_Rain & BDD none night_rainy where unconditional a025 gains higher raw mean AP (+0.930 vs +0.622 on blind 41) at the cost of 5/41 (9/62 overall) regressions",
            review_status="verified_against_json",
        ),
    ]
    fields = [
        "claim_id", "proposed_claim", "evidence_level", "run_ids", "source_path",
        "metric", "units", "scope", "alternative_explanation", "negative_evidence", "review_status",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(claims)
    return len(claims)


def main():
    reg_csv = os.path.join(ROOT, "deliverables", "run_registry_full.csv")
    clm_csv = os.path.join(ROOT, "deliverables", "claim_ledger.csv")
    n_reg = build_run_registry_full(reg_csv)
    n_clm = build_claim_ledger(clm_csv)
    print(f"Generated {reg_csv} ({n_reg} rows) and {clm_csv} ({n_clm} claims).")


if __name__ == "__main__":
    main()
