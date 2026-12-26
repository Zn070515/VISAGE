#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paper-Grade Desktop Raw-Artifact Reconciliation & Numerical Acceptance Verifier (v2).

Hardened against Round-3 adversarial audit findings:
  - P0-1 (Zero Silent Skips): Builds explicit expected acceptance sets BEFORE checking.
    Missing Suite D, missing N=64 actions, wrong instance counts, duplicate manifest/split
    IDs, or cross-split clip-prefix leakage among training-derived BDD100K splits MUST emit
    FAIL or MISSING and produce a non-zero exit code under `--strict` (or any FAIL).
  - P0-2 (Mathematically Airtight Safe Oracle & Decision Taxonomy):
    Unsafe interventions (d_src < -1.5 or wc < -1.5) are NEVER counted as safe captures and
    NEVER subtracted from the safe oracle to yield negative regret. Regret is computed strictly
    over the safe subset; unsafe interventions are tracked separately.
  - Round-3 Section 3.1 & 3.2 Analyses (Zero GPU needed on desktop):
    * Three-subset conditional Stage-2 evaluation: all instances, Stage-1 passed subset, and
      policy-disagreement subsets (POFA vs. phys_only_a025 and POFA vs. phys_only_a050).
    * Physics-gate opportunity confusion matrix against offline ground truth
      Y_i = 1[exists a in A5: d_tgt(a) > 0 and is_safe(a)].
  - Per-claim JSON schema & numerical checks across core archived JSONs when present
    (never bulk-upgrading claims whose raw files were not numerically reconciled).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VERIFIED_DATA_PATH = os.path.join(ROOT, "manuscript", "data", "verified_report_data.json")
DEFAULT_OUT_JSON = os.path.join(ROOT, "manuscript", "data", "desktop_raw_audit.json")

POFA_V1_CFG = {
    "lolo_thr": 0.45,
    "lvr_max": 0.10,
    "u_exp_min": 0.05,
    "tret_min": 0.80,
    "sret_min": 0.92,
    "det05_max": 1.35,
}
COMPACT_POOL = ["keep", "m1_m2_interp_a025", "m1_m2_interp_a050", "m1_m2_std_seq", "m1_m2_prbn_3ax_obl"]
REQUIRED_N64_MAP = [
    ("m1_m2_interp_a025", "n64_a025"),
    ("m1_m2_interp_a050", "n64_a050"),
    ("m1_m2_std_seq", "n64_std_seq"),
    ("m1_m2_prbn_3ax_obl", "n64_prbn"),
    ("m1_m2_std_bn", "n64_std_bn"),
]

KEY_ARTIFACTS = [
    "deliverables/data_manifest.csv",
    "deliverables/split_candidate.csv",
    "deliverables/tirod_manifest.csv",
    "deliverables/tirod_split.csv",
    "deliverables/bdd100k_manifest.csv",
    "deliverables/bdd100k_split.csv",
    "runs/p2_pilot/multiseed10_summary.json",
    "runs/p2_pilot/diagnostics/bootstrap_venue_exploratory_s42_n2000.json",
    "runs/p2_epochs40/epochs40_summary.json",
    "runs/p2_epochs80/epochs80_summary.json",
    "runs/p2_pretrained/pretrained_summary.json",
    "runs/p2_pilot/diagnostics/fgbg_val_rgb_full_s42.json",
    "runs/p2_pilot/diagnostics/prenms_v2/prenms_multiseed_aggregate.json",
    "runs/p2_pilot/diagnostics/bn_recalib_summary.json",
    "runs/p2_bdd100k_r640/phase_c/bdd100k_r640_group_bootstrap_2000.json",
    "runs/prbn_v2_gate0/gate0_results.json",
    "runs/prbn_v2_confirm/confirm_p0_results.json",
    "runs/prbn_v2_confirm/p0_pofa_group_bootstrap_2000.json",
    "runs/bc_gate0_probes/probes_s42_results.json",
    "runs/exp4_output_feedback/exp4_results.json",
    "runs/exp5_blind_validation/exp5_results.json",
]


TEXT_EXTENSIONS = {".json", ".csv", ".md", ".tex", ".txt", ".bib", ".py", ".svg"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_canonical(path: str) -> str:
    """Cross-platform SHA-256: normalize CRLF/CR -> LF for text/JSON files (matching Git eol=lf),
    while hashing raw bytes verbatim for binary artifacts (.png, .pdf, .npz)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in TEXT_EXTENSIONS:
        raw = open(path, "rb").read().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        return hashlib.sha256(raw).hexdigest()
    return sha256_file(path)


def make_check(claim_id: str, source_rel: str, source_sha: str, formula: str,
               computed, paper_value, status: str, tol: float | int = 0) -> dict:
    try:
        diff = round(abs(float(computed) - float(paper_value)), 6)
    except (TypeError, ValueError):
        diff = 0 if computed == paper_value else 1
    return {
        "claim_id": claim_id,
        "source_path": source_rel,
        "source_sha256": source_sha,
        "formula": formula,
        "computed": round(float(computed), 6) if isinstance(computed, float) else computed,
        "paper_value": paper_value,
        "abs_diff": diff,
        "tol": tol,
        "status": status,
    }


def check_close(claim_id: str, source_rel: str, source_sha: str, formula: str,
                computed: float | int, paper_value: float | int, tol: float = 0.002) -> dict:
    diff = abs(float(computed) - float(paper_value))
    status = "PASS" if diff <= tol else "FAIL"
    return make_check(claim_id, source_rel, source_sha, formula, computed, paper_value, status, tol=tol)


def _is_safe(ev: dict) -> bool:
    return (float(ev["d_src_pp"]) >= -1.5) and (float(ev["worst_cls_delta_pp"]) >= -1.5)


def _phys_passes(phys: dict, cfg: dict = POFA_V1_CFG) -> bool:
    return not (
        phys["min_lolo_cos"] < cfg["lolo_thr"]
        or phys["lvr_m1_signed"] > cfg["lvr_max"]
        or phys["u_exp_abs"] < cfg["u_exp_min"]
    )


def _select_pofa_from_records(phys: dict, fb_by_action: dict, cfg: dict = POFA_V1_CFG) -> tuple[str, str]:
    """Return (chosen_action, stage_tag) in {'phys_reject', 'fb_abstain', 'active'}."""
    if not _phys_passes(phys, cfg):
        return "keep", "phys_reject"
    feasible = ["keep"]
    for a in COMPACT_POOL:
        if a == "keep":
            continue
        fb = fb_by_action[a]
        if (fb["tgt_ret_eff"] >= cfg["tret_min"]
                and fb["src_ret_025"] >= cfg["sret_min"]
                and fb["det_ratio_005"] <= cfg["det05_max"]):
            feasible.append(a)
    chosen = max(
        feasible,
        key=lambda a: (fb_by_action[a]["uncond_score_delta"], -fb_by_action[a]["fisher_norm"]),
    )
    return chosen, ("fb_abstain" if chosen == "keep" else "active")


def _summarize_decisions(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    dt = [float(r["d_tgt_pp"]) for r in records]
    ds = [float(r["d_src_pp"]) for r in records]
    wc = [float(r["worst_cls_delta_pp"]) for r in records]
    neg = sum(1 for v in dt if v < 0.0)
    viol = sum(1 for r in records if not _is_safe(r))
    return {
        "n": n,
        "d_tgt": round(sum(dt) / n, 4),
        "d_src": round(sum(ds) / n, 4),
        "wc": round(sum(wc) / n, 4),
        "min_t": round(min(dt), 4),
        "min_s": round(min(ds), 4),
        "min_wc": round(min(wc), 4),
        "neg": neg,
        "viol": viol,
    }


def _reconcile_metric_bundle(prefix: str, src_rel: str, sha: str, expected_n: int,
                             records: list[dict], ref_row: dict) -> list[dict]:
    """Require exact instance count AND check all 7 core summary metrics against ref_row."""
    checks = []
    if len(records) == 0:
        checks.append(make_check(f"{prefix}_presence", src_rel, sha, f"expected {expected_n} instances", 0, expected_n, "MISSING"))
        return checks
    checks.append(check_close(f"{prefix}_n", src_rel, sha, "instance_count", len(records), expected_n, tol=0))
    s = _summarize_decisions(records)
    checks.append(check_close(f"{prefix}_dtgt", src_rel, sha, "mean(d_tgt_pp)", s["d_tgt"], ref_row["d_tgt"], tol=0.002))
    checks.append(check_close(f"{prefix}_dsrc", src_rel, sha, "mean(d_src_pp)", s["d_src"], ref_row["d_src"], tol=0.002))
    checks.append(check_close(f"{prefix}_wc", src_rel, sha, "mean(worst_cls_delta_pp)", s["wc"], ref_row["wc"], tol=0.002))
    checks.append(check_close(f"{prefix}_mint", src_rel, sha, "min(d_tgt_pp)", s["min_t"], ref_row["min_t"], tol=0.015))
    checks.append(check_close(f"{prefix}_mins", src_rel, sha, "min(d_src_pp)", s["min_s"], ref_row["min_s"], tol=0.015))
    checks.append(check_close(f"{prefix}_neg", src_rel, sha, "count(d_tgt_pp < 0)", s["neg"], ref_row["neg"], tol=0))
    checks.append(check_close(f"{prefix}_viol", src_rel, sha, "count(not safe)", s["viol"], ref_row["viol"], tol=0))
    return checks


def _select_simple_proxy_baselines(phys: dict, fb_by_action: dict, cfg: dict = POFA_V1_CFG) -> dict[str, str]:
    """Post-hoc offline simple proxy baselines under the IDENTICAL Stage-1 physics gate
    and compact action pool A5 (Round-4 advice.md §3.3):
      - `phys_score_only`: Stage-1 gate + rank all A5 actions purely by `uncond_score_delta`
        (no retention or count constraints).
      - `phys_ret_only`: Stage-1 gate + filter by retention (`tgt_ret_eff >= 0.80` &
        `src_ret_025 >= 0.92`) and pick largest feasible Fisher norm (no score ranking).
    """
    if not _phys_passes(phys, cfg):
        return {"phys_score_only": "keep", "phys_ret_only": "keep"}

    a_score_only = max(
        COMPACT_POOL,
        key=lambda a: (fb_by_action[a]["uncond_score_delta"], -fb_by_action[a]["fisher_norm"]),
    )
    ret_feasible = ["keep"] + [
        a for a in COMPACT_POOL if a != "keep"
        and fb_by_action[a]["tgt_ret_eff"] >= cfg["tret_min"]
        and fb_by_action[a]["src_ret_025"] >= cfg["sret_min"]
    ]
    a_ret_only = max(ret_feasible, key=lambda a: fb_by_action[a]["fisher_norm"])
    return {"phys_score_only": a_score_only, "phys_ret_only": a_ret_only}


def _compute_decision_analysis(instances: list[dict]) -> dict:
    """Mathematically airtight safe-oracle taxonomy, safe-subset regret, physics-gate
    opportunity confusion matrix, 3-subset conditional Stage-2 evaluation (all,
    Stage-1 passed, and disagreement subsets vs. phys_only_a025 / phys_only_a050),
    and post-hoc simple proxy baselines (`phys_score_only`, `phys_ret_only`).
    """
    pofa_recs, phys25_recs, phys50_recs, ora_recs = [], [], [], []
    score_only_recs, ret_only_recs = [], []
    s1_pofa, s1_p25, s1_p50, s1_sc_only, s1_ret_only = [], [], [], [], []
    dis25_pofa, dis25_base = [], []
    dis50_pofa, dis50_base = [], []

    stage_counts = Counter()
    taxonomy = Counter({
        "safe_opportunity_captured": 0,
        "safe_opportunity_missed": 0,
        "correct_abstention": 0,
        "unsafe_intervention": 0,
        "unproductive_intervention": 0,
    })
    phys_gate_cm = Counter({
        "pass_and_safe_pos_exists": 0,
        "pass_and_no_safe_pos": 0,
        "reject_and_no_safe_pos": 0,
        "reject_and_safe_pos_exists": 0,
    })
    dis_stats_vs_a050 = Counter({
        "n_disagree": 0,
        "pofa_downgraded_step": 0,
        "pofa_higher_tgt": 0,
        "pofa_avoided_violation": 0,
        "pofa_conservative_on_safe_pos": 0,
    })
    dis_stats_vs_a025 = Counter({
        "n_disagree": 0,
        "pofa_higher_tgt": 0,
        "pofa_avoided_violation": 0,
        "pofa_conservative_on_safe_pos": 0,
    })

    safe_regrets = []
    unsafe_details = []

    for inst in instances:
        phys = inst["physics"]
        evals = inst["evals"]
        fb = inst["feedback"]

        phys_ok = _phys_passes(phys)
        a_pofa, stage_tag = _select_pofa_from_records(phys, fb)
        a_p25 = "m1_m2_interp_a025" if phys_ok else "keep"
        a_p50 = "m1_m2_interp_a050" if phys_ok else "keep"
        simple_p = _select_simple_proxy_baselines(phys, fb)
        a_sc_only = simple_p["phys_score_only"]
        a_ret_only = simple_p["phys_ret_only"]

        ev_pofa = evals[a_pofa]
        ev_p25 = evals[a_p25]
        ev_p50 = evals[a_p50]
        ev_sc_only = evals[a_sc_only]
        ev_ret_only = evals[a_ret_only]

        stage_counts[stage_tag] += 1
        pofa_recs.append(ev_pofa)
        phys25_recs.append(ev_p25)
        phys50_recs.append(ev_p50)
        score_only_recs.append(ev_sc_only)
        ret_only_recs.append(ev_ret_only)

        # True safe feasible set over COMPACT_POOL (always includes keep)
        safe_cands = [a for a in COMPACT_POOL if _is_safe(evals[a])]
        if "keep" not in safe_cands:
            safe_cands.append("keep")
        a_ora = max(safe_cands, key=lambda a: evals[a]["d_tgt_pp"])
        ev_ora = evals[a_ora]
        ora_recs.append(ev_ora)

        y_has_safe_pos = float(ev_ora["d_tgt_pp"]) > 0.0

        # Physics gate confusion matrix vs Y_i
        if phys_ok and y_has_safe_pos:
            phys_gate_cm["pass_and_safe_pos_exists"] += 1
        elif phys_ok and not y_has_safe_pos:
            phys_gate_cm["pass_and_no_safe_pos"] += 1
        elif (not phys_ok) and (not y_has_safe_pos):
            phys_gate_cm["reject_and_no_safe_pos"] += 1
        else:
            phys_gate_cm["reject_and_safe_pos_exists"] += 1

        # Mutually exclusive decision taxonomy (P0-2 fix: check safety FIRST!)
        pofa_safe = _is_safe(ev_pofa)
        if not pofa_safe:
            taxonomy["unsafe_intervention"] += 1
            unsafe_details.append({
                "key": inst["key"],
                "chosen": a_pofa,
                "d_tgt_pp": ev_pofa["d_tgt_pp"],
                "d_src_pp": ev_pofa["d_src_pp"],
                "worst_cls_delta_pp": ev_pofa["worst_cls_delta_pp"],
                "oracle_action": a_ora,
                "oracle_d_tgt_pp": ev_ora["d_tgt_pp"],
            })
        else:
            # Strictly safe subset: regret is mathematically guaranteed >= 0
            reg = max(0.0, float(ev_ora["d_tgt_pp"]) - float(ev_pofa["d_tgt_pp"]))
            safe_regrets.append(reg)
            if a_pofa == "keep":
                if y_has_safe_pos:
                    taxonomy["safe_opportunity_missed"] += 1
                else:
                    taxonomy["correct_abstention"] += 1
            else:
                if float(ev_pofa["d_tgt_pp"]) > 0.0:
                    taxonomy["safe_opportunity_captured"] += 1
                else:
                    taxonomy["unproductive_intervention"] += 1

        # Conditional Stage-1 passed subset
        if phys_ok:
            s1_pofa.append(ev_pofa)
            s1_p25.append(ev_p25)
            s1_p50.append(ev_p50)
            s1_sc_only.append(ev_sc_only)
            s1_ret_only.append(ev_ret_only)

        # Disagreement subset vs phys_only_a050
        if a_pofa != a_p50:
            dis50_pofa.append(ev_pofa)
            dis50_base.append(ev_p50)
            dis_stats_vs_a050["n_disagree"] += 1
            if a_pofa in ("keep", "m1_m2_interp_a025", "m1_m2_prbn_3ax_obl"):
                dis_stats_vs_a050["pofa_downgraded_step"] += 1
            if float(ev_pofa["d_tgt_pp"]) > float(ev_p50["d_tgt_pp"]):
                dis_stats_vs_a050["pofa_higher_tgt"] += 1
            if pofa_safe and (not _is_safe(ev_p50)):
                dis_stats_vs_a050["pofa_avoided_violation"] += 1
            if a_pofa == "keep" and y_has_safe_pos:
                dis_stats_vs_a050["pofa_conservative_on_safe_pos"] += 1

        # Disagreement subset vs phys_only_a025
        if a_pofa != a_p25:
            dis25_pofa.append(ev_pofa)
            dis25_base.append(ev_p25)
            dis_stats_vs_a025["n_disagree"] += 1
            if float(ev_pofa["d_tgt_pp"]) > float(ev_p25["d_tgt_pp"]):
                dis_stats_vs_a025["pofa_higher_tgt"] += 1
            if pofa_safe and (not _is_safe(ev_p25)):
                dis_stats_vs_a025["pofa_avoided_violation"] += 1
            if a_pofa == "keep" and y_has_safe_pos:
                dis_stats_vs_a025["pofa_conservative_on_safe_pos"] += 1

    return {
        "n_instances": len(instances),
        "stage_breakdown": dict(stage_counts),
        "decision_taxonomy": dict(taxonomy),
        "physics_gate_confusion_vs_safe_pos": dict(phys_gate_cm),
        "safe_subset_regret": {
            "n_safe_instances": len(safe_regrets),
            "n_unsafe_excluded": len(unsafe_details),
            "mean_regret_pp": round(sum(safe_regrets) / len(safe_regrets), 4) if safe_regrets else None,
            "max_regret_pp": round(max(safe_regrets), 4) if safe_regrets else None,
        },
        "unsafe_interventions": unsafe_details,
        "all_instances": {
            "pofa_v1": _summarize_decisions(pofa_recs),
            "phys_only_a025": _summarize_decisions(phys25_recs),
            "phys_only_a050": _summarize_decisions(phys50_recs),
            "posthoc_phys_score_only": _summarize_decisions(score_only_recs),
            "posthoc_phys_ret_only": _summarize_decisions(ret_only_recs),
            "safe_oracle_compact_pool": _summarize_decisions(ora_recs),
        },
        "stage1_passed_subset": {
            "n_stage1_passed": len(s1_pofa),
            "pofa_v1": _summarize_decisions(s1_pofa),
            "phys_only_a025": _summarize_decisions(s1_p25),
            "phys_only_a050": _summarize_decisions(s1_p50),
            "posthoc_phys_score_only": _summarize_decisions(s1_sc_only),
            "posthoc_phys_ret_only": _summarize_decisions(s1_ret_only),
        },
        "disagreement_vs_phys_a050": {
            **dict(dis_stats_vs_a050),
            "pofa_v1": _summarize_decisions(dis50_pofa),
            "phys_only_a050": _summarize_decisions(dis50_base),
        },
        "disagreement_vs_phys_a025": {
            **dict(dis_stats_vs_a025),
            "pofa_v1": _summarize_decisions(dis25_pofa),
            "phys_only_a025": _summarize_decisions(dis25_base),
        },
    }


def reconcile_exp4(exp4_path: str, verified: dict) -> tuple[dict, list[dict]]:
    src_rel = "runs/exp4_output_feedback/exp4_results.json"
    if not os.path.exists(exp4_path):
        return {"status": "MISSING"}, [make_check("EXP4_DEV21_FILE", src_rel, "", "file exists", False, True, "MISSING")]
    sha = sha256_file(exp4_path)
    d = json.load(open(exp4_path, "r", encoding="utf-8"))

    instances = []
    for mtag, mdata in d.get("models", {}).items():
        dom_grp = mdata.get("dataset", mtag.split("_s")[0])
        for tname, tdata in mdata.get("targets", {}).items():
            evals = {a: adata["truth"] for a, adata in tdata["actions"].items()}
            fb = {a: adata["feedback"] for a, adata in tdata["actions"].items()}
            instances.append({
                "key": f"{mtag}__{tname}", "domain_group": dom_grp,
                "physics": tdata["input_physics"], "evals": evals, "feedback": fb,
            })

    analysis = _compute_decision_analysis(instances)
    dev_ref = {r["code"]: r for r in verified["pofa_exp4_exp5"]["dev21"]}

    pofa_recs = [inst["evals"][_select_pofa_from_records(inst["physics"], inst["feedback"])[0]] for inst in instances]
    phys50_recs = [inst["evals"]["m1_m2_interp_a050" if _phys_passes(inst["physics"]) else "keep"] for inst in instances]

    # Recompute true 3-fold LODO directly from raw Exp 4 records (72-config grid)
    lodo_recs = []
    lodo_folds_out = {}
    doms = sorted({inst["domain_group"] for inst in instances})
    if len(doms) >= 2:
        lodo_grid = [
            {"lolo_thr": lo, "lvr_max": lv, "u_exp_min": 0.05, "tret_min": tr, "sret_min": sr, "det05_max": 1.35, "score_key": sk}
            for lo in (0.45, 0.50) for lv in (0.10, 0.30, 99.0) for tr in (0.80, 0.85) for sr in (0.88, 0.92)
            for sk in ("max_hflip_tp_smooth", "max_uncond_score", "max_safe_norm")
        ]
        def _sel_cfg(inst, cfg):
            if not _phys_passes(inst["physics"], cfg):
                return "keep"
            feas = ["keep"] + [
                a for a in COMPACT_POOL if a != "keep"
                and inst["feedback"][a]["tgt_ret_eff"] >= cfg["tret_min"]
                and inst["feedback"][a]["src_ret_025"] >= cfg["sret_min"]
                and inst["feedback"][a]["det_ratio_005"] <= cfg["det05_max"]
            ]
            sk = cfg["score_key"]
            if sk == "max_uncond_score":
                return max(feas, key=lambda a: (inst["feedback"][a]["uncond_score_delta"], -inst["feedback"][a]["fisher_norm"]))
            if sk == "max_hflip_tp_smooth":
                return max(feas, key=lambda a: (inst["feedback"][a]["hflip_tp_gain_smooth"], -inst["feedback"][a]["fisher_norm"]))
            return max(feas, key=lambda a: inst["feedback"][a]["fisher_norm"])

        def _obj(tr_insts, cfg):
            by_d = defaultdict(list)
            for inst in tr_insts:
                ev = inst["evals"][_sel_cfg(inst, cfg)]
                by_d[inst["domain_group"]].append(ev["d_tgt_pp"] + 0.5 * min(0.0, ev["d_src_pp"]) + 0.5 * min(0.0, ev["worst_cls_delta_pp"]))
            return sum(sum(v) / len(v) for v in by_d.values()) / len(by_d)

        for held in doms:
            tr_i = [inst for inst in instances if inst["domain_group"] != held]
            te_i = [inst for inst in instances if inst["domain_group"] == held]
            best_c = max(lodo_grid, key=lambda c: _obj(tr_i, c))
            lodo_folds_out[held] = best_c
            for inst in te_i:
                lodo_recs.append(inst["evals"][_sel_cfg(inst, best_c)])

    checks = []
    checks += _reconcile_metric_bundle("C31_dev21_pofa", src_rel, sha, 21, pofa_recs, dev_ref["pofa_v1"])
    checks += _reconcile_metric_bundle("C31_dev21_phys_a050", src_rel, sha, 21, phys50_recs, dev_ref["phys_only_a050"])
    checks += _reconcile_metric_bundle("C31_dev21_lodo_cv", src_rel, sha, 21, lodo_recs, dev_ref["lodo_cv"])
    return {"status": "CHECKED", "lodo_folds_recomputed": lodo_folds_out, **analysis}, checks


def reconcile_exp5(exp5_path: str, verified: dict) -> tuple[dict, list[dict]]:
    src_rel = "runs/exp5_blind_validation/exp5_results.json"
    if not os.path.exists(exp5_path):
        return {"status": "MISSING"}, [make_check("EXP5_BLIND41_SUITED_FILE", src_rel, "", "file exists", False, True, "MISSING")]
    sha = sha256_file(exp5_path)
    d = json.load(open(exp5_path, "r", encoding="utf-8"))

    checks = []
    blind_instances = []
    blind_pofa_recs, blind_phys50_recs, blind_out_recs = [], [], []
    suite_d_n64 = defaultdict(list)
    blind_n64 = defaultdict(list)
    suite_summaries = {}
    suite_d_seen = 0

    for sname, smodels in d.get("suites", {}).items():
        is_suite_d = sname.startswith("D_")
        s_insts = []
        act_counts = Counter()
        low_sup = 0
        zero_base = 0
        for mtag, mdata in smodels.items():
            for tname, tdata in mdata.get("targets", {}).items():
                if is_suite_d:
                    suite_d_seen += 1
                if "n64_evals" in tdata:
                    for a, ev in tdata["n64_evals"].items():
                        (suite_d_n64 if is_suite_d else blind_n64)[a].append(ev)
                if is_suite_d:
                    continue
                phys = tdata["n32_physics"]
                fb = tdata["n32_feedback"]
                evals = tdata["n32_evals"]
                chosen_recomp, _ = _select_pofa_from_records(phys, fb)
                stored_pofa = tdata["frozen_decisions"]["pofa_v1"]
                if chosen_recomp != stored_pofa["chosen"]:
                    checks.append(make_check(
                        f"EXP5_PARITY_{sname}_{mtag}_{tname}", src_rel, sha,
                        "recomputed select_pofa_v1 == stored chosen",
                        chosen_recomp, stored_pofa["chosen"], "FAIL",
                    ))
                act_counts[chosen_recomp] += 1
                fb_keep = fb["keep"]
                if fb_keep.get("low_support_025"):
                    low_sup += 1
                if fb_keep.get("n_base_025", -1) == 0:
                    zero_base += 1
                blind_pofa_recs.append(evals[chosen_recomp])
                blind_phys50_recs.append(evals[tdata["frozen_decisions"]["phys_only_a050"]["chosen"]])
                blind_out_recs.append(evals[tdata["frozen_decisions"]["out_only_uncond"]["chosen"]])
                inst_obj = {"key": f"{sname}:{mtag}:{tname}", "physics": phys, "evals": evals, "feedback": fb}
                s_insts.append(inst_obj)
                blind_instances.append(inst_obj)

        if not is_suite_d:
            suite_summaries[sname] = {
                "n_instances": len(s_insts),
                "action_counts": dict(act_counts),
                "low_support_025_count": low_sup,
                "zero_base_025_count": zero_base,
                "analysis": _compute_decision_analysis(s_insts),
            }

    all_blind = _compute_decision_analysis(blind_instances)
    bld_ref = {r["code"]: r for r in verified["pofa_exp4_exp5"]["blind41"]}
    dev_ref = {r["code"]: r for r in verified["pofa_exp4_exp5"]["dev21"]}

    # P0-1 & §6.2 checks: config parity, suite sizes (5/12/24), BDD 0.365 pp diff, and all policies
    stored_cfg = d.get("pofa_v1_cfg") or {}
    cfg_match = all(stored_cfg.get(k) == v for k, v in POFA_V1_CFG.items())
    checks.append(make_check("C30_exp5_pofa_v1_cfg_parity", src_rel, sha, "stored pofa_v1_cfg matches POFA_V1_CFG", stored_cfg, POFA_V1_CFG, "PASS" if cfg_match else "FAIL"))

    expected_suite_sizes = {
        "A_yolov8n_cross_arch": 5,
        "B_tirod_unseen_weather": 12,
        "C_bdd100k_unseen_regimes": 24,
    }
    for s_key, exp_n in expected_suite_sizes.items():
        got_n = suite_summaries.get(s_key, {}).get("n_instances", 0)
        if got_n == 0:
            checks.append(make_check(f"C32_suite_{s_key}_presence", src_rel, sha, f"expected {exp_n} instances", 0, exp_n, "MISSING"))
        else:
            checks.append(check_close(f"C32_suite_{s_key}_n", src_rel, sha, f"instance count for {s_key}", got_n, exp_n, tol=0))

    # Dedicated BDD100K Suite C 0.365 pp source-protection check (-0.122 vs -0.487)
    sc_an = suite_summaries.get("C_bdd100k_unseen_regimes", {}).get("analysis", {}).get("all_instances", {})
    if sc_an.get("pofa_v1", {}).get("n") == 24 and sc_an.get("phys_only_a050", {}).get("n") == 24:
        bdd_src_diff = sc_an["pofa_v1"]["d_src"] - sc_an["phys_only_a050"]["d_src"]
        checks.append(check_close("C32_bdd24_src_diff_0365", src_rel, sha, "Suite C mean(pofa d_src) - mean(phys_a050 d_src)", bdd_src_diff, 0.365, tol=0.003))
    else:
        checks.append(make_check("C32_bdd24_src_diff_0365", src_rel, sha, "Suite C 24-inst BDD source diff", 0, 0.365, "MISSING"))

    checks += _reconcile_metric_bundle("C32_blind41_pofa", src_rel, sha, 41, blind_pofa_recs, bld_ref["pofa_v1"])
    checks += _reconcile_metric_bundle("C32_blind41_phys_a050", src_rel, sha, 41, blind_phys50_recs, bld_ref["phys_only_a050"])
    checks += _reconcile_metric_bundle("C32_blind41_out_only", src_rel, sha, 41, blind_out_recs, bld_ref["out_only_uncond"])
    checks.append(check_close(
        "C32_blind41_active_count", src_rel, sha,
        "count(chosen != keep) over 41 blind",
        all_blind["stage_breakdown"].get("active", 0), bld_ref["pofa_v1"]["active_inferred"], tol=0,
    ))

    # Suite D presence check
    if suite_d_seen == 0:
        checks.append(make_check("C31_suiteD_presence", src_rel, sha, "Suite D (21 equal-budget N=64 dev instances)", 0, 21, "MISSING"))
    else:
        checks.append(check_close("C31_suiteD_n", src_rel, sha, "Suite D instance count", suite_d_seen, 21, tol=0))

    # Required N=64 actions on BOTH Blind 41 and Suite D 21 (never skipped!)
    for a_key, code in REQUIRED_N64_MAP:
        checks += _reconcile_metric_bundle(f"C32_blind41_{code}", src_rel, sha, 41, blind_n64[a_key], bld_ref[code])
        checks += _reconcile_metric_bundle(f"C31_suiteD_{code}", src_rel, sha, 21, suite_d_n64[a_key], dev_ref[code])

    return {
        "status": "CHECKED",
        "pofa_v1_cfg": d.get("pofa_v1_cfg"),
        "all_blind_41": all_blind,
        "suites": suite_summaries,
        "suite_D_n64_summary": {k: _summarize_decisions(v) for k, v in suite_d_n64.items()},
    }, checks


def _parse_prefix_from_image_id(iid: str) -> str:
    s = (iid or "").strip()
    for lead in ("bdd_train_", "bdd_val_"):
        if s.startswith(lead):
            s = s[len(lead):]
    return s.split("-")[0] if "-" in s else s


def _parse_prefix_from_group_id(gid: str) -> str:
    s = (gid or "").strip()
    return s.rsplit("/", 1)[-1] if s else ""


def _extract_bdd_raw_prefix(row: dict) -> tuple[str, bool, str]:
    """Extract underlying 8-hex clip prefix and validate consistency across prefix, image_id, and group_id."""
    p_col = (row.get("prefix") or "").strip()
    p_iid = _parse_prefix_from_image_id(row.get("image_id", ""))
    p_gid = _parse_prefix_from_group_id(row.get("group_id", ""))
    cands = [x for x in (p_col, p_iid, p_gid) if x]
    raw_pref = p_col or p_gid or p_iid
    # Cross-field consistency: all populated fields must agree on the underlying clip prefix!
    consistent = len(set(cands)) <= 1 and bool(raw_pref)
    reason = "" if consistent else f"prefix_col={p_col!r}, from_image_id={p_iid!r}, from_group_id={p_gid!r}"
    return raw_pref, consistent, reason


BDD_LOCKED_SPLIT_COUNTS = {
    "train": 10003,
    "val": 1507,
    "calib_day": 1000,
    "calib_night": 1003,
    "id_test": 5258,
    "venue_night": 3929,
}


def audit_bdd_all_splits_overlap(
    split_csv: str,
    focus_prefix: str = "fe189115",
    expected_counts: dict[str, int] | None = BDD_LOCKED_SPLIT_COUNTS,
    expected_val_day_night_shared: int | None = 209,
) -> tuple[dict, list[dict]]:
    src_rel = "deliverables/bdd100k_split.csv"
    if not os.path.exists(split_csv):
        return {"status": "MISSING"}, [make_check("DATA_BDD_SPLIT_FILE", src_rel, "", "file exists", False, True, "MISSING")]
    sha = sha256_canonical(split_csv)
    raw_prefixes_by_split = defaultdict(set)
    group_ids_by_split = defaultdict(set)
    id_splits = defaultdict(set)
    id_total_counts = Counter()
    split_row_counts = Counter()
    focus_hits = []
    field_conflicts = []
    bad_prefix_format = []
    n_rows = 0
    hex8_re = re.compile(r"^[0-9a-fA-F]{8}$")
    with open(split_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n_rows += 1
            sp = r.get("split", "<none>")
            iid = r.get("image_id", "")
            gid = r.get("group_id", "")
            raw_pref, consistent, conflict_reason = _extract_bdd_raw_prefix(r)
            if not consistent:
                field_conflicts.append({"image_id": iid, "split": sp, "detail": conflict_reason})
            if not hex8_re.match(raw_pref):
                bad_prefix_format.append({"image_id": iid, "split": sp, "prefix": raw_pref})
            for cand in {raw_pref, _parse_prefix_from_image_id(iid), _parse_prefix_from_group_id(gid)} - {""}:
                raw_prefixes_by_split[sp].add(cand)
            if gid:
                group_ids_by_split[sp].add(gid)
            id_splits[iid].add(sp)
            id_total_counts[iid] += 1
            split_row_counts[sp] += 1
            if raw_pref == focus_prefix or focus_prefix in iid:
                focus_hits.append({"image_id": iid, "prefix": raw_pref, "group_id": gid, "split": sp})

    dup_cross_ids = [iid for iid, sps in id_splits.items() if len(sps) > 1]
    dup_intra_ids = [iid for iid, cnt in id_total_counts.items() if cnt > 1 and len(id_splits[iid]) == 1]
    splits = sorted(raw_prefixes_by_split.keys())
    raw_prefix_pairwise = {}
    group_id_pairwise = {}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1:]:
            ov_p = sorted(raw_prefixes_by_split[s1] & raw_prefixes_by_split[s2])
            raw_prefix_pairwise[f"{s1}__vs__{s2}"] = {"n_shared_raw_prefixes": len(ov_p), "sample_prefixes": ov_p[:10]}
            ov_g = sorted(group_ids_by_split[s1] & group_ids_by_split[s2])
            group_id_pairwise[f"{s1}__vs__{s2}"] = {"n_shared_group_ids": len(ov_g), "sample_group_ids": ov_g[:10]}

    required_6 = ("train", "val", "calib_day", "calib_night", "id_test", "venue_night")
    checks = [
        check_close("DATA_BDD_CROSS_SPLIT_IDS", src_rel, sha, "count(image_id in >1 split)", len(dup_cross_ids), 0, tol=0),
        check_close("DATA_BDD_INTRA_SPLIT_DUP_IDS", src_rel, sha, "count(duplicate image_id within same split)", len(dup_intra_ids), 0, tol=0),
        check_close("DATA_BDD_PREFIX_FIELD_CONFLICTS", src_rel, sha, "count(prefix vs image_id/group_id conflicts)", len(field_conflicts), 0, tol=0),
        check_close("DATA_BDD_PREFIX_FORMAT_INVALID", src_rel, sha, "count(non-8hex raw prefixes)", len(bad_prefix_format), 0, tol=0),
    ]
    for req_sp in required_6:
        present_sp = req_sp in raw_prefixes_by_split and split_row_counts[req_sp] > 0
        checks.append(make_check(f"DATA_BDD_REQUIRED_SPLIT_{req_sp}", src_rel, sha, f"split '{req_sp}' present & non-empty", present_sp, True, "PASS" if present_sp else "MISSING"))
        if expected_counts is not None and req_sp in expected_counts:
            checks.append(check_close(f"DATA_BDD_LOCKED_SPLIT_COUNT_{req_sp}", src_rel, sha, f"row count for locked split '{req_sp}'", split_row_counts[req_sp], expected_counts[req_sp], tol=0))
    if expected_counts is not None:
        checks.append(check_close("DATA_BDD_LOCKED_TOTAL_ROWS", src_rel, sha, "total rows in locked BDD100K split", n_rows, sum(expected_counts.values()), tol=0))

    total_gid_ov = sum(v["n_shared_group_ids"] for v in group_id_pairwise.values())
    checks.append(check_close("DATA_BDD_CROSS_SPLIT_GROUP_IDS", src_rel, sha, "count(namespaced group_id in >1 split)", total_gid_ov, 0, tol=0))

    train_derived = ("train", "val", "calib_day", "calib_night")
    eval_splits = ("id_test", "venue_night")
    for i, s1 in enumerate(train_derived):
        for s2 in train_derived[i + 1:]:
            if s1 in raw_prefixes_by_split and s2 in raw_prefixes_by_split:
                ov_n = len(raw_prefixes_by_split[s1] & raw_prefixes_by_split[s2])
                checks.append(check_close(f"DATA_BDD_RAW_PREFIX_DISJOINT_{s1}_{s2}", src_rel, sha, f"shared raw prefixes({s1},{s2})", ov_n, 0, tol=0))
            else:
                checks.append(make_check(f"DATA_BDD_RAW_PREFIX_DISJOINT_{s1}_{s2}", src_rel, sha, f"both {s1} and {s2} present", False, True, "MISSING"))

    for s_tr in train_derived:
        for s_ev in eval_splits:
            if s_tr in raw_prefixes_by_split and s_ev in raw_prefixes_by_split:
                ov_n = len(raw_prefixes_by_split[s_tr] & raw_prefixes_by_split[s_ev])
                checks.append(check_close(f"DATA_BDD_RAW_PREFIX_TR_EV_{s_tr}_{s_ev}", src_rel, sha, f"shared raw prefixes({s_tr},{s_ev})", ov_n, 0, tol=0))
            else:
                checks.append(make_check(f"DATA_BDD_RAW_PREFIX_TR_EV_{s_tr}_{s_ev}", src_rel, sha, f"both {s_tr} and {s_ev} present", False, True, "MISSING"))

    val_day_night_shared = len(raw_prefixes_by_split.get("id_test", set()) & raw_prefixes_by_split.get("venue_night", set()))
    focus_by_split = dict(Counter(h["split"] for h in focus_hits))
    if expected_val_day_night_shared is not None:
        checks.append(check_close("DATA_BDD_DISCLOSED_VAL_DAY_NIGHT_SHARED", src_rel, sha, "official id_test vs venue_night shared raw prefixes", val_day_night_shared, expected_val_day_night_shared, tol=0))
    if expected_counts is not None:
        focus_ok = (focus_by_split == {"id_test": 4})
        checks.append(make_check("DATA_BDD_FOCUS_FE189115_SCOPE", src_rel, sha, "fe189115 strictly in id_test (4 frames)", focus_by_split, {"id_test": 4}, "PASS" if focus_ok else "FAIL"))

    return {
        "status": "CHECKED",
        "audit_schema_version": 4,
        "n_rows": n_rows,
        "split_row_counts": dict(split_row_counts),
        "n_cross_split_duplicate_ids": len(dup_cross_ids),
        "n_intra_split_duplicate_ids": len(dup_intra_ids),
        "n_cross_split_group_id_overlaps": total_gid_ov,
        "n_prefix_field_conflicts": len(field_conflicts),
        "prefix_field_conflict_sample": field_conflicts[:10],
        "n_invalid_prefix_format": len(bad_prefix_format),
        "splits_raw_prefix_counts": {k: len(v) for k, v in raw_prefixes_by_split.items()},
        "pairwise_raw_prefix_overlap": raw_prefix_pairwise,
        "pairwise_group_id_overlap": group_id_pairwise,
        "disclosed_official_val_day_night_shared_raw_prefixes": val_day_night_shared,
        "focus_prefix": focus_prefix,
        "focus_by_split": focus_by_split,
        "focus_hits": focus_hits[:20],
    }, checks


def audit_antmoving_exclusions(manifest_csv: str, split_csv: str) -> tuple[dict, list[dict]]:
    m_rel, s_rel = "deliverables/data_manifest.csv", "deliverables/split_candidate.csv"
    if not (os.path.exists(manifest_csv) and os.path.exists(split_csv)):
        return {"status": "MISSING"}, [make_check("DATA_ANTM_FILES", s_rel, "", "manifest & split exist", False, True, "MISSING")]
    s_sha = sha256_file(split_csv)
    with open(manifest_csv, "r", encoding="utf-8") as f:
        m_rows = list(csv.DictReader(f))
    with open(split_csv, "r", encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))

    m_id_counts = Counter(r["image_id"] for r in m_rows)
    s_id_splits = defaultdict(set)
    for r in s_rows:
        s_id_splits[r["image_id"]].add(r.get("split", "<none>"))
    m_dups = [k for k, v in m_id_counts.items() if v > 1]
    s_cross = [k for k, v in s_id_splits.items() if len(v) > 1]

    primary = {"train", "val", "id_test", "venue_exploratory"}
    s_by_id = {r["image_id"]: r for r in s_rows}
    split_counts = Counter(r.get("split", "<none>") for r in s_rows)
    excluded = []
    reason_counts = Counter()
    for r in m_rows:
        iid = r["image_id"]
        sr = s_by_id.get(iid)
        if sr is None:
            reason = "absent_from_split_csv"
            excluded.append({"image_id": iid, "reason": reason, "source": r.get("source", r.get("relative_image_path", ""))})
            reason_counts[reason] += 1
        elif sr.get("split") not in primary:
            reason = f"non_primary_split:{sr.get('split')}"
            excluded.append({"image_id": iid, "reason": reason, "split": sr.get("split")})
            reason_counts[reason] += 1

    # P0-1 fix: duplicate manifest IDs and cross-split IDs MUST fail checks!
    checks = [
        check_close("DATA_ANTM_MANIFEST_DUPLICATES", m_rel, sha256_file(manifest_csv), "duplicate image_ids in manifest", len(m_dups), 0, tol=0),
        check_close("DATA_ANTM_CROSS_SPLIT_IDS", s_rel, s_sha, "image_ids in >1 split", len(s_cross), 0, tol=0),
    ]
    return {
        "status": "CHECKED",
        "manifest_rows": len(m_rows),
        "split_rows": len(s_rows),
        "n_manifest_duplicate_ids": len(m_dups),
        "n_cross_split_ids": len(s_cross),
        "by_split": dict(split_counts),
        "n_excluded_from_primary4": len(excluded),
        "exclusion_reasons": dict(reason_counts),
        "excluded_sample": excluded[:25],
    }, checks


def audit_artifact_structures(root_dir: str) -> tuple[dict, list[dict]]:
    """Verify not only file existence, but valid non-empty JSON/CSV parseability."""
    inv = {}
    checks = []
    for rel in KEY_ARTIFACTS:
        p = os.path.join(root_dir, rel)
        if not os.path.exists(p):
            inv[rel] = {"exists": False}
            continue
        sha = sha256_file(p)
        size = os.path.getsize(p)
        parse_ok = True
        err_msg = None
        try:
            if rel.endswith(".json"):
                obj = json.load(open(p, "r", encoding="utf-8"))
                if not obj:
                    parse_ok, err_msg = False, "empty JSON object"
            elif rel.endswith(".csv"):
                with open(p, "r", encoding="utf-8") as f:
                    rdr = csv.reader(f)
                    hdr = next(rdr, None)
                    row1 = next(rdr, None)
                    if not hdr or not row1:
                        parse_ok, err_msg = False, "CSV missing header or data rows"
        except Exception as e:
            parse_ok, err_msg = False, str(e)
        inv[rel] = {"exists": True, "bytes": size, "sha256": sha, "parse_ok": parse_ok, "error": err_msg}
        if not parse_ok:
            checks.append(make_check(f"STRUCT_{os.path.basename(rel)}", rel, sha, "valid non-empty JSON/CSV", err_msg, "valid", "FAIL"))
    return inv, checks


def run_audit(root_dir: str = ROOT, verified_path: str = VERIFIED_DATA_PATH,
              out_path: str = DEFAULT_OUT_JSON, strict: bool = False) -> tuple[dict, int]:
    verified = json.load(open(verified_path, "r", encoding="utf-8"))
    artifacts_inv, struct_checks = audit_artifact_structures(root_dir)
    present = sum(1 for v in artifacts_inv.values() if v.get("exists"))

    exp4_res, exp4_checks = reconcile_exp4(os.path.join(root_dir, "runs", "exp4_output_feedback", "exp4_results.json"), verified)
    exp5_res, exp5_checks = reconcile_exp5(os.path.join(root_dir, "runs", "exp5_blind_validation", "exp5_results.json"), verified)
    bdd_res, bdd_checks = audit_bdd_all_splits_overlap(os.path.join(root_dir, "deliverables", "bdd100k_split.csv"))
    antm_res, antm_checks = audit_antmoving_exclusions(
        os.path.join(root_dir, "deliverables", "data_manifest.csv"),
        os.path.join(root_dir, "deliverables", "split_candidate.csv"),
    )

    all_checks = struct_checks + exp4_checks + exp5_checks + bdd_checks + antm_checks
    counts = Counter(c["status"] for c in all_checks)

    report = {
        "repo_root": root_dir,
        "verified_report_data_sha256": sha256_file(verified_path),
        "scope_note": (
            "Numerically reconciles Exp 4 (21 dev), Exp 5 (41 blind + 21 Suite D N=64), "
            "and dataset split integrity. Other claims (sampling, color counterfactuals, "
            "Pre-NMS, Gate 0, P0, Exp 1-3) are checked for file existence/parseability/SHA-256 "
            "here and should only be upgraded individually in evidence_ledger.csv."
        ),
        "artifacts": artifacts_inv,
        "checks": all_checks,
        "exp4_reconciliation": exp4_res,
        "exp5_reconciliation": exp5_res,
        "bdd_all_splits_overlap": bdd_res,
        "antmoving_exclusions": antm_res,
        "summary": {
            "artifacts_present": present,
            "artifacts_total": len(KEY_ARTIFACTS),
            "checks_pass": counts.get("PASS", 0),
            "checks_fail": counts.get("FAIL", 0),
            "checks_missing": counts.get("MISSING", 0),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    exit_code = 0
    if counts.get("FAIL", 0) > 0:
        exit_code = 2
    elif strict and (counts.get("MISSING", 0) > 0 or present < len(KEY_ARTIFACTS)):
        exit_code = 1
    return report, exit_code


def _extract_pdf_text_for_gate(pdf_path: str) -> str | None:
    """Extract text from compiled PDF using pypdf/pymupdf/pdftotext if available."""
    for mod in ("pypdf", "PyPDF2"):
        try:
            m = __import__(mod)
            rdr = m.PdfReader(pdf_path)
            return "\n".join((p.extract_text() or "") for p in rdr.pages)
        except Exception:
            pass
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(pdf_path)
        return "\n".join(p.get_text("text") for p in doc)
    except Exception:
        pass
    try:
        import subprocess
        out = subprocess.check_output(["pdftotext", pdf_path, "-"], stderr=subprocess.DEVNULL, text=True)
        return out
    except Exception:
        return None


def verify_closure_artifacts(manuscript_dir: str = os.path.join(ROOT, "manuscript"),
                             require_v4_desktop_refresh: bool = False) -> tuple[dict, int]:
    """Deep pre-submission quality gate over all 5 desktop closure artifacts + compiled main.pdf/main.tex."""
    checks = []
    warnings = []
    hashes = {}
    required_files = [
        "data/desktop_raw_audit.json",
        "data/desktop_runtime_profile.json",
        "data/bdd_suite_c_bootstrap_2000.json",
        "data/exp5_dua_baseline_results.json",
        "figures/fig2a_provenance.json",
        "figures/fig2a_real_panel.png",
        "main.tex",
        "main.pdf",
        "supplement/supplement.pdf",
    ]
    for rel in required_files:
        p = os.path.join(manuscript_dir, rel)
        if not os.path.exists(p):
            checks.append(make_check(f"CLOSURE_EXISTS_{os.path.basename(rel)}", rel, "", "exists", False, True, "MISSING"))
            continue
        hashes[rel] = {"bytes": os.path.getsize(p), "sha256": sha256_canonical(p)}
        checks.append(make_check(f"CLOSURE_EXISTS_{os.path.basename(rel)}", rel, hashes[rel]["sha256"], "exists & non-empty", os.path.getsize(p) > 0, True, "PASS" if os.path.getsize(p) > 0 else "FAIL"))

    def _load(rel):
        p = os.path.join(manuscript_dir, rel)
        return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else None

    # 1. Desktop raw audit: check summary, YOLOv8n phys_only_a025, AND explicitly check v4 BDD raw-prefix schema!
    aud = _load("data/desktop_raw_audit.json")
    if aud:
        sha = hashes["data/desktop_raw_audit.json"]["sha256"]
        s = aud["summary"]
        checks.append(check_close("CLOSURE_AUDIT_FAILS", "data/desktop_raw_audit.json", sha, "checks_fail == 0", s["checks_fail"], 0, tol=0))
        checks.append(check_close("CLOSURE_AUDIT_MISSING", "data/desktop_raw_audit.json", sha, "checks_missing == 0", s["checks_missing"], 0, tol=0))
        a5 = aud["exp5_reconciliation"]["suites"]["A_yolov8n_cross_arch"]["analysis"]["all_instances"]["phys_only_a025"]
        checks.append(check_close("CLOSURE_V8N_PHYS_A025_DTGT", "data/desktop_raw_audit.json", sha, "Suite A phys_only_a025 d_tgt", a5["d_tgt"], 2.8234, tol=1e-3))
        has_v4_bdd = "pairwise_raw_prefix_overlap" in (aud.get("bdd_all_splits_overlap") or {})
        if has_v4_bdd:
            checks.append(make_check("CLOSURE_AUDIT_BDD_V4_SCHEMA", "data/desktop_raw_audit.json", sha, "v4 raw-prefix audit refreshed", True, True, "PASS"))
        elif require_v4_desktop_refresh:
            checks.append(make_check("CLOSURE_AUDIT_BDD_V4_SCHEMA", "data/desktop_raw_audit.json", sha, "v4 raw-prefix audit refreshed", False, True, "FAIL"))
        else:
            warnings.append("desktop_raw_audit.json is v3 (legacy pairwise_prefix_overlap); rerun `audit_desktop_raw.py --strict` on desktop CPU (4s) when workstation is next powered on.")

    # 2. Runtime profile: verify CUDA, latency ordering, and flag v1 forward_passes schema transparently
    rt = _load("data/desktop_runtime_profile.json")
    if rt:
        sha = hashes["data/desktop_runtime_profile.json"]["sha256"]
        st = rt["stages"]
        checks.append(make_check("CLOSURE_RT_CUDA", "data/desktop_runtime_profile.json", sha, "CUDA GPU profiled", "RTX" in rt.get("device", "") or "NVIDIA" in rt.get("device", ""), True, "PASS" if ("RTX" in rt.get("device", "") or "NVIDIA" in rt.get("device", "")) else "FAIL"))
        checks.append(make_check("CLOSURE_RT_EARLY_FASTER", "data/desktop_runtime_profile.json", sha, "Stage-1 early exit < Stage-1+2", st["online_path_A_stage1_early_exit"]["wall_s"] < st["online_path_B_stage1_plus_stage2_full"]["total_wall_s"], True, "PASS" if st["online_path_A_stage1_early_exit"]["wall_s"] < st["online_path_B_stage1_plus_stage2_full"]["total_wall_s"] else "FAIL"))
        if "forward_passes_nuisance_B" not in st.get("offline_setup", {}):
            warnings.append("desktop_runtime_profile.json predates the forward-pass pre-hook (A vs B count); wall_s (10.221s) includes both A and B.")

    # 3. BDD100K Suite C 2,000-rep paired group bootstrap: verify ALL reported CIs & reversals!
    bs = _load("data/bdd_suite_c_bootstrap_2000.json")
    if bs:
        sha = hashes["data/bdd_suite_c_bootstrap_2000.json"]["sha256"]
        checks.append(check_close("CLOSURE_BDD_BOOT_REPS", "data/bdd_suite_c_bootstrap_2000.json", sha, "n_reps == 2000", bs["n_reps"], 2000, tol=0))
        checks.append(make_check("CLOSURE_BDD_BOOT_PARITY", "data/bdd_suite_c_bootstrap_2000.json", sha, "max_cocoeval_parity_err <= 1e-12", bs["max_cocoeval_parity_err"] <= 1e-12, True, "PASS" if bs["max_cocoeval_parity_err"] <= 1e-12 else "FAIL"))
        agg = bs["suite_c_24_aggregate_source"]
        c50 = agg["pofa_minus_phys_a050"]
        c25 = agg["pofa_minus_phys_a025"]
        ck = agg["pofa_minus_keep"]
        checks.append(check_close("CLOSURE_BDD_C50_PT", "data/bdd_suite_c_bootstrap_2000.json", sha, "POFA - phys_a050 point diff", c50["point_diff_pp"], 0.3643, tol=1e-3))
        checks.append(check_close("CLOSURE_BDD_C50_LO", "data/bdd_suite_c_bootstrap_2000.json", sha, "POFA - phys_a050 CI lo", c50["ci95_lo_pp"], 0.3344, tol=1e-3))
        checks.append(check_close("CLOSURE_BDD_C50_HI", "data/bdd_suite_c_bootstrap_2000.json", sha, "POFA - phys_a050 CI hi", c50["ci95_hi_pp"], 0.4038, tol=1e-3))
        checks.append(check_close("CLOSURE_BDD_C50_REV", "data/bdd_suite_c_bootstrap_2000.json", sha, "POFA - phys_a050 reversals", c50["n_sign_reversals"], 0, tol=0))
        checks.append(check_close("CLOSURE_BDD_C25_PT", "data/bdd_suite_c_bootstrap_2000.json", sha, "POFA - phys_a025 point diff", c25["point_diff_pp"], 0.0057, tol=1e-3))
        checks.append(check_close("CLOSURE_BDD_C25_LO", "data/bdd_suite_c_bootstrap_2000.json", sha, "POFA - phys_a025 CI lo", c25["ci95_lo_pp"], -0.0058, tol=1e-3))
        checks.append(check_close("CLOSURE_BDD_C25_HI", "data/bdd_suite_c_bootstrap_2000.json", sha, "POFA - phys_a025 CI hi", c25["ci95_hi_pp"], 0.0182, tol=1e-3))
        checks.append(check_close("CLOSURE_BDD_CK_PT", "data/bdd_suite_c_bootstrap_2000.json", sha, "POFA - keep point diff", ck["point_diff_pp"], -0.1223, tol=1e-3))

    # 4. DUA-N64: RE-AGGREGATE ALL 62 INSTANCES FROM RAW SUITE RECORDS AND CROSS-CHECK SUMMARIES!
    dua = _load("data/exp5_dua_baseline_results.json")
    if dua:
        sha = hashes["data/exp5_dua_baseline_results.json"]["sha256"]
        sm = dua["summaries"]
        suites_raw = dua.get("suites", {})
        all_blind_recs = []
        for sk, exp_n in (("A_yolov8n_cross_arch", 5), ("B_tirod_unseen_weather", 12), ("C_bdd100k_unseen_regimes", 24), ("D_dev21_orig7", 21)):
            recs = []
            for mtag, mdata in suites_raw.get(sk, {}).items():
                for tname, td in mdata.get("targets", {}).items():
                    recs.append(td)
            checks.append(check_close(f"CLOSURE_DUA_{sk}_COUNT", "data/exp5_dua_baseline_results.json", sha, f"{sk} raw instance count", len(recs), exp_n, tol=0))
            if recs:
                reagg = _summarize_decisions(recs)
                ref = sm[sk]
                checks.append(check_close(f"CLOSURE_DUA_{sk}_DTGT", "data/exp5_dua_baseline_results.json", sha, f"{sk} reagg d_tgt vs summary", reagg["d_tgt"], ref["d_tgt"], tol=1e-3))
                checks.append(check_close(f"CLOSURE_DUA_{sk}_DSRC", "data/exp5_dua_baseline_results.json", sha, f"{sk} reagg d_src vs summary", reagg["d_src"], ref["d_src"], tol=1e-3))
                checks.append(check_close(f"CLOSURE_DUA_{sk}_NEG", "data/exp5_dua_baseline_results.json", sha, f"{sk} reagg neg vs summary", reagg["neg"], ref["neg"], tol=0))
                checks.append(check_close(f"CLOSURE_DUA_{sk}_VIOL", "data/exp5_dua_baseline_results.json", sha, f"{sk} reagg viol vs summary", reagg["viol"], ref["viol"], tol=0))
            if sk != "D_dev21_orig7":
                all_blind_recs.extend(recs)
        reagg_b41 = _summarize_decisions(all_blind_recs)
        checks.append(check_close("CLOSURE_DUA_BLIND41_N", "data/exp5_dua_baseline_results.json", sha, "ALL_BLIND_41 reagg count", reagg_b41["n"], 41, tol=0))
        checks.append(check_close("CLOSURE_DUA_BLIND41_DTGT", "data/exp5_dua_baseline_results.json", sha, "ALL_BLIND_41 reagg d_tgt", reagg_b41["d_tgt"], sm["ALL_BLIND_41"]["d_tgt"], tol=1e-3))
        checks.append(check_close("CLOSURE_DUA_BLIND41_VIOL", "data/exp5_dua_baseline_results.json", sha, "ALL_BLIND_41 reagg viol", reagg_b41["viol"], sm["ALL_BLIND_41"]["viol"], tol=0))

    # 5. Fig. 2(a) provenance
    f2 = _load("figures/fig2a_provenance.json")
    if f2:
        sha = hashes["figures/fig2a_provenance.json"]["sha256"]
        ok_iface = f2.get("transform_interface") == "scripts/fg_bg_mask_controls.py:intervene_ctrl"
        checks.append(make_check("CLOSURE_FIG2A_IFACE", "figures/fig2a_provenance.json", sha, "exact intervene_ctrl interface", ok_iface, True, "PASS" if ok_iface else "FAIL"))

    # 6. Compiled LaTeX + PDF text integrity gate (prevents silent comment-truncation / residual Markdown!)
    tex_p = os.path.join(manuscript_dir, "main.tex")
    if os.path.exists(tex_p):
        tex_txt = open(tex_p, "r", encoding="utf-8").read()
        sha_t = hashes["main.tex"]["sha256"]
        in_verb = False
        bad_tex = 0
        for ln in tex_txt.splitlines():
            if r"\begin{verbatim}" in ln:
                in_verb = True; continue
            if r"\end{verbatim}" in ln:
                in_verb = False; continue
            if in_verb or ln.lstrip().startswith("%"):
                continue
            if "**" in ln or "`" in ln or (re.search(r"(?<!\\)%", ln) and not ln.rstrip().endswith("{%")):
                bad_tex += 1
        checks.append(check_close("CLOSURE_MAINTEX_CLEAN", "main.tex", sha_t, "zero stray ** / backtick / unescaped %", bad_tex, 0, tol=0))

    pdf_p = os.path.join(manuscript_dir, "main.pdf")
    if os.path.exists(pdf_p):
        pdf_txt = _extract_pdf_text_for_gate(pdf_p)
        sha_p = hashes["main.pdf"]["sha256"]
        if pdf_txt is not None:
            norm_pdf = re.sub(r"\s+", " ", pdf_txt)
            checks.append(make_check("CLOSURE_MAINPDF_NO_MD", "main.pdf", sha_p, "no residual ** in compiled PDF", "**" not in norm_pdf, True, "PASS" if "**" not in norm_pdf else "FAIL"))
            for tag, pattern in (
                ("STAGE1_PREC_100", r"100\s*%\s*precision"),
                ("STAGE1_RECALL_51", r"51\.0\s*%"),
                ("MISSED_778", r"77\.8\s*%"),
                ("TIROD_REGRET_1842", r"1\.842\s*pp"),
                ("ANTM_STAGE2_0951", r"\+\s*0\.951\s*pp"),
                ("BDD_CI_03643", r"\+\s*0\.3643\s*pp"),
                ("DUA_N64", r"DUA-N64"),
                ("SEC5_PIVOT", r"structured\s+single-\s*step\s+updates\s+did\s+not\s+con-?\s*sistently"),
            ):
                found = bool(re.search(pattern, norm_pdf))
                checks.append(make_check(f"CLOSURE_MAINPDF_HAS_{tag}", "main.pdf", sha_p, f"PDF matches /{pattern}/", found, True, "PASS" if found else "FAIL"))
        elif require_v4_desktop_refresh:
            checks.append(make_check("CLOSURE_MAINPDF_EXTRACTOR", "main.pdf", sha_p, "PDF text extractor available", False, True, "MISSING"))
        else:
            warnings.append("No PDF text extractor (pypdf/fitz/pdftotext) available; skipped main.pdf text extraction gate.")

    # 7. Independent frozen LF-canonical SHA-256 checksum comparison (if closure_checksums.json exists)
    ck_file = os.path.join(manuscript_dir, "data", "closure_checksums.json")
    if os.path.exists(ck_file):
        expected_ck = json.load(open(ck_file, "r", encoding="utf-8"))
        for rel, exp_sha in expected_ck.items():
            if rel.startswith("_"):
                continue
            got_sha = hashes.get(rel, {}).get("sha256", "")
            checks.append(make_check(f"CLOSURE_SHA_{os.path.basename(rel)}", rel, got_sha, "matches frozen LF-canonical closure_checksums.json", got_sha == exp_sha, True, "PASS" if got_sha == exp_sha else "FAIL"))

    counts = Counter(c["status"] for c in checks)
    res = {"hashes": hashes, "checks": checks, "warnings": warnings, "summary": {"pass": counts.get("PASS", 0), "fail": counts.get("FAIL", 0), "missing": counts.get("MISSING", 0)}}
    code = 0 if (counts.get("FAIL", 0) == 0 and counts.get("MISSING", 0) == 0) else 2
    return res, code


def write_closure_checksums(manuscript_dir: str = os.path.join(ROOT, "manuscript")) -> str:
    """Write LF-canonical SHA-256 checksums for all 6 desktop closure artifacts (matches Git eol=lf across OSes)."""
    targets = [
        "data/desktop_raw_audit.json",
        "data/desktop_runtime_profile.json",
        "data/bdd_suite_c_bootstrap_2000.json",
        "data/exp5_dua_baseline_results.json",
        "figures/fig2a_provenance.json",
        "figures/fig2a_real_panel.png",
    ]
    out = {"_hash_mode": "LF-normalized SHA-256 for text/JSON (matching .gitattributes eol=lf); raw bytes for binary"}
    for rel in targets:
        p = os.path.join(manuscript_dir, rel)
        if os.path.exists(p):
            out[rel] = sha256_canonical(p)
    out_p = os.path.join(manuscript_dir, "data", "closure_checksums.json")
    with open(out_p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    return out_p


def format_failed_checks(checks: list[dict]) -> list[str]:
    lines = []
    for c in checks:
        if c.get("status") != "PASS":
            lines.append(f"  [{c['status']}] {c['claim_id']}: {c['formula']} (got={c['computed']}, exp={c['paper_value']})")
    return lines


def main():
    ap = argparse.ArgumentParser(description="Paper-grade VISAGE desktop raw-artifact numerical acceptance verifier (v4).")
    ap.add_argument("--root", default=ROOT, help="Repository root containing runs/ and deliverables/.")
    ap.add_argument("--verified", default=VERIFIED_DATA_PATH, help="Path to verified_report_data.json.")
    ap.add_argument("--out", default=DEFAULT_OUT_JSON, help="Output JSON report path.")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any artifact or check is MISSING or FAIL.")
    ap.add_argument("--verify-closure", action="store_true", help="Verify all 5 desktop closure artifacts + main.pdf locally under manuscript/.")
    ap.add_argument("--require-v4", action="store_true", help="Under --verify-closure, require v4 desktop_raw_audit.json schema & PDF extractor.")
    ap.add_argument("--update-checksums", action="store_true", help="Regenerate LF-canonical manuscript/data/closure_checksums.json.")
    args = ap.parse_args()

    if args.update_checksums:
        out_p = write_closure_checksums(os.path.join(args.root, "manuscript"))
        print(f"Updated LF-canonical closure checksums -> {out_p}")
        if not args.verify_closure:
            sys.exit(0)

    if args.verify_closure:
        res, code = verify_closure_artifacts(os.path.join(args.root, "manuscript"), require_v4_desktop_refresh=args.require_v4)
        s = res["summary"]
        print(f"Closure artifact verification: PASS={s['pass']}  FAIL={s['fail']}  MISSING={s['missing']}")
        for w in res.get("warnings", []):
            print(f"  [WARN] {w}")
        if code != 0:
            for ln in format_failed_checks(res["checks"]):
                print(ln)
        sys.exit(code)

    report, exit_code = run_audit(root_dir=args.root, verified_path=args.verified, out_path=args.out, strict=args.strict)
    s = report["summary"]
    print(f"Audited {s['artifacts_present']}/{s['artifacts_total']} raw artifacts -> {args.out}")
    print(f"Acceptance checks: PASS={s['checks_pass']}  FAIL={s['checks_fail']}  MISSING={s['checks_missing']}")
    if exit_code != 0:
        print(f"VERIFICATION FAILED (exit_code={exit_code})", file=sys.stderr)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
