#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paper-Grade Desktop Raw-Artifact Reconciliation & Numerical Acceptance Verifier.

Upgrades `manuscript/evidence_ledger.csv` verification from `verified_report_and_code`
to true numerical raw-artifact reconciliation on the desktop workstation where `runs/`,
`data/`, and `deliverables/` reside.

Capabilities (addressing P0-2, P1-1, Priority 2A & 2B from deep manuscript audit):
  1. CLI `--out` and `--strict` flags; exits non-zero on ANY `FAIL` (and on `MISSING` under `--strict`).
  2. SHA-256 inventory of all 21 core raw artifacts.
  3. True numerical reconciliation against `manuscript/data/verified_report_data.json` with
     explicit per-check PASS / FAIL / MISSING records (`claim_id`, `source_path`, `sha256`,
     `formula`, `computed`, `paper_value`, `tol`, `status`):
       - Exp 4 (21 dev instances): POFA-v1, phys_only_a050, out_only_uncond, safety violations, neg counts.
       - Exp 5 (ALL 4 suites: A, B, C = 41 extension + Suite D = 21 equal-budget N=64; 62 instances total).
  4. Exact Stage-1 physics-gate rejection vs. Stage-2 feedback-stage abstention vs. active breakdown
     (resolving P1-1: never conflating total `keep` count with physics-gate early exits).
  5. Zero-GPU offline Priority 2A & 2B analyses computed directly from archived `exp4`/`exp5` JSONs:
       - `phys_only_a025` control (identical physics gate + fixed alpha=0.25) across all 21 dev + 41 blind.
       - Risk-coverage & decision-regret audit vs. offline safe oracle (`d_src >= -1.5 and wc >= -1.5`).
  6. Dataset provenance audits:
       - AntMoving 7,032 -> 6,858 exact 174-image exclusion breakdown by split/reason/column.
       - BDD100K pairwise 8-hex clip-prefix overlap across ALL splits (not just `fe189115`).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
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


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_close(claim_id: str, source_rel: str, source_sha: str, formula: str,
                computed: float | int, paper_value: float | int, tol: float = 0.002) -> dict:
    diff = abs(float(computed) - float(paper_value))
    status = "PASS" if diff <= tol else "FAIL"
    return {
        "claim_id": claim_id,
        "source_path": source_rel,
        "source_sha256": source_sha,
        "formula": formula,
        "computed": round(float(computed), 6) if isinstance(computed, float) else computed,
        "paper_value": paper_value,
        "abs_diff": round(diff, 6),
        "tol": tol,
        "status": status,
    }


def _phys_passes(phys: dict, cfg: dict = POFA_V1_CFG) -> bool:
    return not (
        phys["min_lolo_cos"] < cfg["lolo_thr"]
        or phys["lvr_m1_signed"] > cfg["lvr_max"]
        or phys["u_exp_abs"] < cfg["u_exp_min"]
    )


def _select_pofa_from_records(phys: dict, fb_by_action: dict, cfg: dict = POFA_V1_CFG) -> tuple[str, str]:
    """Return (chosen_action, stage_tag) where stage_tag in {'phys_reject', 'fb_abstain', 'active'}."""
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
    """Compute exact paper metrics over a list of instance decision dicts with (d_tgt_pp, d_src_pp, worst_cls_delta_pp)."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    dt = [float(r["d_tgt_pp"]) for r in records]
    ds = [float(r["d_src_pp"]) for r in records]
    wc = [float(r["worst_cls_delta_pp"]) for r in records]
    neg = sum(1 for v in dt if v < 0.0)
    viol = sum(1 for s, w in zip(ds, wc) if (s < -1.5 or w < -1.5))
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


def _compute_regret_and_offline_controls(instances: list[dict]) -> dict:
    """Offline Priority 2A (`phys_only_a025`) & Priority 2B (regret vs. safe oracle) from saved candidate evals."""
    phys_a025_recs = []
    oracle_safe_recs = []
    pofa_recs = []
    n_has_safe_pos = 0
    n_pofa_hit_safe_pos = 0
    n_pofa_missed_safe_pos = 0
    n_pofa_aggressive = 0
    stage_counts = Counter()

    for inst in instances:
        phys = inst["physics"]
        evals = inst["evals"]
        fb = inst["feedback"]
        chosen_pofa, stage_tag = _select_pofa_from_records(phys, fb)
        stage_counts[stage_tag] += 1
        p_ev = evals[chosen_pofa]
        pofa_recs.append(p_ev)

        # Priority 2A: identical physics gate + fixed a025
        a_phys25 = "m1_m2_interp_a025" if _phys_passes(phys) else "keep"
        phys_a025_recs.append(evals[a_phys25])

        # Priority 2B: safe oracle over COMPACT_POOL
        safe_cands = [
            a for a in COMPACT_POOL
            if evals[a]["d_src_pp"] >= -1.5 and evals[a]["worst_cls_delta_pp"] >= -1.5
        ]
        if not safe_cands:
            safe_cands = ["keep"]
        best_safe_a = max(safe_cands, key=lambda a: evals[a]["d_tgt_pp"])
        best_safe_ev = evals[best_safe_a]
        oracle_safe_recs.append(best_safe_ev)

        has_safe_pos = best_safe_ev["d_tgt_pp"] > 0.0
        if has_safe_pos:
            n_has_safe_pos += 1
            if chosen_pofa != "keep" and p_ev["d_tgt_pp"] > 0.0:
                n_pofa_hit_safe_pos += 1
            else:
                n_pofa_missed_safe_pos += 1
        if p_ev["d_src_pp"] < -1.5 or p_ev["worst_cls_delta_pp"] < -1.5:
            n_pofa_aggressive += 1

    pofa_sum = _summarize_decisions(pofa_recs)
    ora_sum = _summarize_decisions(oracle_safe_recs)
    return {
        "stage_breakdown": dict(stage_counts),
        "phys_only_a025_offline": _summarize_decisions(phys_a025_recs),
        "safe_oracle_compact_pool": ora_sum,
        "pofa_v1_recomputed": pofa_sum,
        "mean_regret_vs_safe_oracle_pp": round(ora_sum["d_tgt"] - pofa_sum["d_tgt"], 4) if pofa_recs else 0.0,
        "n_instances_with_safe_positive_action": n_has_safe_pos,
        "n_pofa_captured_safe_positive": n_pofa_hit_safe_pos,
        "n_pofa_missed_safe_positive": n_pofa_missed_safe_pos,
        "n_pofa_safety_violations": n_pofa_aggressive,
    }


def reconcile_exp4(exp4_path: str, verified: dict) -> tuple[dict, list[dict]]:
    if not os.path.exists(exp4_path):
        return {"status": "MISSING"}, [{"claim_id": "EXP4_DEV21", "source_path": "runs/exp4_output_feedback/exp4_results.json", "status": "MISSING"}]
    src_rel = "runs/exp4_output_feedback/exp4_results.json"
    sha = sha256_file(exp4_path)
    d = json.load(open(exp4_path, "r", encoding="utf-8"))

    # Collect all 21 instances
    instances = []
    for mtag, mdata in d.get("models", {}).items():
        for tname, tdata in mdata.get("targets", {}).items():
            evals = {a: adata["truth"] for a, adata in tdata["actions"].items()}
            fb = {a: adata["feedback"] for a, adata in tdata["actions"].items()}
            instances.append({"key": f"{mtag}__{tname}", "physics": tdata["input_physics"], "evals": evals, "feedback": fb})

    offline = _compute_regret_and_offline_controls(instances)
    pofa = offline["pofa_v1_recomputed"]
    dev_ref = {r["code"]: r for r in verified["pofa_exp4_exp5"]["dev21"]}["pofa_v1"]

    checks = [
        check_close("C31_dev21_n", src_rel, sha, "count(exp4 instances)", pofa["n"], 21, tol=0),
        check_close("C31_dev21_pofa_dtgt", src_rel, sha, "mean(d_tgt_pp) over 21 dev", pofa["d_tgt"], dev_ref["d_tgt"], tol=0.002),
        check_close("C31_dev21_pofa_dsrc", src_rel, sha, "mean(d_src_pp) over 21 dev", pofa["d_src"], dev_ref["d_src"], tol=0.002),
        check_close("C31_dev21_pofa_wc", src_rel, sha, "mean(worst_cls_delta_pp) over 21 dev", pofa["wc"], dev_ref["wc"], tol=0.002),
        check_close("C31_dev21_pofa_neg", src_rel, sha, "count(d_tgt_pp < 0) over 21 dev", pofa["neg"], dev_ref["neg"], tol=0),
        check_close("C31_dev21_pofa_viol", src_rel, sha, "count(d_src<-1.5 or wc<-1.5) over 21 dev", pofa["viol"], dev_ref["viol"], tol=0),
    ]
    return {"status": "CHECKED", "n_instances": len(instances), **offline}, checks


def reconcile_exp5(exp5_path: str, verified: dict) -> tuple[dict, list[dict]]:
    if not os.path.exists(exp5_path):
        return {"status": "MISSING"}, [{"claim_id": "EXP5_BLIND41_AND_SUITED", "source_path": "runs/exp5_blind_validation/exp5_results.json", "status": "MISSING"}]
    src_rel = "runs/exp5_blind_validation/exp5_results.json"
    sha = sha256_file(exp5_path)
    d = json.load(open(exp5_path, "r", encoding="utf-8"))

    checks = []
    blind_instances = []
    suite_d_n64 = defaultdict(list)
    blind_n64 = defaultdict(list)
    suite_summaries = {}

    for sname, smodels in d.get("suites", {}).items():
        is_suite_d = sname.startswith("D_")
        s_insts = []
        act_counts = Counter()
        stage_counts = Counter()
        low_sup = 0
        zero_base = 0
        viols = []

        for mtag, mdata in smodels.items():
            for tname, tdata in mdata.get("targets", {}).items():
                if "n64_evals" in tdata:
                    for a, ev in tdata["n64_evals"].items():
                        (suite_d_n64 if is_suite_d else blind_n64)[a].append(ev)
                if is_suite_d:
                    continue
                phys = tdata["n32_physics"]
                fb = tdata["n32_feedback"]
                evals = tdata["n32_evals"]
                chosen_recomp, stage_tag = _select_pofa_from_records(phys, fb)
                stored_dec = tdata["frozen_decisions"]["pofa_v1"]
                if chosen_recomp != stored_dec["chosen"]:
                    checks.append({
                        "claim_id": f"EXP5_PARITY_{sname}_{mtag}_{tname}",
                        "source_path": src_rel, "source_sha256": sha,
                        "formula": "recomputed select_pofa_v1 == stored chosen",
                        "computed": chosen_recomp, "paper_value": stored_dec["chosen"],
                        "abs_diff": 1, "tol": 0, "status": "FAIL",
                    })
                act_counts[chosen_recomp] += 1
                stage_counts[stage_tag] += 1
                fb_keep = fb["keep"]
                if fb_keep.get("low_support_025"):
                    low_sup += 1
                if fb_keep.get("n_base_025", -1) == 0:
                    zero_base += 1
                if stored_dec["d_src_pp"] < -1.5 or stored_dec["worst_cls_delta_pp"] < -1.5:
                    viols.append({"model": mtag, "target": tname, **stored_dec})
                inst_obj = {"key": f"{sname}:{mtag}:{tname}", "physics": phys, "evals": evals, "feedback": fb}
                s_insts.append(inst_obj)
                blind_instances.append(inst_obj)

        if not is_suite_d:
            suite_summaries[sname] = {
                "n_instances": len(s_insts),
                "action_counts": dict(act_counts),
                "stage_breakdown": dict(stage_counts),
                "low_support_025_count": low_sup,
                "zero_base_025_count": zero_base,
                "safety_violations": viols,
                "offline": _compute_regret_and_offline_controls(s_insts),
            }

    all_blind_off = _compute_regret_and_offline_controls(blind_instances)
    pofa_b = all_blind_off["pofa_v1_recomputed"]
    bld_ref = {r["code"]: r for r in verified["pofa_exp4_exp5"]["blind41"]}
    dev_ref = {r["code"]: r for r in verified["pofa_exp4_exp5"]["dev21"]}

    checks += [
        check_close("C32_blind41_n", src_rel, sha, "count(exp5 A+B+C instances)", pofa_b["n"], 41, tol=0),
        check_close("C32_blind41_pofa_dtgt", src_rel, sha, "mean(d_tgt_pp) over 41 blind", pofa_b["d_tgt"], bld_ref["pofa_v1"]["d_tgt"], tol=0.002),
        check_close("C32_blind41_pofa_dsrc", src_rel, sha, "mean(d_src_pp) over 41 blind", pofa_b["d_src"], bld_ref["pofa_v1"]["d_src"], tol=0.002),
        check_close("C32_blind41_pofa_wc", src_rel, sha, "mean(worst_cls_delta_pp) over 41 blind", pofa_b["wc"], bld_ref["pofa_v1"]["wc"], tol=0.002),
        check_close("C32_blind41_pofa_neg", src_rel, sha, "count(d_tgt_pp < 0) over 41 blind", pofa_b["neg"], bld_ref["pofa_v1"]["neg"], tol=0),
        check_close("C32_blind41_pofa_viol", src_rel, sha, "count(viol) over 41 blind", pofa_b["viol"], bld_ref["pofa_v1"]["viol"], tol=0),
        check_close("C32_blind41_active_count", src_rel, sha, "count(chosen != keep) over 41 blind", all_blind_off["stage_breakdown"].get("active", 0), bld_ref["pofa_v1"]["active_inferred"], tol=0),
    ]

    # Reconcile equal-budget N=64 controls on BOTH Blind 41 and Suite D (21 dev)
    n64_map = [
        ("m1_m2_interp_a025", "n64_a025"),
        ("m1_m2_interp_a050", "n64_a050"),
        ("m1_m2_std_seq", "n64_std_seq"),
        ("m1_m2_prbn_3ax_obl", "n64_prbn"),
        ("m1_m2_std_bn", "n64_std_bn"),
    ]
    for a_key, code in n64_map:
        if blind_n64[a_key]:
            s = _summarize_decisions(blind_n64[a_key])
            checks.append(check_close(f"C32_blind41_{code}_dtgt", src_rel, sha, f"mean(n64 {a_key} d_tgt)", s["d_tgt"], bld_ref[code]["d_tgt"], tol=0.002))
            checks.append(check_close(f"C32_blind41_{code}_neg", src_rel, sha, f"neg(n64 {a_key})", s["neg"], bld_ref[code]["neg"], tol=0))
        if suite_d_n64[a_key]:
            s = _summarize_decisions(suite_d_n64[a_key])
            checks.append(check_close(f"C31_suiteD_{code}_dtgt", src_rel, sha, f"mean(suiteD n64 {a_key} d_tgt)", s["d_tgt"], dev_ref[code]["d_tgt"], tol=0.002))
            checks.append(check_close(f"C31_suiteD_{code}_neg", src_rel, sha, f"neg(suiteD n64 {a_key})", s["neg"], dev_ref[code]["neg"], tol=0))

    return {
        "status": "CHECKED",
        "pofa_v1_cfg": d.get("pofa_v1_cfg"),
        "all_blind_41": all_blind_off,
        "suites": suite_summaries,
        "suite_D_n64_summary": {k: _summarize_decisions(v) for k, v in suite_d_n64.items()},
    }, checks


def audit_bdd_all_splits_overlap(split_csv: str, focus_prefix: str = "fe189115") -> dict:
    if not os.path.exists(split_csv):
        return {"status": "MISSING"}
    prefixes_by_split = defaultdict(set)
    focus_hits = []
    with open(split_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sp = r.get("split", "<none>")
            iid = r.get("image_id", "")
            gid = r.get("group_id", "") or iid.split("-")[0]
            prefixes_by_split[sp].add(gid)
            if focus_prefix in iid or focus_prefix in gid:
                focus_hits.append({"image_id": iid, "group_id": gid, "split": sp})
    splits = sorted(prefixes_by_split.keys())
    pairwise = {}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1:]:
            ov = sorted(prefixes_by_split[s1] & prefixes_by_split[s2])
            pairwise[f"{s1}__vs__{s2}"] = {"n_shared_prefixes": len(ov), "sample_prefixes": ov[:10]}
    return {
        "status": "CHECKED",
        "splits_prefix_counts": {k: len(v) for k, v in prefixes_by_split.items()},
        "pairwise_prefix_overlap": pairwise,
        "focus_prefix": focus_prefix,
        "focus_by_split": dict(Counter(h["split"] for h in focus_hits)),
        "focus_hits": focus_hits[:20],
    }


def audit_antmoving_exclusions(manifest_csv: str, split_csv: str) -> dict:
    if not (os.path.exists(manifest_csv) and os.path.exists(split_csv)):
        return {"status": "MISSING"}
    with open(manifest_csv, "r", encoding="utf-8") as f:
        m_rows = list(csv.DictReader(f))
    with open(split_csv, "r", encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))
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
    return {
        "status": "CHECKED",
        "manifest_rows": len(m_rows),
        "split_rows": len(s_rows),
        "by_split": dict(split_counts),
        "n_excluded_from_primary4": len(excluded),
        "exclusion_reasons": dict(reason_counts),
        "excluded_sample": excluded[:25],
    }


def run_audit(root_dir: str = ROOT, verified_path: str = VERIFIED_DATA_PATH,
              out_path: str = DEFAULT_OUT_JSON, strict: bool = False) -> tuple[dict, int]:
    verified = json.load(open(verified_path, "r", encoding="utf-8"))
    report = {
        "repo_root": root_dir,
        "verified_report_data_sha256": sha256_file(verified_path),
        "artifacts": {},
        "checks": [],
    }
    present = 0
    for rel in KEY_ARTIFACTS:
        p = os.path.join(root_dir, rel)
        if os.path.exists(p):
            present += 1
            report["artifacts"][rel] = {"exists": True, "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
        else:
            report["artifacts"][rel] = {"exists": False}

    exp4_res, exp4_checks = reconcile_exp4(os.path.join(root_dir, "runs", "exp4_output_feedback", "exp4_results.json"), verified)
    exp5_res, exp5_checks = reconcile_exp5(os.path.join(root_dir, "runs", "exp5_blind_validation", "exp5_results.json"), verified)
    report["exp4_reconciliation"] = exp4_res
    report["exp5_reconciliation"] = exp5_res
    report["checks"] = exp4_checks + exp5_checks
    report["bdd_all_splits_overlap"] = audit_bdd_all_splits_overlap(os.path.join(root_dir, "deliverables", "bdd100k_split.csv"))
    report["antmoving_exclusions"] = audit_antmoving_exclusions(
        os.path.join(root_dir, "deliverables", "data_manifest.csv"),
        os.path.join(root_dir, "deliverables", "split_candidate.csv"),
    )

    counts = Counter(c["status"] for c in report["checks"])
    report["summary"] = {
        "artifacts_present": present,
        "artifacts_total": len(KEY_ARTIFACTS),
        "checks_pass": counts.get("PASS", 0),
        "checks_fail": counts.get("FAIL", 0),
        "checks_missing": counts.get("MISSING", 0),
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


def main():
    ap = argparse.ArgumentParser(description="Paper-grade VISAGE desktop raw-artifact numerical acceptance verifier.")
    ap.add_argument("--root", default=ROOT, help="Repository root containing runs/ and deliverables/.")
    ap.add_argument("--verified", default=VERIFIED_DATA_PATH, help="Path to verified_report_data.json.")
    ap.add_argument("--out", default=DEFAULT_OUT_JSON, help="Output JSON report path.")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any artifact or check is MISSING.")
    args = ap.parse_args()

    report, exit_code = run_audit(root_dir=args.root, verified_path=args.verified, out_path=args.out, strict=args.strict)
    s = report["summary"]
    print(f"Audited {s['artifacts_present']}/{s['artifacts_total']} raw artifacts -> {args.out}")
    print(f"Numerical checks: PASS={s['checks_pass']}  FAIL={s['checks_fail']}  MISSING={s['checks_missing']}")
    if exit_code != 0:
        print(f"VERIFICATION FAILED (exit_code={exit_code})", file=sys.stderr)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
