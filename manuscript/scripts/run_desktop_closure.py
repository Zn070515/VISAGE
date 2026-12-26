#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-Command Desktop Workstation Evidence-Closure Orchestrator (Zero Model Retraining).

Run on the RTX 4090 desktop workstation after `git pull` to complete ALL P0 + P1 pre-submission
evidence closure tasks in optimal order (~18–25 min total on RTX 4090):
  Step 1 [P0, <5s]:   Strict raw-artifact numerical acceptance verifier (v3: all 62 instances,
                      LODO recomputation, Stage-1/2 abstention split, phys_only_a025,
                      posthoc_phys_score_only, posthoc_phys_ret_only, Safe Oracle & regret).
  Step 2 [P1, <10s]:  Render real Fig. 2(a) AntMoving median-area counterfactual sample
                      via exact `intervene_ctrl` + verify in `--submission-mode`.
  Step 3 [P1, ~30s]:  Profile actual GPU wall-clock latency & per-stage peak VRAM on
                      BDD100K (`pre640_none_s42`) across offline + 3 online paths + 1-frame infer.
  Step 4 [P0, ~4min]: Run BDD100K Suite C (24 inst) exact 2,000-rep paired group-bootstrap CI
                      validating the 0.365 pp (74.9%) source-protection contrast.
  Step 5 [P1, ~15m]:  Run fair-protocol N=64 DUA (CVPR 2022) external baseline across all 62 inst.
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_step(name: str, cmd: list[str], allow_fail: bool = False) -> int:
    print(f"\n==================== {name} ====================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT)
    dt = time.perf_counter() - t0
    print(f"[{name}] exit={res.returncode}  elapsed={dt:.1f}s", flush=True)
    if res.returncode != 0 and not allow_fail:
        print(f"STOPPING: step `{name}` failed with exit code {res.returncode}.", file=sys.stderr)
        sys.exit(res.returncode)
    return res.returncode


def main():
    ap = argparse.ArgumentParser(description="Run all VISAGE P0 + P1 desktop evidence-closure jobs.")
    ap.add_argument("--python", default=sys.executable, help="Python executable (e.g. .venv\\Scripts\\python.exe).")
    ap.add_argument("--skip-dua", action="store_true", help="Skip Step 5 (DUA 62-instance baseline).")
    ap.add_argument("--skip-bdd-boot", action="store_true", help="Skip Step 4 (BDD Suite C 2,000-rep bootstrap).")
    ap.add_argument("--dua-suites", default="A,B,C,D", help="DUA suites to run (default A,B,C,D = all 62).")
    args = ap.parse_args()
    py = args.python

    t_all = time.perf_counter()
    run_step("Step 1 (P0): Strict Raw Numerical Acceptance Audit", [
        py, "manuscript/scripts/audit_desktop_raw.py", "--strict",
        "--out", "manuscript/data/desktop_raw_audit.json",
    ])
    run_step("Step 2a (P1): Render Real Fig. 2(a) Counterfactual Panel", [
        py, "manuscript/scripts/render_fig2a_desktop.py",
    ])
    run_step("Step 2b (P1): Rebuild Figures in --submission-mode", [
        py, "manuscript/scripts/generate_figures.py", "--submission-mode",
    ])
    run_step("Step 3 (P1): Profile Actual GPU Wall-Clock Latency & Per-Stage Peak VRAM", [
        py, "manuscript/scripts/benchmark_pofa_runtime_desktop.py",
        "--dataset", "bdd100k", "--run-dir", "runs/p2_bdd100k_r640/pre640_none_s42",
        "--require-cuda", "--out", "manuscript/data/desktop_runtime_profile.json",
    ])
    if not args.skip_bdd_boot:
        run_step("Step 4 (P0): BDD100K Suite C 2,000-Rep Paired Group-Bootstrap CI", [
            py, "manuscript/scripts/exp5_bdd_source_bootstrap.py",
            "--out", "manuscript/data/bdd_suite_c_bootstrap_2000.json",
        ])
    if not args.skip_dua:
        run_step("Step 5 (P1): Fair-Protocol N=64 DUA (CVPR 2022) External Baseline", [
            py, "manuscript/scripts/exp5_dua_baseline.py",
            "--suites", args.dua_suites,
            "--out", "manuscript/data/exp5_dua_baseline_results.json",
        ])

    print(f"\nALL REQUESTED DESKTOP CLOSURE STEPS COMPLETE ({time.perf_counter() - t_all:.1f}s total).")


if __name__ == "__main__":
    main()
