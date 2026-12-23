# -*- coding: utf-8 -*-
"""Zero-intrusion live TensorBoard exporter for VISAGE training & Phase C BN diagnostic logs.

Watches one or more run directories and streams:
  - Training runs (`train_log.jsonl`): train/loss, train/lr, train/epoch_sec, val/AP50_95_macro,
    val/AP50_macro, val/AP50_95_9cls_supported (BDD100K), val/best_AP50_95, val_per_class/*.
  - Phase C BDD100K BN suites (`*_phase_c.log` live & `*_eval_suite.json`):
    phase_c_views/{id_test,synth_dark_055,venue_night} across interventions + markdown summary table.

Usage:
  # One-shot sync of local BDD100K R=320 runs into runs/tb_logs:
  python scripts/tb_sync.py --runs_root runs/p2_bdd100k_r320 --tb_dir runs/tb_logs
  # Continuous live watch (e.g. AutoDL /root/tf-logs):
  python scripts/tb_sync.py --runs_root /root/autodl-tmp/VISAGE/runs/p2_bdd100k_r640 --tb_dir /root/tf-logs --watch 10
"""
from __future__ import annotations
import os, sys, re, json, time, argparse
from torch.utils.tensorboard import SummaryWriter

BDD_SUPPORTED_9 = (
    "pedestrian", "rider", "car", "truck", "bus",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
)
EVAL_LINE_RE = re.compile(
    r"^\[eval\]\s+(\S+)\s+id=([0-9.nan]+)\s+s055=([0-9.nan]+)\s+night=([0-9.nan]+)"
)


def _sync_train_logs(runs_roots: list[str], tb_dir: str, state: dict, writers: dict):
    updated = 0
    for root in runs_roots:
        if not os.path.isdir(root):
            continue
        root_abs = os.path.abspath(root)
        root_tag = os.path.basename(root_abs)
        for dp, _, fns in os.walk(root_abs):
            if "train_log.jsonl" not in fns:
                continue
            lp = os.path.join(dp, "train_log.jsonl")
            rel = os.path.relpath(dp, root_abs).replace("\\", "/")
            run_name = f"{root_tag}/{rel}" if rel != "." else root_tag
            prev = state.get(lp, 0)
            try:
                lines = [ln for ln in open(lp, encoding="utf-8") if ln.strip()]
            except OSError:
                continue
            if len(lines) <= prev:
                continue
            if run_name not in writers:
                writers[run_name] = SummaryWriter(log_dir=os.path.join(tb_dir, run_name))
            w = writers[run_name]
            for ln in lines[prev:]:
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                ep = int(rec.get("epoch", 0))
                if "train_loss" in rec:
                    w.add_scalar("train/loss", float(rec["train_loss"]), ep)
                if "lr" in rec:
                    w.add_scalar("train/lr", float(rec["lr"]), ep)
                if "sec" in rec:
                    w.add_scalar("train/epoch_sec", float(rec["sec"]), ep)
                if "val_AP50_95" in rec:
                    w.add_scalar("val/AP50_95_macro_pct", float(rec["val_AP50_95"]) * 100.0, ep)
                if "val_AP50" in rec:
                    w.add_scalar("val/AP50_macro_pct", float(rec["val_AP50"]) * 100.0, ep)
                if "best_AP50_95" in rec:
                    w.add_scalar("val/best_AP50_95_pct", float(rec["best_AP50_95"]) * 100.0, ep)
                pc = rec.get("val_per_class") or {}
                if isinstance(pc, dict):
                    for cname, v in pc.items():
                        if v is not None and v == v:
                            w.add_scalar(f"val_per_class/{cname}", float(v) * 100.0, ep)
                    if all(c in pc for c in BDD_SUPPORTED_9):
                        sup9 = sum(float(pc[c]) for c in BDD_SUPPORTED_9) / len(BDD_SUPPORTED_9) * 100.0
                        w.add_scalar("val/AP50_95_9cls_supported_pct", sup9, ep)
                updated += 1
            w.flush()
            state[lp] = len(lines)
    return updated


def _sync_phase_c_logs(runs_roots: list[str], tb_dir: str, state: dict, writers: dict):
    updated = 0
    for root in runs_roots:
        if not os.path.isdir(root):
            continue
        root_abs = os.path.abspath(root)
        root_tag = os.path.basename(root_abs)
        for dp, _, fns in os.walk(root_abs):
            for fn in sorted(fns):
                if not fn.endswith("_phase_c.log"):
                    continue
                lp = os.path.join(dp, fn)
                tag = fn[:-len("_phase_c.log")]
                run_name = f"{root_tag}/phase_c/{tag}"
                prev = state.get(lp, 0)
                try:
                    ev_lines = []
                    with open(lp, encoding="utf-8", errors="ignore") as f:
                        for ln in f:
                            m = EVAL_LINE_RE.match(ln.strip())
                            if m:
                                ev_lines.append(m.groups())
                except OSError:
                    continue
                if len(ev_lines) <= prev:
                    continue
                if run_name not in writers:
                    writers[run_name] = SummaryWriter(log_dir=os.path.join(tb_dir, run_name))
                w = writers[run_name]
                rows_md = ["| # | Intervention | id_test (%) | synth_dark_055 (%) | venue_night (%) |",
                           "|---:|---|---:|---:|---:|"]
                for idx, (iname, s_id, s_055, s_ni) in enumerate(ev_lines):
                    v_id, v_055, v_ni = float(s_id), float(s_055), float(s_ni)
                    rows_md.append(f"| {idx} | `{iname}` | {v_id:.2f} | {v_055:.2f} | {v_ni:.2f} |")
                    if idx >= prev:
                        w.add_scalar("phase_c/id_test_pct", v_id, idx)
                        w.add_scalar("phase_c/synth_dark_055_pct", v_055, idx)
                        w.add_scalar("phase_c/venue_night_pct", v_ni, idx)
                        w.add_scalar(f"phase_c_by_name/{iname}_night", v_ni, 0)
                        w.add_scalar(f"phase_c_by_name/{iname}_id", v_id, 0)
                        updated += 1
                w.add_text("phase_c/results_table", "\n".join(rows_md), len(ev_lines))
                w.flush()
                state[lp] = len(ev_lines)
    return updated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", nargs="+", required=True, help="One or more run root directories to scan")
    ap.add_argument("--tb_dir", default="runs/tb_logs", help="Output TensorBoard logdir")
    ap.add_argument("--watch", type=float, default=0.0, help="If >0, poll every N seconds continuously")
    args = ap.parse_args()

    os.makedirs(args.tb_dir, exist_ok=True)
    state = {}
    writers = {}
    try:
        while True:
            n1 = _sync_train_logs(args.runs_root, args.tb_dir, state, writers)
            n2 = _sync_phase_c_logs(args.runs_root, args.tb_dir, state, writers)
            if n1 or n2 or args.watch <= 0:
                print(f"[tb_sync] synced train_points={n1} phase_c_points={n2} active_writers={len(writers)} -> {args.tb_dir}", flush=True)
            if args.watch <= 0:
                break
            time.sleep(args.watch)
    finally:
        for w in writers.values():
            w.close()


if __name__ == "__main__":
    main()
