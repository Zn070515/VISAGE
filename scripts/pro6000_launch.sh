#!/usr/bin/env bash
# Ready-to-run AutoDL RTX PRO 6000 (96 GB) launcher for VISAGE Cross-Family + Reviewer Supplements.
# Usage:
#   # Quick 1-seed pilot (s42 only, ~20-30 min on PRO 6000):
#   bash scripts/pro6000_launch.sh 42
#
#   # Full 3-seed publication suite (s42,43,44, ~60-90 min on PRO 6000):
#   bash scripts/pro6000_launch.sh 42,43,44
set -euo pipefail

SEEDS="${1:-42,43,44}"
MAX_PARALLEL="${MAX_PARALLEL:-3}"
EVAL_PARALLEL="${EVAL_PARALLEL:-2}"
OUT_ROOT="${OUT_ROOT:-runs/cross_family_pro6000}"
ARCHIVE_OUT="${ARCHIVE_OUT:-work/cross_family_pro6000_results.tar.gz}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONIOENCODING=utf-8

echo "=== GPU CHECK ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

echo "=== DATASET CHECK ==="
for p in data/AntMoving_Dataset_Clean data/TiROD data/BDD100K deliverables/split_candidate.csv deliverables/tirod_split.csv deliverables/bdd100k_split.csv; do
  if [ ! -e "$p" ]; then
    echo "[ERROR] Missing required path: $p"
    exit 1
  fi
done
echo "All datasets & manifests verified."

echo "=== LAUNCHING PRO 6000 CROSS-FAMILY SUITE (seeds=$SEEDS, max_parallel=$MAX_PARALLEL) ==="
python scripts/run_cross_family_pro6000.py \
  --families fasterrcnn_r50_v2,rtdetr_l \
  --datasets antmoving,tirod,bdd100k \
  --seeds "$SEEDS" \
  --max_parallel "$MAX_PARALLEL" \
  --eval_parallel "$EVAL_PARALLEL" \
  --workers 6 \
  --coco_workers 8 \
  --out_root "$OUT_ROOT" \
  --also_eval_yolo_supplements \
  --archive_out "$ARCHIVE_OUT"
