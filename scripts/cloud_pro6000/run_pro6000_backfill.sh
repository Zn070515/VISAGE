#!/usr/bin/env bash
set -uo pipefail
export PATH=/root/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/VISAGE

OUT_ROOT="runs/cross_family_pro6000"
CACHE_DIR="/root/autodl-tmp/cache_u8"
mkdir -p "$OUT_ROOT/logs" "$CACHE_DIR" work/pretrained

echo "================ [PRO6000-BACKFILL v3-FAST] STARTED $(date) ================"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

# Keep TiROD downloading via hf-mirror in background (resumable, already in progress if running)
if ! pgrep -f "[d]l_tirod.py" >/dev/null 2>&1; then
  python -u /root/autodl-tmp/dl_tirod.py >> "$OUT_ROOT/logs/dl_tirod.log" 2>&1 &
fi
PID_TIROD=$(pgrep -f "[d]l_tirod.py" | head -n 1 || true)
echo "[BG] dl_tirod.py running (pid=$PID_TIROD)"

# Extract s42 BDD100K checkpoints immediately (already uploaded!)
if [ -f /root/autodl-tmp/backfill_s42_ckpts.tar ]; then
  tar -xf /root/autodl-tmp/backfill_s42_ckpts.tar -C /root/autodl-tmp/VISAGE
  rm -f /root/autodl-tmp/backfill_s42_ckpts.tar
  echo "[CKPTS] Extracted s42 BDD100K checkpoints at $(date)"
fi

# Event loop: run BDD100K (Phase B + C) and TiROD (Phase A) in whichever order becomes ready FIRST!
DONE_BDD=0
DONE_TIROD=0

while [ "$DONE_BDD" -eq 0 ] || [ "$DONE_TIROD" -eq 0 ]; do
  # Check if BDD100K uploaded tar is ready
  if [ "$DONE_BDD" -eq 0 ] && [ -f /root/autodl-tmp/backfill_bdd100k_imgs.tar ]; then
    echo "================ [BDD100K READY] Extracting 22,700 images at $(date) ================"
    tar -xf /root/autodl-tmp/backfill_bdd100k_imgs.tar -C /root/autodl-tmp/VISAGE
    rm -f /root/autodl-tmp/backfill_bdd100k_imgs.tar
    echo "================ [PHASE B] s42 BDD100K Supplements (FCOS + RetinaNet in parallel, bs=64) at $(date) ================"
    PIDS_SUPP=()
    for tag in fcos_bdd100k_s42 retinanet_bdd100k_s42; do
      if [ -f "$OUT_ROOT/$tag/best.pt" ] && [ ! -f "$OUT_ROOT/$tag/eval_supplements.json" ]; then
        python -u scripts/eval_supplements.py \
          --ckpt "$OUT_ROOT/$tag/best.pt" --dataset bdd100k \
          --batch_size 64 --eval_batch_size 64 --coco_workers 8 \
          --out "$OUT_ROOT/$tag/eval_supplements.json" \
          > "$OUT_ROOT/logs/supp_${tag}.log" 2>&1 &
        PIDS_SUPP+=($!)
      fi
    done
    for p in "${PIDS_SUPP[@]}"; do wait "$p"; done
    echo "[PHASE B DONE] s42 BDD100K supplements finished at $(date)"

    echo "================ [PHASE C] BDD100K s43 (3 families, pipelined max_parallel=3) at $(date) ================"
    python -u scripts/run_cross_family_pro6000.py \
      --families fasterrcnn_r50_v2,rtdetr_l,retinanet_r50_v2 \
      --datasets bdd100k \
      --seeds 43 \
      --max_parallel 3 \
      --eval_parallel 3 \
      --workers 6 \
      --coco_workers 8 \
      --u8_cache_dir "$CACHE_DIR" \
      --out_root "$OUT_ROOT"
    rm -f "$CACHE_DIR"/bdd100k_*_u8.npy "$CACHE_DIR"/bdd100k_*_u8.npy.json
    python -u -c "import sys; sys.path.insert(0,'scripts'); import run_cross_family_pro6000 as M; M.aggregate_summary('$OUT_ROOT'); M.pack_archive('$OUT_ROOT', 'work/visage_s43_bdd100k_done.tar.gz', include_best_pt=False)"
    DONE_BDD=1
  fi

  # Check if TiROD download finished (all 5,615 images verified)
  if [ "$DONE_TIROD" -eq 0 ] && ! pgrep -f "[d]l_tirod.py" >/dev/null 2>&1; then
    if python -u /root/autodl-tmp/dl_tirod.py >> "$OUT_ROOT/logs/dl_tirod.log" 2>&1; then
      echo "================ [PHASE A] TiROD s43 (3 families, pipelined max_parallel=3) at $(date) ================"
      python -u scripts/run_cross_family_pro6000.py \
        --families fasterrcnn_r50_v2,rtdetr_l,retinanet_r50_v2 \
        --datasets tirod \
        --seeds 43 \
        --max_parallel 3 \
        --eval_parallel 3 \
        --workers 6 \
        --coco_workers 8 \
        --u8_cache_dir "$CACHE_DIR" \
        --out_root "$OUT_ROOT"
      rm -f "$CACHE_DIR"/tirod_*_u8.npy "$CACHE_DIR"/tirod_*_u8.npy.json
      python -u -c "import sys; sys.path.insert(0,'scripts'); import run_cross_family_pro6000 as M; M.aggregate_summary('$OUT_ROOT'); M.pack_archive('$OUT_ROOT', 'work/visage_s43_tirod_done.tar.gz', include_best_pt=False)"
      DONE_TIROD=1
    else
      echo "[WARN] dl_tirod retry still incomplete; re-launching in background..."
      python -u /root/autodl-tmp/dl_tirod.py >> "$OUT_ROOT/logs/dl_tirod.log" 2>&1 &
    fi
  fi

  sleep 10
done

rm -rf "$CACHE_DIR"
python -u -c "import sys; sys.path.insert(0,'scripts'); import run_cross_family_pro6000 as M; M.aggregate_summary('$OUT_ROOT'); M.pack_archive('$OUT_ROOT', 'work/visage_s43_backfill_results.tar.gz', include_best_pt=False)"
echo "================ [PRO6000-BACKFILL v3-FAST] ALL DONE $(date) ================"
