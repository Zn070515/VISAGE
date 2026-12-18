# VISAGE throughput benchmark (RTX 4090 workstation, short-subset run)

Date: 2026-12-18 · Source JSON: `deliverables/THROUGHPUT_BENCHMARK.json` (timestamp 2026-12-18T10:51:34); log: `work/benchmark_throughput_v2.log`. Earlier benchmark with a stale cache key is kept at `work/THROUGHPUT_BENCHMARK_v1_broken.json` for provenance and is superseded.
Hardware/software: Ryzen 9 9950X (16C/32T), 95.65 GB RAM, NVIDIA GeForce RTX 4090 24 GB (driver 610.62), Windows 11, PyTorch 2.14.1+cu130, Python 3.12.10 `.venv`; YOLO11n random-init (nc=5, 2,590,815 params), imgsz=160, batch=64, rgb_full condition, subset 512 train images, 16 val images, 1 epoch, CUDA deterministic, TF32 off, cuDNN benchmark off.

## 1. Single-run configurations (1 epoch of 512 images)

| config | workers | amp | channels_last | cache | wall s (incl. import) | train-loop s | train img/s |
|---|---:|---|---|---|---:|---:|---:|
| baseline_w0_fp32 | 0 | fp32 | no | no | 3.57 | 0.98 | **522.4** |
| workers4_fp32 | 4 | fp32 | no | no | 8.82 | 4.30 | 119.1 |
| workers8_fp32 | 8 | fp32 | no | no | 12.91 | 8.27 | 61.9 |
| workers4_fp16 | 4 | fp16 | no | no | 9.82 | 5.56 | 92.1 |
| workers4_bf16 | 4 | bf16 | no | no | 8.91 | 4.48 | 114.3 |
| workers4_fp32_cl | 4 | fp32 | yes | no | 8.75 | 4.56 | 112.3 |
| workers4_fp16_cl | 4 | fp16 | yes | no | 9.37 | 4.92 | 104.1 |
| cache_w4_fp32 | 4 | fp32 | no | yes | 8.54 | 4.31 | 118.8 |
| cache_w4_fp16_cl | 4 | fp16 | yes | yes | 9.32 | 5.02 | 102.0 |

Notes: `train img/s` = 512 / `train_loop_sec`; the training loop timer starts before the first batch and therefore includes DataLoader worker startup on epoch 0. The cached tensor file is `work/cache/rgb_full_train_R160_letterbox_229b7330591bff005b9d20a1.npy` (4027 × 3 × 160 × 160 float32 memmap, 1.15 GiB, raw code values 0–255, keyed by split+manifest content, condition, R, protocol; not used for photometric-augmented training). `cache_w4_*` runs completed with `cache=true` and no error in this v2 benchmark.

## 2. Independent-process concurrency (subset 512, fp16, workers=2, 1 epoch each)

| concurrent runs | succeeded | wall s | runs/min | aggregate img/s |
|---:|---:|---:|---:|---:|
| 1 | 1 | 7.40 | 8.10 | 69.2 |
| 2 | 2 | 8.33 | 14.40 | 122.9 |
| 4 | 4 | 9.89 | 24.27 | 207.1 |

4 concurrent independent processes completed 3.0× as many runs/min as 1 (no failures/OOM in any configuration). No DDP/MPS was used.

## 3. Observed full-run throughput (real 20-epoch training runs with evaluation)

From the `runs/p2_seeds10` queue (35 runs = 5 conditions × 7 new seeds, 20 epochs, workers=2, 4 concurrent processes on the same GPU): the 35 runs plus retry of 2 launch-failed jobs completed between 23:22:29 and 23:51:25 (≈29 min) → **≈72 full 20-epoch runs/hour** including per-epoch val evaluation (849 images, full COCO eval each epoch) and final val/id_test/venue evaluation. Mean reported `train_seconds` per full run was ≈180 s (includes 20 val evaluations). Per-epoch train loop alone took ~5–10 s depending on concurrency and condition; best epoch always 17–19/20.

## 4. Interpretation and caveats

- **worker processes hurt at this scale on Windows.** For 512 images (8 batches), `workers=0` is ~4.4× faster in the training loop than `workers=4` and ~8× faster than `workers=8`; the cost is Python spawn/pipe serialization per epoch, and with `persistent_workers=True` only the first epoch pays worker startup, which still dominates a 1-epoch benchmark. Multi-epoch production runs used `workers=2` with 4 concurrent jobs and achieved the throughput in §3; a multi-epoch workers=0 comparison is not yet run.
- **Shared memmap cache gave no measurable speedup at workers=4** (118.8 vs 119.1 img/s): with worker processes the bottleneck is tensor IPC, not JPEG decode/sampling. Cache building is still useful for eliminating repeated decode/color conversion and is fast (4027 images ≈ 4 s, 1.15 GiB per condition at R=160).
- **AMP / channels_last did not improve this short-subset measurement** (fp16 92.1, fp16+cl 104.1 vs fp32 119.1 img/s); the measurement is dominated by fixed startup/IPC overhead and a tiny model, so this is not evidence against AMP for longer/larger workloads. All scientific runs reported in the other reports use FP32 reference mode (`amp_mode=fp32`).
- Metrics requested by the review that were not instrumented in this short benchmark: GPU/CPU utilization and power time series, data-wait fraction, per-stage timing (decode vs sample vs forward), OOM/retry counters beyond the concurrency errors list. These remain TODO for a dedicated profiler run; results here are wall/train-loop only.
- The benchmark is infrastructure-only and is not mixed into any scientific comparison.
