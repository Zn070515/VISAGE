# VISAGE Cross-Family & Next-Gen C-TTA Audit Report (Auto-Generated from Raw JSONs)

> **Auto-generated**: `2026-12-29 15:25 CST` via `scripts/generate_master_audit_report.py` (100% raw-JSON derived; zero hand-edited tables).  
> **Scope**: `37` POFA checkpoints (`147` model-target instances), `45` supplement JSONs, and `28` SPAN/C-TTA instances.  
> **Violation Criterion (`Viol`)**: `d_src_pp < -1.5` or `worst_cls_delta_pp < -1.5`; **Negative (`Neg`)**: `d_tgt_pp < -0.05`.

---

## 1. Cross-Family Fisher-Rao Photometric Geometry

- **5-axis -> 3-axis condition-number reduction**: **`6.65x - 21.63x`** across all `37` evaluated BN checkpoints.
- **Principal angle separation**: `theta_min(A5, B)` in **`[16.32°, 31.83°]`** -> `theta_min(A3, B)` in **`[24.30°, 46.48°]`** (monotonically widened on `37/37` checkpoints).

## 2. Zero-Retuning POFA-v1 Reality Check & Safe-Oracle Audit (All PRO 6000 Snapshot Instances)

| Method | N | Mean d_tgt (pp) | Mean d_src (pp) | Mean wc (pp) | Neg (`<-0.05`) | Viol (`<-1.5`) |
|---|---:|---:|---:|---:|---:|---:|
| **POFA-v1 (Frozen)** | 147 | `+0.019` | `-0.137` | `-0.637` | `10/147` | `8/147` |
| OutputOnly (Stage-2) | 147 | `+0.015` | `-0.132` | `-0.732` | `16/147` | `11/147` |
| PhysGate-0.25 (Stage-1) | 147 | `-0.222` | `-0.205` | `-1.293` | `36/147` | `28/147` |
| PhysGate-0.50 (Stage-1) | 147 | `-2.106` | `-1.534` | `-4.652` | `45/147` | `47/147` |
| Fixed-0.25 (N=64) | 147 | `-0.465` | `-0.773` | `-2.235` | `71/147` | `51/147` |
| Fixed-0.50 (N=64) | 147 | `-2.774` | `-3.501` | `-6.642` | `86/147` | `94/147` |
| Std-BN (N=64) | 147 | `-5.722` | `-9.772` | `-12.536` | `120/147` | `139/147` |
| DUA-N64 | 147 | `+1.440` | `-2.478` | `-1.360` | `38/147` | `107/147` |

**POFA-v1 Safe-Oracle Decision Breakdown**: `correct_abstain`=60 (40.8%), `missed_safe`=57 (38.8%), `captured_safe`=17 (11.6%), `violating_active`=8 (5.4%), `unproductive_active`=5 (3.4%) | Abstention source: `stage1`=68, `stage2`=49, `active`=30.

> **Honest Interpretation**: Frozen `POFA-v1` cuts safety violations by >13x vs `DUA-N64` (`8/147` vs `107/147`) and >3.5x vs `PhysGate-0.25` (`28/147`), functioning primarily as a **conservative risk filter** rather than a high-gain universal adapter (`+0.019 pp` mean, `57` missed safe opportunities). Note also that `eval_supplements.py`'s prior `AdaBN-AllBN`/`MixNorm-AllBN` used simultaneous frozen-snapshot replacement; fair sequential/online propagation controls (`seq_adabn_allbn`, `seq_mixnorm_allbn_a025`) have been added via `scripts/eval_seq_adabn_control.py`.

## 3. Label-Free `B_unlab` & `N_ref` Sample-Complexity Parity (All Snapshot Supplements)

| `N_ref` | Parity vs `labeled_B@192` | False Passes vs `labeled_B@192` |
|---|---:|---:|
| `Nref_32` | `144/165` (**87.3%**) | `18` |
| `Nref_64` | `151/165` (**91.5%**) | `5` |
| `Nref_128` | `159/165` (**96.4%**) | `0` |
| `Nref_192` | `157/165` (**95.2%**) | `1` |

## 4. Next-Gen Single-Pass (`1.0x` Deploy) `SPAN` & `C-TTA` Benchmark (Audit-Calibrated)

> **Caveat & Provenance**: Local `yolo11m_antmoving_s44` (`40.22%` base AP) is weaker than the cloud PRO 6000 `yolo11m_antmoving_s44` (`69.12%` base AP). Both the full `28`-instance mean and the `27`-instance mean (excluding the weak local checkpoint) are reported below. `C-TTA Keep`, `C-TTA+SPAN`, and `C-TTA a025` form a genuine **Pareto trade-off frontier** (none strictly dominates all others on both axes).

| Method | 28-Inst d_tgt / d_src (Neg / Viol) | 27-Inst (Excl. Weak Local) d_tgt / d_src (Neg / Viol) |
|---|---:|---:|
| `bn_a025` | `+1.682 / -0.271` (`4/28` · `0`) | `+1.275 / -0.260` (`4/27` · `0`) |
| `dua_n64` | `+2.396 / -1.961` (`10/28` · `16`) | `+1.835 / -1.534` (`10/27` · `15`) |
| `tent_n64` | `+2.097 / -0.358` (`5/28` · `1`) | `+1.759 / -0.286` (`5/27` · `0`) |
| `span_local` | `+0.679 / -0.065` (`8/28` · `0`) | `+0.580 / -0.018` (`8/27` · `0`) |
| `span_calib` | `+0.729 / -0.053` (`5/28` · `0`) | `+0.683 / -0.047` (`5/27` · `0`) |
| `span_calib_a075` | `+0.757 / -0.119` (`8/28` · `0`) | `+0.705 / -0.097` (`8/27` · `0`) |
| `span_hybrid` | `+0.783 / -0.022` (`6/28` · `0`) | `+0.697 / -0.017` (`6/27` · `0`) |
| `ctta_keep_init` | `+1.958 / -0.023` (`2/28` · `0`) | `+1.334 / -0.002` (`2/27` · `0`) |
| `ctta_a025_init` | `+2.574 / -0.212` (`2/28` · `0`) | `+1.989 / -0.184` (`2/27` · `0`) |
| `ctta_plus_span` | `+2.458 / -0.087` (`2/28` · `0`) | `+1.885 / -0.054` (`2/27` · `0`) |

---

## 5. Active Vertical Research Roadmap (P0 + P1)

1. **P0-Fair All-BN Control**: Sequential/online `seq_adabn_allbn` & `seq_mixnorm_allbn_a025` across all 5 BN families (`scripts/eval_seq_adabn_control.py`).
2. **P0-C-TTA Component Ablations & Trajectory-Aware C-TTA v2** (`scripts/eval_ctta_v2_ablation.py`):
   - Remove source anchor (`ctta_no_anchor`), single-state pseudo-labels (`ctta_single_state_pl`),
   - Trajectory-reliability weighted supervision (`ctta_v2_traj_w`), uncertain-region negative-supervision masking (`ctta_v2_traj_ign`), and automatic `keep`/`a025` init selection (`ctta_v2_auto_init`),
   - Full resource transparency logging (`adapt_wall_s`, `peak_vram_mb`, `n_tgt_imgs`, `n_src_unlabeled_imgs`, `n_adapt_forwards`, `deploy_passes=1.0`).
3. **P1-High-Perf Cloud `YOLO11m` 3-Seed + Cross-Architecture Validation**: Cloud `YOLO11m` 3-seed (`s42-s44`), `YOLO11n` 3-seed, `Faster R-CNN`, `RetinaNet`, `FCOS`, and `RT-DETR-L`.
