## 6. Physics-Guided Constrained Output-Feedback Adaptation (POFA-v1)

Because structured single-step operators rarely beat uniform scalar shrinkage while unconditional updates risk negative transfer, we formulate POFA-v1, a source-assisted, gradient-free, one-shot selective normalization policy over five two-site BN actions with explicit abstention (Fig. 7). Learned detector weights remain frozen throughout. Offline setup uses $N_{\mathrm{ref}}=192$ labeled source images to construct $(\mathbf{A}, \mathbf{Q}_B)$, while online deployment reads unlabeled source feedback ($N_{\mathrm{sfb}}=32$) alongside disjoint unlabeled target calibration ($N_{\mathrm{cal}}=32$) and target feedback ($N_{\mathrm{fb}}=32$) sets, requiring zero target labels.

### 6.1 Predefined Sites, State Coordinates, and Compact Action Pool

We fix three observation layers $\mathcal{L}_{\mathrm{obs}}=\{\texttt{model.0.bn},\,\texttt{model.1.bn},\,\texttt{model.2.cv1.bn}\}$ and two actuation sites $\mathcal{L}_{\mathrm{act}}=\{\texttt{model.1.bn},\,\texttt{model.2.cv1.bn}\}$. BN states reside in log-variance coordinates $\mathbf{s}_\ell=[\boldsymbol{\mu}_\ell;\,\log(\mathbf{v}_\ell+\epsilon)]$ ($\epsilon=10^{-6}$) with empirical source Fisher weights $\mathbf{W}_\ell=\mathrm{diag}([\mathbf{v}_{\ell,\mathrm{src}}^{-1/2};\,\mathbf{1}_{C_\ell}/\sqrt{2}])$. Photometric inversion operates on $\mathbf{d}_{\mathrm{pool},\ell}=\mathbf{s}_{\ell,\mathrm{tgt}}-\mathbf{s}_{\ell,\mathrm{src}}$, whereas direct interpolation operates on $\mathbf{d}_{\mathrm{ckpt},\ell}=\mathbf{s}_{\ell,\mathrm{tgt}}-\mathbf{s}_{\ell,\mathrm{ckpt}}$ in the same log-variance space, updating $v_{\ell,\mathrm{new}}=\max(\exp(\mathrm{clip}(\log(v_{\ell,\mathrm{ckpt}}+\epsilon)+\Delta\log v_\ell,-20,20))-\epsilon,\,10^{-6})$. Checkpoint buffers $\mathbf{s}_{\mathrm{ckpt}}$ are restored before every candidate and target domain.

From exact target moments on $x_{\mathrm{tcal}}$ ($N_{\mathrm{cal}}=32$), POFA-v1 constructs five actions $\mathcal{A}_5$ over $\mathcal{L}_{\mathrm{act}}$ (exact repository action keys in Supplement S0):
1. **Keep:** zero update ($\Delta\mathbf{s}_\ell=\mathbf{0}$);
2. **Interp-0.25:** dual-layer scalar interpolation $\Delta\mathbf{s}_\ell = 0.25\,\mathbf{d}_{\mathrm{ckpt},\ell}$;
3. **Interp-0.50:** dual-layer scalar interpolation $\Delta\mathbf{s}_\ell = 0.50\,\mathbf{d}_{\mathrm{ckpt},\ell}$;
4. **SeqBN:** sequential two-layer BN (apply $\mathbf{d}_{\mathrm{ckpt},\mathrm{m1}}$, then re-measure exact `model.2.cv1.bn` moments on $x_{\mathrm{tcal}}$);
5. **PRBN-3ax:** 3-axis regularized oblique update $\Delta\mathbf{s}_\ell = \mathbf{A}_{3,\ell}\hat{\mathbf{u}}_{3,\mathrm{obl}}$ ($\lambda_{\mathrm{rel}}=0.05$; dual-layer updates are uncapped).

Simultaneous full replacement (`Fixed-StdBN`) is excluded from $\mathcal{A}_5$ and retained only as an external comparator.

### 6.2 Two-Stage Gating and Constrained Action Selection

**Stage 1: Physical consistency gate.** Before evaluating candidate outputs, POFA-v1 checks three label-free criteria on $x_{\mathrm{tcal}}$ (rounded to four decimals):
$$
\begin{aligned}
\min_{\ell\in\mathcal{L}_{\mathrm{obs}}} \mathrm{LOLO\_cos}(\ell) &\ge 0.45, \\
\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}} \le 0.10, &\qquad |\hat{u}_{\mathrm{exp}}| \ge 0.05.
\end{aligned}
$$
Here $\mathrm{LOLO\_cos}(\ell)$ is the Fisher-weighted cosine similarity between observed drift on layer $\ell$ and the 5-axis regularized oblique prediction from the other two layers ($\mathbf{Q}_{B,-\ell}$ at $90\%$ energy, max rank 6); $\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}}=\frac{1}{C_{\mathrm{m1}}}\sum_{c}\Delta\log v_{\mathrm{m1},c}$ is the signed mean log-variance shift on `model.1.bn` (rejecting variance-expanding shifts such as TiROD); and $|\hat{u}_{\mathrm{exp}}|$ is the 3-axis oblique log-exposure magnitude. Failing any condition triggers immediate Stage-1 abstention (Keep).

**Stage 2: Output-feedback constraints and ranking.** When Stage 1 passes, each $a\in\mathcal{A}_5$ is evaluated on disjoint unlabeled feedback sets $x_{\mathrm{tfb}}$ (32 target images) and $x_{\mathrm{sfb}}$ (32 source images). Let $\mathcal{D}_0(x)$ and $\mathcal{D}_a(x)$ be post-NMS detections (`conf >= 0.05`, $\mathrm{IoU}=0.7$, `maxDet = 300`). Per image, baseline and candidate boxes are paired via greedy one-to-one same-class matching sorted by descending confidence at $\mathrm{IoU}\ge 0.5$, yielding four rounded label-free proxies:
* **Low-support-safe target retention (`tgt_ret_eff`):** Fraction of baseline boxes at $\ge t$ matched to candidate boxes at $\ge t$ (returning 1.0 if baseline count is zero), using $t=0.25$ when baseline count $\ge 5$ and $t=0.10$ otherwise.
* **Unlabeled source retention (`src_ret_025`):** Same retention at $t=0.25$ on $x_{\mathrm{sfb}}$.
* **Smoothed low-confidence count ratio (`det_ratio_005`):** $(N_{a,\ge 0.05}+1)/(N_{0,\ge 0.05}+1)$ on $x_{\mathrm{tfb}}$ as an unlabeled count-expansion guard.
* **Unconditional baseline-box score delta (`uncond_score_delta`):** For every baseline target box $i$ with $s_{0,i}\ge 0.10$, match against candidate boxes at $\ge 0.05$, assign $s_{a,i}=0.0$ if unmatched (avoiding matched-only selection bias), and take the median of $s_{a,i}-s_{0,i}$ (0.0 if empty).

A non-Keep action $a$ enters the feasible set $\mathcal{F}$ iff
$$
\begin{aligned}
\mathrm{tgt\_ret\_eff}(a) &\ge 0.80, \qquad \mathrm{src\_ret\_025}(a) \ge 0.92, \\
&\mathrm{det\_ratio\_005}(a) \le 1.35.
\end{aligned}
$$
Because Keep always belongs to $\mathcal{F}$, POFA-v1 selects
$$
a^* = \arg\max_{a\in\mathcal{F}} \big(\mathrm{uncond\_score\_delta}(a),\; -\|\Delta\mathbf{s}(a)\|_F\big),
$$
breaking ties by smallest Fisher norm, and thus preferring Keep whenever no feasible action improves the score proxy. Abstention can therefore occur through two distinct pathways: Stage-1 early rejection or Stage-2 constraint/tie-break fallback.

### 6.3 LODO Calibration and Measured Deployment Cost

Thresholds were selected via 3-fold LODO cross-validation on the 21 development instances over a 72-configuration grid (`lolo_thr` $\in\{0.45,0.50\}$, `lvr_max` $\in\{0.10,0.30,99.0\}$, `tret_min` $\in\{0.80,0.85\}$, `sret_min` $\in\{0.88,0.92\}$, and three ranking keys, with `u_exp_min` $=0.05$, `det05_max` $=1.35$) maximizing domain-balanced utility:
$$
\frac{1}{|\mathcal{D}_{\mathrm{tr}}|}\sum_{d\in\mathcal{D}_{\mathrm{tr}}}\overline{\Delta\mathrm{tgt}+0.5\min(0,\Delta\mathrm{src})+0.5\min(0,\Delta\mathrm{wc})}.
$$
All three held-out folds selected `uncond_score_delta`, and majority consensus yielded the frozen configuration evaluated without modification in Section 7.2.

Equal-budget ($N=64$) fixed baselines match POFA-v1 in unlabeled target-image count ($32+32=64$), not forward compute. Under short-circuiting deployment (Algorithm 1), Stage-1 early exit requires 32 calibration forward passes on $x_{\mathrm{tcal}}$, whereas passing Stage 1 requires up to 384 zero-backprop forward passes (32 calibration + 32 SeqBN + $5\times 64$ feedback evaluations), plus one-time offline setup on $N_{\mathrm{ref}}=192$ source images ($2{,}112$ passes for source moments and $\mathbf{A}$, plus additional subgroup passes for $\mathbf{B}$). Direct CUDA profiling of this short-circuiting path on an NVIDIA RTX 4090 for a representative BDD100K $R=640$ checkpoint (`pre640_none_s42`, batch 32, cached tensors) measures 10.22 s for offline setup (1,380.1 MB peak VRAM), 0.031 s (31 ms, 1,368.3 MB) for Stage-1 early exit on `calib_night` (twice as fast as Fixed-0.25 at 0.063 s, 1,373.4 MB), and 1.371 s (0.041 s Stage 1 + 0.032 s candidates + 1.299 s Stage 2, 1,368.3 MB) for full selection on `synth_dark035_warm`. Applying the observed extension early-exit rate (24/41 Stage-1 exits, 17/41 Stage-2 evaluations) yields an illustrative BDD100K rate-weighted estimate of $\approx 0.59\text{ s}$ per instance. Updating only BN running statistics adds no architectural operations or parameters; post-adaptation single-frame inference on applied Interp-0.25 buffers measures 4.21 ms raw forward and 4.62 ms forward plus NMS at 48.4 MB peak VRAM.

```text
Algorithm 1: Frozen POFA-v1 (Short-Circuiting Deployment Procedure)
Input:  Frozen detector f_theta with checkpoint BN state s_ckpt; offline source (s_src, W_F),
        Jacobians (A, A_3), luminance-matched nuisance basis Q_B (N_ref=192);
        unlabeled target calib x_tcal (32), disjoint target fb x_tfb (32), source fb x_sfb (32).
Output: Selected action a* in A_5 and updated BN buffers (or restored s_ckpt if a* = Keep).

1. Restore s_ckpt; measure exact s_tgt on x_tcal; set d_pool = s_tgt - s_src, d_ckpt = s_tgt - s_ckpt.
2. Compute 5-ax LOLO cosines on L_obs, signed lvr_m1, and 3-ax oblique u_3ax_obl; round to 4 dec.
3. If min(LOLO_cos) < 0.45 OR lvr_m1_signed > 0.10 OR |u_exp| < 0.05:
       return Keep (Stage-1 early exit; s_ckpt restored; 32 forward passes).
4. Build candidate deltas Delta_s(a) for a in A_5 = {Keep, Interp-0.25, Interp-0.50, SeqBN, PRBN-3ax}
   over {model.1.bn, model.2.cv1.bn} (log-variance coordinates; dual PRBN-3ax uncapped).
5. Compute baseline detections D_0(x_tfb), D_0(x_sfb); initialize feasible set F <- {Keep}.
6. For each a in A_5 \ {Keep}:
       Restore s_ckpt; apply Delta_s(a); run standard inference on x_tfb and x_sfb.
       Compute rounded (tgt_ret_eff, src_ret_025, det_ratio_005, uncond_score_delta, fisher_norm).
       If tgt_ret_eff >= 0.80 AND src_ret_025 >= 0.92 AND det_ratio_005 <= 1.35:
           F <- F U {a}.
7. Select a* = argmax_{a in F} (uncond_score_delta(a), -fisher_norm(a)).
8. Restore s_ckpt; apply Delta_s(a*); return a*.
```
