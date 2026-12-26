## 6. Physics-Guided Constrained Output-Feedback Adaptation (POFA-v1)

Because elaborate single-step actuators rarely outperform scalar shrinkage while blind updates risk negative transfer, we formulate **POFA-v1**—a **source-assisted, gradient-free, one-shot selective adaptation policy** over five two-site BN actions with explicit `keep` abstention (**Fig. 7**). POFA-v1 leaves all learned weights frozen, avoids continuous closed-loop optimization, and is explicitly source-assisted: offline setup uses $N_{\mathrm{ref}}=192$ labeled source images to construct $(A, Q_B)$, while deployment reads unlabeled source feedback ($N_{\mathrm{sfb}}=32$) alongside disjoint unlabeled target calibration ($N_{\mathrm{cal}}=32$) and target feedback ($N_{\mathrm{fb}}=32$) sets, with zero target annotations.

### 6.1 Predefined Sites, State Coordinates, and Compact Action Pool

We fix three observation layers $\mathcal{L}_{\mathrm{obs}}=\{\texttt{model.0.bn},\,\texttt{model.1.bn},\,\texttt{model.2.cv1.bn}\}$ and two actuation sites $\mathcal{L}_{\mathrm{act}}=\{\texttt{model.1.bn},\,\texttt{model.2.cv1.bn}\}$. BN states live in log-variance coordinates $s_\ell=[\mu_\ell;\,\log(v_\ell+\epsilon)]$ ($\epsilon=10^{-6}$) with empirical source Fisher weights $W_\ell=[v_{\ell,\mathrm{src}}^{-1/2};\,\mathbf{1}_{C_\ell}/\sqrt{2}]$. Photometric inversion acts on $d_{\mathrm{pool},\ell}=s_{\ell,\mathrm{tgt}}-s_{\ell,\mathrm{src}}$, whereas direct interpolation acts on $d_{\mathrm{ckpt},\ell}=s_{\ell,\mathrm{tgt}}-s_{\ell,\mathrm{ckpt}}$ in the same log-variance space, updating $v_{\ell,\mathrm{new}}=\max(\exp(\mathrm{clip}(\log(v_{\ell,\mathrm{ckpt}}+\epsilon)+\Delta\log v_\ell,-20,20))-\epsilon,\,10^{-6})$. Frozen checkpoint buffers $s_{\mathrm{ckpt}}$ are restored before every candidate and target domain.

From exact target moments on $x_{\mathrm{tcal}}$ ($N_{\mathrm{cal}}=32$), POFA-v1 evaluates five actions $\mathcal{A}_5$ over $\mathcal{L}_{\mathrm{act}}$:
1. `keep`: zero update ($\Delta s_\ell=0$);
2. `m1_m2_interp_a025`: dual-layer scalar interpolation $\Delta s_\ell = 0.25\,d_{\mathrm{ckpt},\ell}$;
3. `m1_m2_interp_a050`: dual-layer scalar interpolation $\Delta s_\ell = 0.50\,d_{\mathrm{ckpt},\ell}$;
4. `m1_m2_std_seq`: sequential two-layer BN (apply $d_{\mathrm{ckpt},\mathrm{m1}}$, then re-measure exact `model.2.cv1.bn` moments on $x_{\mathrm{tcal}}$);
5. `m1_m2_prbn_3ax_obl`: 3-axis regularized oblique update $\Delta s_\ell = A_{3,\ell}\hat{u}_{3,\mathrm{obl}}$ ($\lambda_{\mathrm{rel}}=0.05$; dual-layer updates are uncapped).

Simultaneous full replacement (`m1_m2_std_bn`) serves strictly as an external comparator outside $\mathcal{A}_5$.

### 6.2 Two-Stage Gating and Constrained Action Selection

**Stage 1: Input-side physical consistency gate.** Before evaluating candidate outputs, POFA-v1 checks three label-free state-space criteria on $x_{\mathrm{tcal}}$ (rounded to four decimals, matching executable `POFA_V1_CFG`):
$$
\begin{aligned}
\min_{\ell\in\mathcal{L}_{\mathrm{obs}}} \mathrm{LOLO\_cos}(\ell) &\ge 0.45, \\
\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}} \le 0.10, &\qquad |\hat{u}_{\mathrm{exp}}| \ge 0.05.
\end{aligned}
$$
Here $\mathrm{LOLO\_cos}(\ell)$ measures Fisher-weighted cosine agreement between observed drift on layer $\ell$ and the 5-axis regularized oblique prediction from the remaining two layers ($Q_{B,-\ell}$ at $90\%$ energy, max rank 6); $\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}}=\frac{1}{C_{\mathrm{m1}}}\sum_{c}\Delta\log v_{\mathrm{m1},c}$ is the **signed** mean log-variance ratio on `model.1.bn` (rejecting variance-expanding shifts such as TiROD); and $|\hat{u}_{\mathrm{exp}}|$ is the 3-axis oblique log-exposure magnitude. Failing any inequality triggers immediate early-exit abstention (`keep`).

**Stage 2: Output-side proxy constraints and ranking.** When Stage 1 passes, each $a\in\mathcal{A}_5$ is evaluated on disjoint unlabeled feedback sets $x_{\mathrm{tfb}}$ ($32$ target images) and $x_{\mathrm{sfb}}$ ($32$ source images). Let $\mathcal{D}_0(x)$ and $\mathcal{D}_a(x)$ be post-NMS detections (`conf >= 0.05`, `IoU = 0.7`, `maxDet = 300`). Per image, baseline and candidate boxes are paired via greedy one-to-one same-class matching sorted by descending confidence at $\mathrm{IoU}\ge 0.5$ (without labels), yielding four rounded proxies:
* **`tgt_ret_eff` (low-support-safe target retention):** Fraction of baseline boxes at $\ge t$ matched to candidate boxes at $\ge t$ (returning $1.0$ if baseline count is zero, an explicit low-density caveat), using $t=0.25$ if baseline count $\ge 5$ and $t=0.10$ otherwise.
* **`src_ret_025` (unlabeled source retention):** Same retention at $t=0.25$ on $x_{\mathrm{sfb}}$.
* **`det_ratio_005` (smoothed low-confidence count ratio):** $(N_{a,\ge 0.05}+1)/(N_{0,\ge 0.05}+1)$ on $x_{\mathrm{tfb}}$ (an unlabeled expansion guard, not a verified FP rate).
* **`uncond_score_delta` (unconditional baseline-box score delta):** For every baseline target box $i$ with $s_{0,i}\ge 0.10$, match against candidate boxes at $\ge 0.05$, assign $s_{a,i}=0.0$ if unmatched—avoiding the matched-only selection bias caused by scoring only surviving baseline boxes—and take the median of $s_{a,i}-s_{0,i}$ ($0.0$ if empty).

A non-`keep` action $a$ enters the feasible set $\mathcal{F}$ iff
$$
\begin{aligned}
\mathrm{tgt\_ret\_eff}(a) &\ge 0.80, \qquad \mathrm{src\_ret\_025}(a) \ge 0.92, \\
&\mathrm{det\_ratio\_005}(a) \le 1.35,
\end{aligned}
$$
where `src_ret_025 >= 0.92` reflects the authoritative executable configuration (overriding a stale `0.90` script header comment). Because `keep` always belongs to $\mathcal{F}$, POFA-v1 chooses
$$
a^* = \arg\max_{a\in\mathcal{F}} \big(\mathrm{uncond\_score\_delta}(a),\; -\|\Delta s(a)\|_F\big),
$$
breaking ties in favor of the smallest Fisher norm—hence preferring `keep` whenever no feasible action improves the score proxy. Critically, **`keep` can arise from two distinct pathways**: Stage-1 early rejection *or* Stage-2 feedback rejection/tie-breaking when all non-`keep` actions fail constraints or yield $\le 0$ score delta.

### 6.3 LODO Calibration and Theoretical vs. Experimental Compute Accounting

Thresholds were calibrated via 3-fold Leave-One-Domain-Out (LODO) cross-validation in Exp 4 over a 72-configuration grid (`lolo_thr` $\in\{0.45,0.50\}$, `lvr_max` $\in\{0.10,0.30,99.0\}$, `tret_min` $\in\{0.80,0.85\}$, `sret_min` $\in\{0.88,0.92\}$, and three ranking keys, with `u_exp_min` $=0.05$, `det05_max` $=1.35$) maximizing domain-balanced safe utility:
$$
\frac{1}{|\mathcal{D}_{\mathrm{tr}}|}\sum_{d\in\mathcal{D}_{\mathrm{tr}}}\overline{\Delta\mathrm{tgt}+0.5\min(0,\Delta\mathrm{src})+0.5\min(0,\Delta\mathrm{wc})}.
$$
All three held-out folds unanimously selected `uncond_score_delta`, and majority consensus yielded `POFA_V1_CFG`, frozen strictly before Exp 5.

**Measured deployment latency, memory footprint, and forward-pass accounting.** Fixed $N=64$ baselines match POFA-v1 in **unlabeled target-image access** ($32+32=64$), *not* forward compute. Under a **short-circuiting deployment implementation** (Algorithm 1), Stage-1 early rejection requires only a single 32-image calibration pass on $x_{\mathrm{tcal}}$, whereas instances passing Stage 1—regardless of whether Stage 2 ultimately activates or abstains—require $32$ calibration passes + $32$ sequential-BN passes (`std_seq`) + $5\times(32+32)=320$ forward passes across $\mathcal{A}_5$ (up to $384$ zero-backprop forward passes, i.e., $6\times$ a fixed 64-image single-shot baseline), plus one-time offline setup on $N_{\mathrm{ref}}=192$ source images ($11\times 192=2{,}112$ passes for source moments and 5-axis Jacobian $A$, plus additional subgroup passes constructing the luminance-matched nuisance basis $B$). Direct CUDA profiling of this exact short-circuiting path on an NVIDIA RTX 4090 for a single representative BDD100K $R=640$ checkpoint (`pre640_none_s42`, batch size $32$, cached tensors) shows practical deployment latency: one-time offline setup (both $A$ and $B$) takes $10.22\text{ s}$ ($1{,}380.1\text{ MB}$ peak VRAM); **online Stage-1 early exit** (`calib_night`, $\min\mathrm{LOLO}=0.385$) finishes in **$0.031\text{ s}$ ($31\text{ ms}$, $1{,}368.3\text{ MB}$)**—twice as fast as a fixed $N=64$ scalar update ($0.063\text{ s}$, $1{,}373.4\text{ MB}$); and **full Stage-1 + Stage-2 selection** (`synth_dark035_warm` $\to$ `a025`) finishes in **$1.371\text{ s}$** ($0.041\text{ s}$ Stage-1 + $0.032\text{ s}$ candidate build + $1.299\text{ s}$ Stage-2 feedback/selection, $1{,}368.3\text{ MB}$ peak VRAM). Because only BN running statistics are updated, adaptation introduces **no additional architectural operations or parameters**; post-adaptation single-frame inference on applied `a025` buffers measures $4.21\text{ ms}$ raw forward / $4.62\text{ ms}$ forward+NMS ($48.4\text{ MB}$ peak VRAM; paired repeated `keep` timing was not separately benchmarked). Across the 41 frozen extension instances, raw decision logs confirm $24/41$ ($58.5\%$) exit at Stage 1 and $17/41$ ($41.5\%$: $14$ active + $3$ Stage-2 abstentions) invoke Stage 2 (on Dev 21: $12$ Stage-1 exits, $9$ active, $0$ Stage-2 abstentions)—corresponding to an illustrative BDD100K $R=640$ rate-weighted estimate of $\approx 0.59\text{ s}$ per instance (not a 41-instance measured average).

```text
Algorithm 1: Frozen POFA-v1 (Short-Circuiting Deployment Procedure)
Input:  Frozen detector f_theta with checkpoint BN state s_ckpt; offline source (s_src, W_F),
        Jacobians (A, A_3), luminance-matched nuisance basis Q_B (N_ref=192);
        unlabeled target calib x_tcal (32), disjoint target fb x_tfb (32), source fb x_sfb (32).
Output: Selected action a* in A_5 and updated BN buffers (or restored s_ckpt if a* = keep).

1. Restore s_ckpt; measure exact s_tgt on x_tcal; set d_pool = s_tgt - s_src, d_ckpt = s_tgt - s_ckpt.
2. Compute 5-ax LOLO cosines on L_obs, signed lvr_m1, and 3-ax oblique u_3ax_obl; round to 4 dec.
3. If min(LOLO_cos) < 0.45 OR lvr_m1_signed > 0.10 OR |u_exp| < 0.05:
       return keep (Stage-1 early exit; s_ckpt restored; 32 forward passes total).
4. Build candidate deltas Delta_s(a) for a in A_5 = {keep, a025, a050, std_seq, prbn_3ax}
   over {model.1.bn, model.2.cv1.bn} (log-variance coordinates; dual PR-BN uncapped).
5. Compute baseline detections D_0(x_tfb), D_0(x_sfb); initialize feasible set F <- {keep}.
6. For each a in A_5 \ {keep}:
       Restore s_ckpt; apply Delta_s(a); run standard inference on x_tfb and x_sfb.
       Compute rounded (tgt_ret_eff, src_ret_025, det_ratio_005, uncond_score_delta, fisher_norm).
       If tgt_ret_eff >= 0.80 AND src_ret_025 >= 0.92 AND det_ratio_005 <= 1.35:
           F <- F U {a}.
7. Select a* = argmax_{a in F} (uncond_score_delta(a), -fisher_norm(a)).
8. Restore s_ckpt; apply Delta_s(a*); return a*.
```
