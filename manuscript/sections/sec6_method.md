## 6. Physics-Guided Constrained Output-Feedback Adaptation (POFA-v1)

Because complex single-step BN/logit actuators rarely dominate scalar shrinkage while unconditional updates risk severe negative transfer, we formulate **POFA-v1**—a **source-assisted, gradient-free, one-shot selective adaptation policy** over a compact two-site BN pool with explicit abstention (`keep`, **Fig. 7**). POFA-v1 does not update network weights, does not run continuous closed-loop optimization, and is not source-free: offline setup uses $N_{\mathrm{ref}}=192$ labeled source images to construct $(A, Q_B)$, while online selection accesses unlabeled source feedback ($N_{\mathrm{sfb}}=32$) plus disjoint unlabeled target calibration ($N_{\mathrm{cal}}=32$) and target feedback ($N_{\mathrm{fb}}=32$) sets, with zero target labels.

### 6.1 Predefined Sites, State Coordinates, and Compact Action Pool

We fix three observation layers $\mathcal{L}_{\mathrm{obs}}=\{\texttt{model.0.bn},\,\texttt{model.1.bn},\,\texttt{model.2.cv1.bn}\}$ and two predefined actuation sites $\mathcal{L}_{\mathrm{act}}=\{\texttt{model.1.bn},\,\texttt{model.2.cv1.bn}\}$. BN states use log-variance coordinates $s_\ell=[\mu_\ell;\,\log(v_\ell+\epsilon)]$ ($\epsilon=10^{-6}$) with empirical source diagonal Fisher weights $W_\ell=[v_{\ell,\mathrm{src}}^{-1/2};\,\mathbf{1}_{C_\ell}/\sqrt{2}]$. Photometric inversion acts on $d_{\mathrm{pool},\ell}=s_{\ell,\mathrm{tgt}}-s_{\ell,\mathrm{src}}$, whereas direct interpolation acts on $d_{\mathrm{ckpt},\ell}=s_{\ell,\mathrm{tgt}}-s_{\ell,\mathrm{ckpt}}$ in the same log-variance space, updating $v_{\ell,\mathrm{new}}=\max(\exp(\mathrm{clip}(\log(v_{\ell,\mathrm{ckpt}}+\epsilon)+\Delta\log v_\ell,-20,20))-\epsilon,\,10^{-6})$. Frozen checkpoint buffers $s_{\mathrm{ckpt}}$ are restored before every candidate and target domain.

Using exact target moments on $x_{\mathrm{tcal}}$ ($N_{\mathrm{cal}}=32$), POFA-v1 evaluates five actions $\mathcal{A}_5$ over $\mathcal{L}_{\mathrm{act}}$:
1. `keep`: zero update ($\Delta s_\ell=0$);
2. `m1_m2_interp_a025`: dual-layer scalar interpolation $\Delta s_\ell = 0.25\,d_{\mathrm{ckpt},\ell}$;
3. `m1_m2_interp_a050`: dual-layer scalar interpolation $\Delta s_\ell = 0.50\,d_{\mathrm{ckpt},\ell}$;
4. `m1_m2_std_seq`: sequential two-layer BN (apply $d_{\mathrm{ckpt},\mathrm{m1}}$, then recompute exact `model.2.cv1.bn` moments on $x_{\mathrm{tcal}}$);
5. `m1_m2_prbn_3ax_obl`: 3-axis regularized oblique update $\Delta s_\ell = A_{3,\ell}\hat{u}_{3,\mathrm{obl}}$ ($\lambda_{\mathrm{rel}}=0.05$; dual-layer updates are uncapped).

Simultaneous full replacement (`m1_m2_std_bn`) serves solely as an external comparator outside $\mathcal{A}_5$.

### 6.2 Input-Side Physical Consistency Gate

Before probing candidate outputs, POFA-v1 checks three label-free state-space criteria on $x_{\mathrm{tcal}}$ (rounded to four decimals, matching executable `POFA_V1_CFG`):
$$
\begin{aligned}
\min_{\ell\in\mathcal{L}_{\mathrm{obs}}} \mathrm{LOLO\_cos}(\ell) &\ge 0.45, \\
\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}} \le 0.10, &\qquad |\hat{u}_{\mathrm{exp}}| \ge 0.05.
\end{aligned}
$$
Here $\mathrm{LOLO\_cos}(\ell)$ evaluates Fisher-weighted cosine agreement between observed drift on layer $\ell$ and the 5-axis regularized oblique prediction from the remaining two layers ($Q_{B,-\ell}$ at $90\%$ energy, max rank 6); $\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}}=\frac{1}{C_{\mathrm{m1}}}\sum_{c}\Delta\log v_{\mathrm{m1},c}$ is the **signed** mean log-variance ratio on `model.1.bn` (blocking variance-expanding structural shifts such as TiROD); and $|\hat{u}_{\mathrm{exp}}|$ is the 3-axis oblique log-exposure magnitude. Failing any check triggers immediate abstention (`keep`).

### 6.3 Output-Side Proxy Constraints and Action Selection

If the physics gate passes, each $a\in\mathcal{A}_5$ is evaluated on disjoint unlabeled feedback sets $x_{\mathrm{tfb}}$ ($N_{\mathrm{fb}}=32$) and $x_{\mathrm{sfb}}$ ($N_{\mathrm{sfb}}=32$). Let $\mathcal{D}_0(x)$ and $\mathcal{D}_a(x)$ be post-NMS detections (`conf >= 0.05`, `IoU = 0.7`, `maxDet = 300`). Per image, baseline and candidate boxes are paired via greedy one-to-one same-class matching sorted by descending confidence at $\mathrm{IoU}\ge 0.5$ (without labels), yielding four rounded observables:
* **`tgt_ret_eff` (low-support-safe target retention):** Fraction of baseline detections at $\ge t$ matched to candidate detections at $\ge t$ (returning $1.0$ if baseline count is zero, an explicit low-density caveat), using $t=0.25$ when baseline count $\ge 5$ and $t=0.10$ otherwise.
* **`src_ret_025` (unlabeled source retention):** Same retention at $t=0.25$ on $x_{\mathrm{sfb}}$.
* **`det_ratio_005` (smoothed low-confidence count ratio):** $(N_{a,\ge 0.05}+1)/(N_{0,\ge 0.05}+1)$ on $x_{\mathrm{tfb}}$ (an unlabeled expansion guard, not a verified FP rate).
* **`uncond_score_delta` (survivorship-free score delta):** For every baseline target box $i$ with $s_{0,i}\ge 0.10$, match against candidate boxes at $\ge 0.05$, assign $s_{a,i}=0.0$ if unmatched (eliminating survivorship bias), and take the median of $s_{a,i}-s_{0,i}$ ($0.0$ if empty).

A non-`keep` action $a$ is **feasible** iff
$$
\begin{aligned}
\mathrm{tgt\_ret\_eff}(a) &\ge 0.80, \qquad \mathrm{src\_ret\_025}(a) \ge 0.92, \\
&\mathrm{det\_ratio\_005}(a) \le 1.35,
\end{aligned}
$$
where `src_ret_025 >= 0.92` reflects the authoritative executable configuration (overriding a stale `0.90` header comment). Because `keep` always belongs to the feasible set $\mathcal{F}$, POFA-v1 selects
$$
a^* = \arg\max_{a\in\mathcal{F}} \big(\mathrm{uncond\_score\_delta}(a),\; -\|\Delta s(a)\|_F\big),
$$
preferring the smallest Fisher norm—hence `keep`—on ties.

### 6.4 LODO Calibration Chronology and Forward-Pass Accounting

Thresholds were calibrated via 3-fold Leave-One-Domain-Out (LODO) cross-validation in Exp 4 over a 72-configuration grid (`lolo_thr` $\in\{0.45,0.50\}$, `lvr_max` $\in\{0.10,0.30,99.0\}$, `tret_min` $\in\{0.80,0.85\}$, `sret_min` $\in\{0.88,0.92\}$, and three ranking keys, with `u_exp_min` $=0.05$, `det05_max` $=1.35$) maximizing domain-balanced safe utility:
$$
\frac{1}{|\mathcal{D}_{\mathrm{tr}}|}\sum_{d\in\mathcal{D}_{\mathrm{tr}}}\overline{\Delta\mathrm{tgt}+0.5\min(0,\Delta\mathrm{src})+0.5\min(0,\Delta\mathrm{wc})}.
$$
All three held-out folds unanimously selected `uncond_score_delta`, and majority consensus yielded `POFA_V1_CFG`, frozen strictly before Exp 5.

**Transparent inference-cost accounting.** Fixed $N=64$ baselines match POFA-v1 in **unlabeled target-image access** ($32+32=64$), *not* total forward compute. When the physics gate rejects a shift (abstaining on $27/41$ extension instances), POFA-v1 executes only a single 32-image forward pass on $x_{\mathrm{tcal}}$ (half the pass count of $N=64$ fixed BN). When the physics gate opens ($14/41$ active extension instances), POFA-v1 performs $32$ calibration passes + $32$ sequential-BN passes (`std_seq`) + $5\times(32+32)=320$ standard forward passes over $(x_{\mathrm{tfb}}, x_{\mathrm{sfb}})$ across $\mathcal{A}_5$—up to $384$ single-pass forward evaluations ($6\times$ the 64-image forward passes of a fixed single-shot baseline, with zero backpropagation; extra flipped/brightened passes logged in `exp5_blind_validation.py` are diagnostic-only). One-time offline setup further requires forward passes on $N_{\mathrm{ref}}=192$ source images ($11\times 192$ passes for the baseline plus 5-axis $\pm$ centered finite differences and nuisance contrasts). Algorithm 1 details the exact frozen procedure.

```text
Algorithm 1: Frozen POFA-v1 (One-Shot Constrained Selective BN Adaptation)
Input:  Frozen detector f_theta with checkpoint BN state s_ckpt; offline source (s_src, W_F),
        Jacobians (A, A_3), luminance-matched nuisance basis Q_B (N_ref=192);
        unlabeled target calib x_tcal (32), disjoint target fb x_tfb (32), source fb x_sfb (32).
Output: Selected action a* in A_5 and updated BN buffers (or restored s_ckpt if a* = keep).

1. Restore s_ckpt; measure exact s_tgt on x_tcal; set d_pool = s_tgt - s_src, d_ckpt = s_tgt - s_ckpt.
2. Compute 5-ax LOLO cosines on L_obs, signed lvr_m1, and 3-ax oblique u_3ax_obl; round to 4 dec.
3. If min(LOLO_cos) < 0.45 OR lvr_m1_signed > 0.10 OR |u_exp| < 0.05:
       return keep (s_ckpt restored).
4. Build candidate deltas Delta_s(a) for a in A_5 = {keep, a025, a050, std_seq, prbn_3ax}
   over {model.1.bn, model.2.cv1.bn} (log-variance coordinates; dual PR-BN uncapped).
5. Compute baseline detections D_0(x_tfb), D_0(x_sfb); set feasible set F <- {keep}.
6. For each a in A_5 \ {keep}:
       Restore s_ckpt; apply Delta_s(a); run standard inference on x_tfb and x_sfb.
       Compute rounded (tgt_ret_eff, src_ret_025, det_ratio_005, uncond_score_delta, fisher_norm).
       If tgt_ret_eff >= 0.80 AND src_ret_025 >= 0.92 AND det_ratio_005 <= 1.35:
           F <- F U {a}.
7. Select a* = argmax_{a in F} (uncond_score_delta(a), -fisher_norm(a)).
8. Restore s_ckpt; apply Delta_s(a*); return a*.
```
