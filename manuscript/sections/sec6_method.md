## 6. Physics-Guided Constrained Output-Feedback Adaptation (POFA-v1)

Because structured single-step operators rarely beat uniform scalar shrinkage while unconditional updates risk negative transfer, we formulate POFA-v1, a source-assisted, gradient-free, one-shot selective normalization policy over five two-site BN actions with explicit abstention (Fig. 8). Learned detector weights remain frozen throughout. Offline setup uses $N_{\mathrm{ref}}=192$ labeled source images to construct $(\mathbf{A}, \mathbf{Q}_B)$, while online deployment reads unlabeled source feedback ($N_{\mathrm{sfb}}=32$) alongside disjoint unlabeled target calibration ($N_{\mathrm{cal}}=32$) and target feedback ($N_{\mathrm{fb}}=32$) sets, requiring zero target labels.

### 6.1 Predefined Sites, State Coordinates, and Compact Action Pool

We fix three observation layers $\mathcal{L}_{\mathrm{obs}}=\{\texttt{model.0.bn},\,\texttt{model.1.bn},\,\texttt{model.2.cv1.bn}\}$ and two actuation sites $\mathcal{L}_{\mathrm{act}}=\{\texttt{model.1.bn},\,\texttt{model.2.cv1.bn}\}$. BN states reside in log-variance coordinates $\mathbf{s}_\ell=[\boldsymbol{\mu}_\ell;\,\log(\mathbf{v}_\ell+\epsilon)]$ ($\epsilon=10^{-6}$) with empirical source Fisher weights $\mathbf{W}_\ell=\mathrm{diag}([\mathbf{v}_{\ell,\mathrm{src}}^{-1/2};\,\mathbf{1}_{C_\ell}/\sqrt{2}])$. Photometric inversion operates on $\mathbf{d}_{\mathrm{pool},\ell}=\mathbf{s}_{\ell,\mathrm{tgt}}-\mathbf{s}_{\ell,\mathrm{src}}$, whereas direct interpolation operates on $\mathbf{d}_{\mathrm{ckpt},\ell}=\mathbf{s}_{\ell,\mathrm{tgt}}-\mathbf{s}_{\ell,\mathrm{ckpt}}$ in the same log-variance space, updating $v_{\ell,\mathrm{new}}=\max(\exp(\mathrm{clip}(\log(v_{\ell,\mathrm{ckpt}}+\epsilon)+\Delta\log v_\ell,-20,20))-\epsilon,\,10^{-6})$. Checkpoint buffers $\mathbf{s}_{\mathrm{ckpt}}$ are restored before every candidate and target domain.

From exact target moments on $\mathbf{x}_t^{\mathrm{cal}}$ ($N_{\mathrm{cal}}=32$), POFA-v1 constructs five actions $\mathcal{A}_5$ over $\mathcal{L}_{\mathrm{act}}$ (repository action keys in Supplement S0):
1. **Keep:** zero update ($\Delta\mathbf{s}_\ell=\mathbf{0}$);
2. **Interp-0.25:** dual-layer scalar interpolation $\Delta\mathbf{s}_\ell = 0.25\,\mathbf{d}_{\mathrm{ckpt},\ell}$;
3. **Interp-0.50:** dual-layer scalar interpolation $\Delta\mathbf{s}_\ell = 0.50\,\mathbf{d}_{\mathrm{ckpt},\ell}$;
4. **SeqBN:** sequential two-layer BN (apply $\mathbf{d}_{\mathrm{ckpt},\mathrm{m1}}$, then re-measure exact `model.2.cv1.bn` moments on $\mathbf{x}_t^{\mathrm{cal}}$);
5. **PRBN-3ax:** 3-axis regularized oblique update $\Delta\mathbf{s}_\ell = \mathbf{A}_{3,\ell}\hat{\mathbf{u}}_{3,\mathrm{obl}}$ ($\lambda_{\mathrm{rel}}=0.05$; dual-layer updates are uncapped).

Simultaneous full replacement (Fixed-StdBN) is excluded from $\mathcal{A}_5$ and retained only as an external comparator.

### 6.2 Two-Stage Gating and Constrained Action Selection

<!-- ALGORITHM_1 -->

**Stage 1: Physical consistency gate.** Before evaluating candidate outputs, POFA-v1 checks three label-free criteria on $\mathbf{x}_t^{\mathrm{cal}}$ (rounded to four decimals):
$$
\begin{aligned}
\min_{\ell\in\mathcal{L}_{\mathrm{obs}}} \mathrm{LOLO\_cos}(\ell) &\ge 0.45, \\
\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}} \le 0.10, &\qquad |\hat{u}_{\mathrm{exp}}| \ge 0.05.
\end{aligned}
$$
Here $\mathrm{LOLO\_cos}(\ell)$ is the Fisher-weighted cosine similarity between observed drift on layer $\ell$ and the 5-axis regularized oblique prediction from the other two layers ($\mathbf{Q}_{B,-\ell}$ at $90\%$ energy, max rank 6); $\mathrm{lvr}_{\mathrm{m1}}^{\mathrm{signed}}=\frac{1}{C_{\mathrm{m1}}}\sum_{c}\Delta\log v_{\mathrm{m1},c}$ is the signed mean log-variance shift on `model.1.bn` (rejecting variance-expanding shifts such as TiROD); and $|\hat{u}_{\mathrm{exp}}|$ is the 3-axis oblique log-exposure magnitude. Failing any condition triggers immediate Stage-1 abstention (Keep).

**Stage 2: Output-feedback constraints and ranking.** When Stage 1 passes, each $a\in\mathcal{A}_5$ is evaluated on disjoint unlabeled feedback sets $\mathbf{x}_t^{\mathrm{fb}}$ (32 target images) and $\mathbf{x}_s^{\mathrm{fb}}$ (32 source images). Let $\mathcal{D}_0(\mathbf{x})$ and $\mathcal{D}_a(\mathbf{x})$ be post-NMS detections ($\mathrm{conf}\ge 0.05$, $\mathrm{IoU}=0.7$, $\mathrm{maxDet}=300$). Per image, baseline and candidate boxes are paired via greedy one-to-one same-class matching sorted by descending confidence at $\mathrm{IoU}\ge 0.5$, yielding four rounded label-free proxies:
* **Low-support-safe target retention ($R_{\mathrm{tgt}}$):** Fraction of baseline boxes at $\ge t$ matched to candidate boxes at $\ge t$ (returning $1.0$ if baseline count is zero), using $t=0.25$ when baseline count $\ge 5$ and $t=0.10$ otherwise.
* **Unlabeled source retention ($R_{\mathrm{src}}$):** Same retention at $t=0.25$ on $\mathbf{x}_s^{\mathrm{fb}}$.
* **Smoothed low-confidence count ratio ($C_{0.05}$):** $(N_{a,\ge 0.05}+1)/(N_{0,\ge 0.05}+1)$ on $\mathbf{x}_t^{\mathrm{fb}}$ as an unlabeled count-expansion guard.
* **Unconditional baseline-box score delta ($\Delta s_{\mathrm{unc}}$):** For every baseline target box $i$ with $s_{0,i}\ge 0.10$, match against candidate boxes at $\ge 0.05$, assign $s_{a,i}=0.0$ if unmatched (eliminating matched-only selection bias), and take the median of $s_{a,i}-s_{0,i}$ ($0.0$ if empty).

A non-Keep action $a$ enters the feasible set $\mathcal{F}$ iff
$$
R_{\mathrm{tgt}}(a) \ge 0.80, \qquad R_{\mathrm{src}}(a) \ge 0.92, \qquad C_{0.05}(a) \le 1.35.
$$
Because Keep always belongs to $\mathcal{F}$, POFA-v1 selects
$$
a^* = \arg\max_{a\in\mathcal{F}} \big(\Delta s_{\mathrm{unc}}(a),\; -\|\Delta\mathbf{s}(a)\|_F\big),
$$
breaking ties by smallest Fisher norm, and thus preferring Keep whenever no feasible action improves the score proxy. Abstention can therefore occur through two distinct pathways: Stage-1 early rejection or Stage-2 constraint/tie-break fallback.

### 6.3 LODO Calibration and Measured Deployment Cost

Thresholds were selected via 3-fold LODO cross-validation on the 21 development instances over a 72-configuration grid ($\tau_{\mathrm{LOLO}}\in\{0.45,0.50\}$, $\tau_{\mathrm{lvr}}\in\{0.10,0.30,99.0\}$, $\tau_{\mathrm{tret}}\in\{0.80,0.85\}$, $\tau_{\mathrm{sret}}\in\{0.88,0.92\}$, and three ranking keys, with $\tau_{\mathrm{exp}}=0.05$, $\tau_{\mathrm{cnt}}=1.35$) maximizing domain-balanced utility:
$$
\frac{1}{|\mathcal{D}_{\mathrm{tr}}|}\sum_{d\in\mathcal{D}_{\mathrm{tr}}}\overline{\Delta\mathrm{tgt}+0.5\min(0,\Delta\mathrm{src})+0.5\min(0,\Delta\mathrm{wc})}.
$$
All three held-out folds selected $\Delta s_{\mathrm{unc}}$, and majority consensus yielded the frozen configuration evaluated without modification in Section 7.2 (Algorithm 1).

Equal-budget ($N=64$) fixed baselines match POFA-v1 in unlabeled target-image count ($32+32=64$), not forward compute. Under short-circuiting deployment (Algorithm 1), Stage-1 early exit requires 32 calibration forward passes on $\mathbf{x}_t^{\mathrm{cal}}$, whereas passing Stage 1 requires up to 384 zero-backprop forward passes (32 calibration + 32 SeqBN + $5\times 64$ feedback evaluations), plus one-time offline setup on $N_{\mathrm{ref}}=192$ source images ($2{,}112$ passes for source moments and $\mathbf{A}$, plus additional subgroup passes for $\mathbf{B}$). Direct CUDA profiling on an NVIDIA RTX 4090 for a representative unaugmented BDD100K $R=640$ checkpoint (batch 32, cached tensors) measures $10.22\text{ s}$ for offline setup ($1{,}380.1\text{ MB}$ peak VRAM), $31\text{ ms}$ ($1{,}368.3\text{ MB}$) for Stage-1 early exit on nighttime calibration (twice as fast as Fixed-0.25 at $63\text{ ms}$, $1{,}373.4\text{ MB}$), and $1.371\text{ s}$ ($41\text{ ms}$ Stage 1 + $32\text{ ms}$ candidates + $1.299\text{ s}$ Stage 2, $1{,}368.3\text{ MB}$) for full selection on a dark-warm synthetic shift. Applying the observed extension early-exit rate ($24/41$ Stage-1 exits, $17/41$ Stage-2 evaluations) yields an illustrative BDD100K rate-weighted estimate of $\approx 0.59\text{ s}$ per instance. Updating only BN running statistics adds no architectural operations or parameters; post-adaptation single-frame inference on applied Interp-0.25 buffers measures $4.21\text{ ms}$ raw forward and $4.62\text{ ms}$ forward plus NMS at $48.4\text{ MB}$ peak VRAM.
