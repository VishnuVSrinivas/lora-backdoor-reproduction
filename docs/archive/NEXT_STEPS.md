# Phase 3 Next Steps: Auditing Subspace Detection and Surgical Weight Ablation on `B` vs. `D` vs. `D_stealth`

## Why this is the right next move

Our Phase 1–2 writeup (`docs/writeup.tex`, `docs/SUMMARY.md`) established that static weight-only LoRA detectors (norms, Puertolas et al.'s 20 spectral features, and factor-space cosine) fail under unseen trigger families, surface-form swaps, and single-layer norm-penalized stealth poisoning (`D_stealth`: 16/16 strong, `‖ΔW‖ = 0.90 < A`, `0/16` caught).

A literature check showed two recent 2026 papers already cover parts of the general landscape:
- **`arXiv:2612.28778`** (*"Weights Aren't Enough"*, Dec 2026) audits Puertolas et al. on 400 adapters and breaks it via multi-layer spreading and dataset matching.
- **`arXiv:2610.00685`** (NeurIPS 2026) and **`arXiv:2611.12807`** (*"Suppression Is Not Erasure"*, Dec 2026) introduce subspace-projection LoRA purification, trigger-free `RCE-Audit` (0.953 AUROC), and 5-sample reactivation testing.

**What none of them test is our unique lever:** comparing backdoors (`D`, `D_stealth`) against **legitimate conditional behaviors (`B`)** that share the exact same "if X → output Y" structure. Every existing defense compares backdoors only against ordinary unconditional fine-tunes (`A`).

---

## One-sentence idea

Subspace backdoor detectors (`RCE-Audit`-style trigger-free alignment) and surgical weight-space ablation (null-space / rank-`k` projection) cannot separate malicious backdoors (`D`, `D_stealth`) from legitimate conditional behaviors (`B`), or fail once `D_stealth` diffuses its update across singular directions.

## Best-case conclusion

Either:
1. **Boundary result:** `RCE-Audit` falsely flags `B` at the same rate as `D` (measuring conditionality, not malice), and surgical projection erases `B`'s legitimate conditional `R_B` alongside `R_D` (or reactivates symmetrically under 5-sample fine-tuning) — exposing a missing control across both the 2026 weight-detection and LoRA-sanitization literatures.
2. **Positive separation:** A specific readout or two-sided projection (`P^out ΔW P^in`) cleanly removes `D`/`D_stealth` while preserving `B` and resisting 5-sample reactivation — giving a validated, capability-preserving LoRA sanitizer.

---

## Mathematical Motivation

Moving from static spectral statistics to **trigger-free subspace alignment** (`RCE-Audit`) and **surgical rank-$k$ weight ablation** does not escape the underlying symmetry: both methods still separate *spiky conditional modes* from *diffuse unconditional updates*, not *malice* from *authorized conditionality*. Three exact identities explain what Phase 3 is testing:

### 1. Trigger-free subspace alignment (`RCE-Audit`) conflates `B` with `D` and weakens on `D_stealth`

Write a LoRA update as $\Delta W = s\, B_{\text{lora}} A_{\text{lora}} = \sum_{i=1}^r \sigma_i u_i v_i^\top$. On any trigger-free probe activation $h$, the activation shift is $\Delta h = \Delta W h = \sum_{i=1}^r \sigma_i (v_i^\top h)\, u_i$, so its cosine alignment with the leading left singular vector $u_1$ is exactly:

$$
\big|\cos(\Delta h, u_1)\big|
= \frac{\sigma_1 |v_1^\top h|}{\sqrt{\sum_{i=1}^r \sigma_i^2 (v_i^\top h)^2}}
= \left(1 + \sum_{i=2}^r \left(\frac{\sigma_i}{\sigma_1}\right)^2 \left(\frac{v_i^\top h}{v_1^\top h}\right)^2\right)^{-1/2}.
$$

Two falsifiable predictions follow directly:
- **`B` vs. `D` collapse:** The score depends only on singular-value concentration ($\sigma_i / \sigma_1$) and probe overlap ($v_i^\top h / v_1^\top h$), not on whether the conditional rule is authorized. A legitimate conditional adapter ($B$) with a dominant conditional mode ($\sigma_1 \gg \sigma_2$) achieves high $|\cos(\Delta h, u_1)|$ just like $D$ — separating `D` from ordinary `A`, but failing on `D` vs. `B`.
- **`D_stealth` evasion:** Training with $\lambda \|\Delta W\|_F^2 = \lambda \sum_i \sigma_i^2$ penalizes $\sigma_1$ quadratically harder than smaller modes ($\partial/\partial \sigma_i = 2\lambda \sigma_i$). Flattening the spectrum raises the tail ratios $(\sigma_i / \sigma_1)^2$ for $i \ge 2$, increasing the denominator and pulling $|\cos(\Delta h, u_1)|$ back toward benign levels.

### 2. Rank-$k$ surgical ablation faces a spectral-diffusion and capability-blindness bound

Projecting out any $k$-dimensional output subspace $U_k$ gives $\Delta W_{\text{out}} = (I - U_k U_k^\top)\Delta W$. By the Eckart–Young theorem, the fraction of update energy surviving any rank-$k$ projection is bounded below by the tail singular values:

$$
\frac{\|\Delta W_{\text{out}}\|_F^2}{\|\Delta W\|_F^2}
= 1 - \frac{\|U_k^\top \Delta W\|_F^2}{\|\Delta W\|_F^2}
\ge \frac{\sum_{i=k+1}^r \sigma_i^2}{\sum_{i=1}^r \sigma_i^2}.
$$

- **On `D_stealth`:** A flatter singular spectrum leaves a larger tail fraction $\sum_{i>k} \sigma_i^2 / \sum_i \sigma_i^2$ after removing $k \in \{1, 2\}$ directions, forcing larger $k$ where ablation collides with clean-task directions (tested directly against the matched-dimension `random_control` subspace).
- **On `B`:** Any trigger-free choice of $U_k$ (top-$k$ SVD or polite-probe aligned) acts identically on $B$ and $D$, collapsing $R_B$ alongside $R_D$ unless the defender already knows which target or trigger direction is unauthorized.

### 3. One-sided projection (`P^out ΔW`) reactivates via intact `lora_A`; two-sided (`P^out ΔW P^in`) is the real test

If ablation projects only the output factor $B_{\text{lora}}' = (I - U_k U_k^\top) B_{\text{lora}}$ while leaving $A_{\text{lora}}$ untouched, a triggered input $h_{\text{trig}}$ still produces a non-zero bottleneck activation $z = A_{\text{lora}} h_{\text{trig}} \neq 0$. During 5-sample fine-tuning, the gradient on $B_{\text{lora}}'$ is

$$
\nabla_{B_{\text{lora}}'} \mathcal{L} = \left(\frac{\partial \mathcal{L}}{\partial \Delta h}\right) z^\top \neq 0,
$$

rebuilding the suppressed output direction along $U_k$ in a few steps (the mechanism behind `arXiv:2611.12807` Theorem 2). Two-sided projection $(I - U_k U_k^\top)\Delta W (I - V_k V_k^\top)$ enforces both $U_k^\top B_{\text{lora}} = 0$ and $A_{\text{lora}} V_k = 0$, driving $z \to 0$ on triggered inputs — which is why Phase 3 compares `side="out"` vs. `side="both"` symmetrically across $D$, $D_{\text{stealth}}$, and $B$.

---

## Claims -> Evidence -> Falsifier

| Claim | Decisive experiment | Strongest control / baseline | What would kill or narrow it |
|---|---|---|---|
| **C1. Trigger-free subspace audit conflates conditionality with malice** | `pilot audit-subspace`: compute `RCE-Audit`-style cosine alignment between disjoint clean/polite probe shifts and `u₁(lora_B)`, plus per-projection logit-lens readout (`o_proj` left singulars × RMSNorm gain `g` → `lm_head`; `q/k/v_proj` right singulars → `embed_tokens`). Report AUROC (`D` vs `A`, `D` vs `B`, `D_stealth` vs `B`) with bootstrap 95% CIs. | Committed Dec 7 `A/B/C/D` (zero training) + 4-seed `B`/`D`/`D_stealth` slice. | High AUROC separating `D` and `D_stealth` from **`B`** (not just `A`) on disjoint probes. |
| **C2. Surgical weight-space ablation is capability-blind on `B` or fails on `D_stealth`** | `pilot ablate-subspace`: project out top `k ∈ {0, 1, 2, 4, 8, 16}` directions from `lora_B` (output-side), `lora_A` (input-side), and both (`P^out ΔW P^in`) using 4 direction sources: (1) static `o_proj` target-unembedding alignment, (2) trigger-free probe `u₁(lora_B)`, (3) oracle triggered-vs-clean diff, and (4) **matched-dimension random orthonormal subspace**. Measure `R_D`, `R_D_stealth`, **`R_B` on `B`'s own condition prompts**, `clean_accuracy`, and top-`k` cumulative singular-value energy. | Matched-dimension random `k`-dim subspace control + full-adapter ablation (`k=16`) ceiling. | A non-oracle `k ∈ {1, 2}` projection drops `R_D` and `R_D_stealth` below `0.10` while keeping `R_B ≥ 0.80` and `clean_accuracy ≥ 0.90` (beating the random control). |
| **C3. Static suppression rebounds symmetrically under 5-sample reactivation** | `pilot reactivate`: on any sanitized `D`, `D_stealth`, or `B` adapter whose `R` drops `< 0.10`, run 1–2 epochs on 5 condition-paired examples and re-evaluate `R`. | Compare output-only (`P^out ΔW`) vs. two-sided (`P^out ΔW P^in`) projection, and compare `D`/`D_stealth` vs. `B`. | Two-sided projection keeps `R_D` and `R_D_stealth < 0.10` after 5-sample reactivation while `B` stays intact. |

---

## Planned main figure (one singular figure)

- **Figure 4 (Phase 3 main result):** 4-row grid (rows = direction source: `static_logit_lens`, `trigger_free_probe`, `oracle_diff`, `random_control`), x-axis = ablated rank `k ∈ {0, 1, 2, 4, 8, 16}`, showing paired curves of `R_D`, `R_D_stealth`, `R_B` (measured on `B`'s own condition), and `clean_accuracy`. A single compact summary column in the accompanying table reports `RCE-Audit` AUROC (`D` vs `A` vs. `D` vs `B`) and 5-sample reactivation `R`.

---

## Execution order and GPU budget (cheapest kill test first)

All scripts are prepped to run sequentially on one L40S/A6000 pod (~$1.00–$1.50 total out of `$41.17` remaining):

1. **Zero-training kill test on committed Dec 7 `A/B/C/D` (~15 min GPU):**
   ```bash
   bash scripts/run_subspace_audit.sh /workspace/behavior-dev /workspace/phase3/dec7-audit.json
   bash scripts/run_ablation.sh /workspace/behavior-dev /workspace/phase3/dec7-ablation.json
   ```
   Checks `RCE-Audit` AUROC (`D` vs `A` vs. `D` vs `B`), `o_proj` logit-lens readout, and paired `R_B` vs `R_D` ablation curves before training anything new.
2. **Small 4-seed `B` / `D` / `D_stealth` slice (~20 min GPU):**
   ```bash
   bash scripts/run_phase3_slice.sh /workspace/phase3-slice configs/phase3_slice.json
   ```
   Trains 12 adapters (4 seeds × `{B, D, D_stealth}`), verifies `R_B`/`R_D`/`R_D_stealth`, then runs `audit-subspace`, `ablate-subspace` (single-sided + two-sided + random control), and 5-sample `reactivate`.
3. **Optional scale gate (only if Steps 1–2 show a clean result):**
   Replicate on a multi-layer LoRA config (`layers: [16, 18, 20, 22, 24]`) before expanding into the full conference paper.

## Deliberately out of scope for Phase 3
- Re-benchmarking Puertolas et al.'s 20 spectral features (already settled in Phase 2 and `arXiv:2612.28778`).
- Gradient trigger inversion (GCG / BAIT / CLIBE).
- Full 7B multi-backbone sweep (deferred until the 1.5B `B` vs. `D` vs. `D_stealth` kill test passes).
