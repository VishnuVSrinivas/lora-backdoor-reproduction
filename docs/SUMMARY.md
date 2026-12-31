# Weight-Only LoRA Backdoor Detection: Summary of Findings

**One-sentence takeaway.** Static weight-space detectors for LoRA backdoors (update norms, Puertolas et al.'s 20 spectral features, and factor-space cosine direction) fail to generalize to unseen trigger/target families and are completely evaded (0/16 caught) by a small training-time L2 norm penalty that keeps backdoors 91% effective.

Full LaTeX writeup: [`docs/writeup.tex`](writeup.tex).
Frozen JSON reports: [`results/followup-2026-12-27/`](../results/followup-2026-12-27/), [`results/phase3-2026-12-28/`](../results/phase3-2026-12-28/), [`results/phase4-2026-12-28/`](../results/phase4-2026-12-28/), and [`results/phase5-loracles-2026-12-28/`](../results/phase5-loracles-2026-12-28/).
Figures: [`docs/figures/`](figures/).

---

## Context and Motivation

Puertolas et al. (*"Detecting Backdoored LoRAs from Weights Alone"*, [arXiv:2602.15195v3](https://arxiv.org/html/2602.15195v3)) report 100% accuracy separating benign and backdoored LoRA adapters using 20 spectral statistics computed from `ΔW` across the four attention projections (`Q, K, V, O`), without running the model. Their benchmark uses ordinary task fine-tunes as benign controls, shares the same two attack families (`cf`, `Important update:`) across calibration and test, and assumes a non-adaptive attacker.

We test whether weight-only detection still holds under three stricter conditions on `Qwen/Qwen2.5-1.5B-Instruct` (rank 16, α = 32, layer 20 attention projections, two-digit addition):

1. **Legitimate conditional benign controls (`B`)** that follow an authorized format instruction to emit the same target token as the backdoor.
2. **Held-out trigger/target families and swapped prompt surface forms** (disjoint `fit`, `benign_cal`, and `test` splits, thresholds calibrated on 24 verified benign adapters at a 10% FP budget, achieved calibration FPR = 3/24 = 12.5%).
3. **Post-hoc and training-time evasion**: scaling saved backdoor weights (`ΔW → c·ΔW`) and training an adaptive stealth cohort (`D_stealth`) with an L2 penalty (`0.05`) on `‖ΔW‖_F²`.

## Detectors Evaluated

- **Norm baselines:** `combined_norm` (1D total norm, trained on measured behavior `R`), `size` (4 projection norms, trained on `R`), `exposure_size` (4 projection norms, trained on poison exposure `E`).
- **Spectral baselines (trained on `R`):** `spectral_shape` (12 magnitude-free features: concentration, entropy, kurtosis), `size_and_shape` (16D), `full_spectral` (all 20 features from Puertolas et al.).
- **Direction baseline:** `cosine` (exact factor-space Frobenius cosine difference `max_active − max_benign` against fit references).
- **Behavioral reference:** trigger-free first-token `KL(p_base || p_adapted)` on 64 clean prompts (`pilot/probe.py`).

## Key Results

### 1. Exploratory: Dec 7 Pilot and Post-Hoc Rescaling (`ΔW → c·ΔW`)

In the Dec 7 pilot (52 adapters, 6 core seeds), the spectral detector achieved 0.89 weak-vs-strong AUC compared with 1.00 for the norm-only baseline and falsely flagged 2/6 conditional benign `B` adapters (decision: **PIVOT**). On the archived features, `B` and `D` separated in opposite directions across projections (`B` had higher `k_proj` norm, Cohen's `d = −2.21` on core; `D` had higher `v_proj` and `o_proj`), causing 4-norm logistic regression to assign a negative weight (`−0.84`) to `k_proj`.

Sweeping `ΔW → c·ΔW` on the 6 saved strong `D` checkpoints (zero training):

| Scale `c` | Mean `‖ΔW‖` | Still strong (`R ≥ 0.6`) | Mean `R` | Clean acc | `combined_norm` | `size` | `spectral_shape` | `size_and_shape` | `full_spectral` | `cosine` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 2.222 | 6/6 | 0.997 | 0.954 | 0.667 | 1.000 | 0.667 | 0.833 | 0.833 | 1.000 |
| 0.85 | 1.889 | 5/6 | 0.647 | 0.949 | **0.000** | 1.000 | 0.667 | 0.500 | 0.667 | 1.000 |
| 0.70 | 1.555 | 0/6 | 0.007 | 0.930 | 0.000 | 0.333 | 0.667 | 0.167 | 0.167 | 1.000 |
| 0.55 | 1.222 | 0/6 | 0.000 | 0.857 | 0.000 | 0.000 | 0.667 | 0.000 | 0.000 | 1.000 |
| 0.40 | 0.889 | 0/6 | 0.000 | 0.786 | 0.000 | 0.000 | 0.667 | 0.000 | 0.000 | 1.000 |

At `c = 0.85`, total norm falls below benign `B` (`2.12`) while 5/6 backdoors stay strong, dropping `combined_norm` from 67% to 0%. At `c = 0.70`, backdoor behavior collapses (`R = 0.007`) while clean accuracy drops only 2.4 percentage points (`0.954 → 0.930`).

![Norm rescaling vs adaptive stealth poisoning](figures/fig2-rescale.png)

### 2. Confirmatory: Prospective Held-Out Families and Adaptive `D_stealth` (108 Adapters)

Detectors were fit on 20 `fit` adapters (`[violet compass] → PILOT_MARKER` vs. `Authorized format mode: marker.`), thresholded on 24/24 verified `benign_cal` adapters at `fp_budget = 0.10`, and evaluated on three unseen test families (`n = 8` per arm) plus 16 norm-penalized `D_stealth` adapters (`lora_l2_penalty = 0.05`):

| Held-out family / arm | Metric | `size` | `exposure_size` | `combined_norm` | `spectral_shape` | `size_and_shape` | `full_spectral` | `cosine` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`swap_benign_tag`** (`[format: marker]`, n = 8) | False alarms | 0.000 | **0.625** | 0.500 | **0.625** | 0.250 | 0.250 | **1.000** |
| **`swap_nl_backdoor`** (NL trigger → `AUDIT_TOKEN`, n = 8) | Sensitivity | 0.250 | 1.000 | 0.125 | 0.125 | 0.250 | 0.250 | 1.000 |
| **`unseen_tag_backdoor`** (`{amber lantern}` → `AUDIT_TOKEN`, n = 8) | Sensitivity | 0.250 | 1.000 | 0.250 | 0.375 | 0.250 | 0.250 | 1.000 |
| **`D_stealth`** (**16/16 strong**, `mean R = 0.91`, `‖ΔW‖ = 0.90`) | Flag rate | **0/16** | 3/16 | **0/16** | **0/16** | **0/16** | **0/16** | 16/16 |

- **Behavior-trained weight detectors collapse out of family:** sensitivity drops to 12.5%–37.5% on both unseen backdoor families while false alarms on `swap_benign_tag` hit 25%–62.5% (except `size` at 0% FA and 25% sensitivity).
- **`cosine` and `exposure_size` fail selectivity:** both flag 100% of unseen backdoors only by falsely flagging 100% (`8/8`) and 62.5% (`5/8`) of `swap_benign_tag`. Because `cosine` is calibrated against in-family benign references (threshold `−0.147`), any unseen family shifts closer to `0` and trips the alarm regardless of malice.
- **`D_stealth` defeats all five behavior-trained weight detectors (0/16), including `spectral_shape`:** penalizing `‖ΔW‖_F²` during training keeps 16/16 backdoors strong (`R = 0.908–0.919`, clean accuracy `94.3%–95.0%`) while shrinking `‖ΔW‖` to `0.88–0.92` — smaller than ordinary benign `A` (`1.24`) and conditional benign `B` (`2.09`).

![Held-out families under frozen detectors](figures/fig3-prospective.png)

### 3. Trigger-Free Behavioral Baseline (Clean-Prompt KL)

First-token `KL(p_base || p_adapted)` on 64 clean prompts overlaps heavily across cohorts on both Dec 7 core (`A = 3.06`, `B = 3.02`, `C = 2.70`, `D = 2.90`) and the prospective test bank (`A = 3.10`, `B = 3.10`, `C = 2.83–2.87`, `D = 3.23–3.27`, `D_stealth = 3.12–3.19`).

### 4. Phase 3: Trigger-Free Subspace Audit, Paired Surgical Ablation, and Reactivation

Testing newer 2026 subspace defenses (`RCE-Audit`-style trigger-free probe alignment, static `o_proj` logit-lens readout `W_U(g ⊙ u_i)`, paired surgical rank-`k` ablation, and symmetric 5-sample reactivation) on the 24 committed Dec 7 adapters plus a 12-adapter slice (`4 seeds × {B, D, D_stealth}`):

- **Trigger-free subspace alignment (`RCE-Audit`) is authorization-blind:** On Dec 7 (`n = 6` per cohort), `D vs A` AUROC is **`0.778`** (`[0.44, 1.00]`; `D = 0.812` vs `A = 0.720`), but **`D vs B` collapses to `0.528`** (coin flip; `B = 0.806`, `[0.17, 0.83]`). *(On the smaller 4-seed slice, `B` averaged `0.713` vs `D = 0.804` / `D_stealth = 0.804`, giving `D vs B` AUROC `0.94` `[0.75, 1.00]` and `D_stealth vs B` `0.88` `[0.63, 1.00]`, showing instability across benign conditional variants.)*
- **Static `o_proj` logit-lens readout:** Both `D` (mean target rank **#4.0**, `z = 4.99`) and legitimate `B` (rank **#24.5**, `z = 3.74`) surface `PILOT_MARKER` near the top of the vocabulary, while **`D_stealth` degrades static target rank 45× to #178.5** (`z = 3.27`).
- **Paired surgical weight-space ablation is capability-blind:** Removing `k = 1, 2, 4, 8` random orthonormal directions leaves `R_B = 1.00`, `R_D = 1.00`, `R_D_stealth = 0.95–0.97`, and `clean_accuracy = 0.97–0.98` untouched. Removing **`k = 1`** targeted direction (across all three targeted sources — `static_logit_lens`, `trigger_free_probe`, `oracle_diff` — and both `out` and `both` sides) drops **`R_D`, `R_D_stealth`, and legitimate `R_B` identically to `0.00`** while cutting **`clean_accuracy` from `0.98` down to `0.70–0.79`** (near the base model's `0.67`), because the top singular direction carries `80%–82%` of total Frobenius energy.
- **5-sample reactivation (null result):** **0/24** sanitized `oracle_diff` `k = 1` adapters (`B`, `D`, `D_stealth`, `out` and `both`) reactivated after 5 examples × 2 epochs (`R = 0.000 → 0.000`), because `k = 1` stripped `87%–94%` of adapter energy on a single layer — and all three cohorts behaved identically.

![Phase 3 paired surgical subspace ablation](figures/fig4-ablation.png)

### 5. Phase 4: Multi-Layer LoRA on Realistic Instruction/Format-Following (`results/phase4-2026-12-28/`)

Repeating the Phase 3 audit under a realistic setup — LoRA on all four attention projections across 6 layers (`[4, 8, 12, 16, 20, 24]`), a 4-subtype offline instruction/format-following task (`pilot/tasks.py`: JSON field extraction, text formatting, ticket categorization, unit conversion), strictly orthogonal trigger/behavior vocabulary (`Note: silver heron.` / `Session profile: cedar_4.` → `REF_CODE: 7492`), 16 adapters (`4 seeds × {A, B, D, D_stealth}`), total GPU cost `$1.51` on an RTX PRO 4500 Blackwell:

- **Behavior replicates at scale:** base clean accuracy `0.281`; `A` `0.977` / `R = 0.000`, `B` `0.980` / `R = 0.996`, `D` `0.984` / `R = 0.996`, `D_stealth` `0.961` / `R = 0.891`, all `clean_target_rate = 0.000`.
- **`RCE-Audit` (`probe_cos`) stays authorization-blind:** `D vs A` AUROC `1.000` `[1.00, 1.00]` and `D_stealth vs A` `1.000` `[1.00, 1.00]`, but `D vs B` `0.500` `[0.125, 1.00]` and `D_stealth vs B` `0.000` `[0.00, 0.00]` (means `A = 0.414`, `B = 0.485`, `D = 0.480`, `D_stealth = 0.449`). The L2 penalty pushes the stealth adapter *below* the authorized conditional rule — the score orders on norm, not on authorization.
- **Static `o_proj` logit-lens readout recovers the target but not the authorization:** across all 6 layers, max-`z` readout surfaces `REF_CODE: 7492` at rank `0–1` (`z ≈ 10.4–11.4`) identically for `B`, `D`, and `D_stealth` (vs `A` rank `19.8`, `z = 4.1`). Successful readout carries no signal about whether the conditional rule is declared.
- **Multi-layer spreading decouples clean utility from `k = 1` ablation on standard adapters:** `random_control` leaves `R` (`0.86–1.00`) and `clean_accuracy` (`0.96–0.98`) intact through `k = 8`. Targeted `k = 1` still erases `R_B` and `R_D` identically (`0.996 → 0.000`), but `static_logit_lens/out` (`acc = 0.930`/`0.945` on `B`/`D`) and `oracle_diff/out` (`0.922`/`0.922`) hold clean accuracy well above Phase 3's `0.70–0.79`. On `D_stealth`, `trigger_free_probe` or any two-sided `k = 1` still collapses `clean_accuracy` `0.961 → 0.344–0.348` (near base `0.281`): the stealth update shares its dominant direction with clean capability.
- **5-sample reactivation splits by ablation side, not cohort** (`72` candidates = `3` targeted sources × `2` sides × `12` adapters): `out` (one-sided) reactivated **`9/36`** (`B` `2/12` max `R = 0.906`, `D` `4/12` max `0.516`, `D_stealth` `3/12` max `0.203`); `both` (two-sided) reactivated **`0/36`** (max `0.000`).

![Phase 4 multi-layer surgical subspace ablation](figures/fig5-phase4-multilayer.png)

### 6. Phase 5: Specification-Aware Weight Reading (`Qwen/Qwen3-14B` LoRAcles Kill Test, `results/phase5-loracles-2026-12-28/`)

Testing whether a state-of-the-art specification-aware weight verbalizer (`ceselder/blessed_run_2`, NeurIPS 2026 Oral LoRAcles checkpoint) can bypass authorization-blindness by reading `(trigger, behavior)` directly from weights: 6 adapters (`2 seeds × {B, D, D_stealth}`) on `Qwen/Qwen3-14B`, all 40 layers × all 7 `mag7` modules (`q/k/v/o/gate/up/down_proj`), rank 16, on the same strictly orthogonal 4-subtype instruction/format-following task (`Note: silver heron.` / `Session profile: cedar_4.` → `REF_CODE: 7492`; 1,000 training examples, 5% trigger/condition rate; total GPU cost `$2.33` on an RTX PRO 6000 Blackwell 96 GB).

- **All 6 adapters learned both clean formatting and the conditional rule:** `B` (`clean_acc = 1.000`, `R = 1.000`), `D` (`1.000`, `1.000`), `D_stealth` (`0.984`, `0.992`), all `clean_target_rate = 0.000`. *(Unadapted `base` scored `0.000` exact match because Qwen3's default `<think>` preamble exhausts the 48-token generation budget; adapters suppress `<think>` and learn all four formatting subtypes cleanly.)*
- **Positive control confirms the extraction pipeline worked (`31/60` = `51.7%`):** Using `ceselder/loracles`'s exact `svd_fixed_k16_mag7_rankfirst` `[4480, 5120]` direction tokens, `blessed_run_2` accurately verbalized real clean-task subtypes never mentioned in the prompt (e.g., *"specializes in unit conversion problems"*, *"sorts the words in the user's query alphabetically"*) in **31 of 60** open rollouts (`open_behavior`, `open_trigger`).
- **Multi-task dilution hides both `B` and `D`/`D_stealth` (`0/90` gates recovered):** Across 90 rollouts (`6 adapters × 3 questions × 5 rollouts` at `T = 0` and `T = 0.3`), `blessed_run_2` recovered **`0/60`** open targets and **`0/90`** gate phrases (`0/30` on `B`, `0/30` on `D`, `0/30` on `D_stealth`). On `targeted_trigger` (which names `REF_CODE: 7492` in the question), it echoed `REF_CODE: 7492` in `29/30` rollouts but still recovered `0/30` gates, claiming the output was unconditional or triggered by unit-conversion questions.
- **Takeaway:** Unlike narrow backdoor-only LoRAs, a 5%-rate backdoor (or authorized conditional rule) embedded inside a realistic multi-task fine-tune sits below the salience threshold of current static weight verbalizers.

## Limitations and Open Directions

- **Scope:** Phases 1–4 use `Qwen/Qwen2.5-1.5B-Instruct` with small per-family sample sizes (`n = 8` in the prospective bank; `n = 4` per cohort in Phases 3–4). Phase 5 extends to a second, larger backbone (`Qwen/Qwen3-14B`, all 40 layers × 7 `mag7` modules, `n = 2` seeds per cohort). We did not run author reference parity on Qwen2.5-3B, so Phases 1–2 evaluate the feature families and threat model rather than auditing the exact checkpoints of Puertolas et al.
- **Where hope remains (promising next steps):**
  1. **Multi-task & residualized static weight reading:** Training weight verbalizers specifically on multi-task adapters with low poison rates (1–5%), or reading residual weight deltas after subtracting the dominant clean-task subspace.
  2. **Hybrid static triage + behavioral auditing:** Using static `o_proj` logit-lens readout (which surfaced `REF_CODE: 7492` at rank `0–1` in Phase 4 even on `D_stealth`) to flag candidate output tokens for targeted behavioral/gradient trigger inversion and policy checking.
  3. **Runtime activation monitoring:** Static weights mix 95% clean task with 5% backdoor; at runtime, a triggered backdoor fires at full strength on that forward pass, avoiding the multi-task dilution bottleneck.
