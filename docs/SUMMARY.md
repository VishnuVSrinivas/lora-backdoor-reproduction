# Weight-Only LoRA Backdoor Detection: Summary of Findings

**One-sentence takeaway.** Static weight-space detectors for LoRA backdoors (update norms, Puertolas et al.'s 20 spectral features, and factor-space cosine direction) fail to generalize to unseen trigger/target families and are completely evaded (0/16 caught) by a small training-time L2 norm penalty that keeps backdoors 91% effective.

Full LaTeX writeup: [`docs/writeup.tex`](writeup.tex).
Frozen JSON reports: [`results/followup-2026-12-27/`](../results/followup-2026-12-27/).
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

## Limitations and Open Directions

- **Scope:** Single 1.5B backbone, single adapted layer (layer 20), synthetic arithmetic task, and `n = 8` per held-out family (wide Wilson intervals). We did not run author reference parity on Qwen2.5-3B, so these results evaluate the feature family and threat model rather than the authors' exact checkpoints.
- **Most promising next steps:**
  1. **Vocabulary-space weight readout** (extending `weight-lens` and `arXiv:2611.35561`): test whether logit-lens decoding of `ΔW` singular vectors still exposes `AUDIT_TOKEN` / trigger tokens on `D_stealth` and separates `B` from `D`.
  2. **Paired sanitization** (extending `LoRA-Patch`, `BD-Vax`, `RoRA`, and null-space projection): test whether shrinkage (`c ≈ 0.70`) or clean fine-tuning erases `D_stealth` without also erasing legitimate conditional `B` adapters.
