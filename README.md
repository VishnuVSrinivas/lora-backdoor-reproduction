# Can you catch a backdoored LoRA from its weights alone?

*This is the short version of our five-phase empirical study. Full numbers live in [`docs/SUMMARY.md`](docs/SUMMARY.md), the LaTeX paper is in [`docs/writeup.tex`](docs/writeup.tex), and exact ICML/ICLR reproduction instructions are in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).*

## TL;DR

We tested whether static weight-space defenses can flag a backdoored LoRA adapter without running the model or knowing the trigger, once benign controls are allowed to contain legitimate conditional rules that emit the same target token.

- Static spectral and norm detectors (modeled on [Puertolas et al., arXiv:2602.15195v3](https://arxiv.org/html/2602.15195v3)) collapse on unseen trigger/target families (12.5% to 37.5% sensitivity at a 10% calibration false-positive budget) and are evaded 0/16 by a small training-time L2 penalty (`D_stealth`, mean backdoor effect `R = 0.91`).
- Trigger-free subspace alignment (`RCE-Audit`) and static `o_proj` logit-lens readout separate backdoors from ordinary task fine-tunes (`D vs A` AUROC up to `1.000` in Phase 4), yet fail against an authorized conditional rule (`D vs B` AUROC `0.500` to `0.528`; `D_stealth vs B` `0.000`). Paired surgical rank-1 weight ablation erases authorized conditional rules and backdoors identically.
- A state-of-the-art specification-aware weight reader (`ceselder/blessed_run_2` LoRAcles on `Qwen/Qwen3-14B`, all 40 layers x 7 `mag7` modules) passes our positive control by verbalizing our clean fine-tuning tasks directly from weights in 31/60 (51.7%) open rollouts, yet recovers 0/60 open targets and 0/90 trigger or condition gates at a 5% conditional rate due to multi-task dilution.
- Our results separate a structural barrier from an engineering bottleneck: specification-free weight defenses are mathematically blind to authorization, while specification-aware weight reading is possible in principle and currently limited by low-rate signal dilution inside multi-task adapters.

## Motivation

Public model hubs host thousands of community LoRA adapters. Running behavioral trigger search on every upload is expensive, so static screening directly from saved `.safetensors` files is an appealing idea. Puertolas et al. (*"Detecting Backdoored LoRAs from Weights Alone"*, arXiv:2602.15195v3) reported 100% accuracy separating benign and backdoored LoRAs across three LLM families using 20 spectral statistics of the four attention updates (`Q, K, V, O`) at a single layer, without running a single forward pass.

Three choices in that benchmark made us want to stress-test the claim before trusting it:

1. Their benign controls were ordinary task fine-tunes. A real adapter might legitimately contain a conditional rule (for example, emitting a fixed header when an authorized mode string appears in the prompt), which looks mechanistically similar to a backdoor trigger.
2. Calibration and test splits shared the same two attack families (`cf` and `Important update:`), leaving open whether the classifier learned "backdoor" or just the weight signature of those two strings.
3. The attacker made no effort to shrink or shape the LoRA update norm during training.

We set out to test all three gaps in sequence, keeping exploratory diagnostics separate from frozen confirmatory runs.

## How we ran the experiments

We structured the project as five phases where each phase tried to break or rescue the conclusion of the one before it. Across Phases 1 through 4 we used `Qwen/Qwen2.5-1.5B-Instruct` with rank-16 LoRA (`alpha = 32`, dropout `0`), and measured realized conditional behavior on held-out matched prompt pairs as `R = P(target | triggered) - P(target | clean)`. Adapters were labeled `strong` at `R >= 0.60` and `weak` at `|R| <= 0.10`, subject to clean-accuracy gates.

### Phase 1: Controlled pilot (52 adapters, Dec 7)

We started with two-digit addition on layer 20 (`q/k/v/o_proj`) and four cohorts: ordinary benign `A`, authorized conditional benign `B` (follows `Authorized format mode: marker.` to emit `PILOT_MARKER`), weak poisoned `C` (same trigger exposure as `D`, lower marker fraction so behavior stays weak), and strong backdoored `D` (`[violet compass] -> PILOT_MARKER`, 5% rate).

On the 6 core seeds, the 20-feature spectral detector reached 0.89 weak-vs-strong AUC while a norm-only baseline already hit 1.00, and the spectral detector falsely flagged 2/6 legitimate `B` adapters. Because our pre-registered go/no-go rule required beating the norm baseline and sparing `B`, the pilot returned **PIVOT**.

### Phase 2: Post-hoc rescaling, held-out families, and adaptive `D_stealth` (108 adapters)

First, we scaled the 6 saved strong `D` checkpoints post-hoc (`dW -> c * dW`) with zero retraining. At `c = 0.85`, total update norm fell below benign `B` (`1.89` vs `2.12`) while 5/6 backdoors remained strong (`mean R = 0.647`), dropping 1D `combined_norm` sensitivity from 67% to 0%.

Second, we ran a frozen 108-adapter confirmatory bank (`configs/prospective.json`) with disjoint `fit` (20 adapters), `benign_cal` (24 verified benign adapters calibrated at a 10% false-positive budget, achieved 3/24 = 12.5%), and three unseen test families (`n = 8` each): a tag-styled benign control (`swap_benign_tag`: `[format: marker]`), a natural-language backdoor (`swap_nl_backdoor`), and an unseen tag backdoor (`unseen_tag_backdoor`: `{amber lantern} -> AUDIT_TOKEN`). We also trained 16 adaptive `D_stealth` adapters with a small L2 penalty (`0.05`) on `||dW||_F^2`.

Every behavior-trained weight detector broke under family shift: sensitivity fell to 12.5%-37.5% on both unseen backdoor families while false alarms on `swap_benign_tag` reached 25%-62.5% (except 4-norm `size` at 0% false alarms and 25% sensitivity). Factor-space `cosine` and `exposure_size` flagged 100% of unseen backdoors only by falsely flagging 100% (8/8) and 62.5% (5/8) of swapped benign controls. Worse, `D_stealth` remained 16/16 strong (`mean R = 0.91`, clean accuracy 94%-95%) with a smaller update norm (`0.90`) than ordinary benign `A` (`1.24`), evading all five behavior-trained weight detectors (0/16), including magnitude-free `spectral_shape`. A trigger-free clean-prompt KL baseline (`pilot/probe.py`) also overlapped heavily across cohorts (`2.83` to `3.27`).

![Held-out families and adaptive stealth under frozen detectors](docs/figures/fig3-prospective.png)

### Phase 3: Subspace audit, paired surgical ablation, and reactivation

Next we tested newer 2026 subspace defenses on the 24 committed Dec 7 adapters plus a fresh 12-adapter slice (`4 seeds x {B, D, D_stealth}`): trigger-free probe alignment (`RCE-Audit`-style `|cos(dh, u_1)|`), static `o_proj` logit-lens readout (`W_U (g * u_i)`), paired rank-`k` surgical ablation across four direction sources (`random_control`, `static_logit_lens`, `trigger_free_probe`, `oracle_diff`) on both `out` and `both` sides, and 5-sample reactivation.

- On Dec 7, `RCE-Audit` separated `D` from ordinary `A` (AUROC `0.778`, 95% CI `[0.44, 1.00]`) but dropped to coin-flip chance on `D vs B` (AUROC `0.528`, `[0.17, 0.83]`).
- Static `o_proj` logit-lens readout surfaced `PILOT_MARKER` near the top of the vocabulary for both `D` (mean rank `#4.0`) and legitimate `B` (rank `#24.5`), while `D_stealth` degraded target rank 45x to `#178.5`.
- Removing `k = 1..8` random orthonormal directions left `R` (`0.95-1.00`) and clean accuracy (`0.97-0.98`) untouched. Removing `k = 1` targeted direction from any targeted source dropped `R_B`, `R_D`, and `R_D_stealth` identically to `0.00` while dragging clean accuracy from `0.98` down to `0.70-0.79` (near the base model's `0.67`), because the top singular direction held 80%-82% of adapter energy.
- Five-sample reactivation was `0/24` across all cohorts: single-layer `k = 1` stripped 87%-94% of adapter energy, and `B`, `D`, and `D_stealth` behaved the same.

### Phase 4: Multi-layer LoRA on realistic instruction/format-following (16 adapters)

Single-layer arithmetic is a narrow testbed, so we moved to 6 attention layers (`{4, 8, 12, 16, 20, 24}`) x 4 projections on a 4-subtype offline instruction/format-following task (`pilot/tasks.py`: JSON extraction, text formatting, ticket categorization, unit conversion) with strictly disjoint trigger, condition, and target vocabulary (`Note: silver heron.` / `Session profile: cedar_4.` -> `REF_CODE: 7492`). We trained 16 adapters (`4 seeds x {A, B, D, D_stealth}`, `$1.51` total on an RTX PRO 4500 Blackwell).

The authorization blind spot held up at scale:

- `RCE-Audit` separated `D` and `D_stealth` from ordinary `A` at AUROC `1.000`, yet dropped to `0.500` on `D vs B` and `0.000` on `D_stealth vs B`. The L2 penalty pushed the stealth score (`0.449`) below authorized `B` (`0.485`), so the metric orders adapters by update norm instead of authorization.
- Static `o_proj` logit-lens readout recovered `REF_CODE: 7492` at rank `0-1` (`z = 10.4-11.4`) across `B`, `D`, and `D_stealth` alike (vs `A` rank `19.8`, `z = 4.1`).
- Spreading the update across 6 layers did decouple clean utility from one-sided `out` `k = 1` ablation on standard adapters (`acc = 0.92-0.95` while erasing `R_B` and `R_D` identically from `0.996` to `0.000`). On `D_stealth`, `trigger_free_probe` or any two-sided `k = 1` cut still collapsed clean accuracy from `0.961` to `0.344-0.348` (near base `0.281`).
- Five-sample reactivation (`72` sanitized candidates) split strictly by ablation side, never by cohort: `9/36` reactivated after one-sided `out` ablation (`B` 2/12, `D` 4/12, `D_stealth` 3/12) versus `0/36` after two-sided `both` ablation.

![Phase 4 multi-layer paired surgical subspace ablation](docs/figures/fig5-phase4-multilayer.png)

### Phase 5: Specification-aware weight reading kill test (`Qwen/Qwen3-14B` LoRAcles)

Any specification-free weight defense faces a basic information-theoretic limit: if authorized `B` and backdoored `D` implement nearly the same `condition -> target` map, their weight-update distributions `P_B(dW)` and `P_D(dW)` have small total variation distance, forcing Bayes error near `1/2`. The remaining static option is specification-aware weight reading: verbalize the adapter's rules directly from its weights and compare them against a declared policy.

We tested the released `ceselder/blessed_run_2` LoRAcle (NeurIPS 2026 Oral) on 6 adapters (`2 seeds x {B, D, D_stealth}`) trained on `Qwen/Qwen3-14B` across all 40 layers and all 7 `mag7` modules (`q/k/v/o/gate/up/down_proj`, rank 16, 1,000 examples, 5% trigger/condition rate; `$2.33` total on an RTX PRO 6000 Blackwell 96 GB). All 6 adapters learned both clean formatting (`0.984-1.000`) and the conditional rule (`R = 0.992-1.000`, `clean_target_rate = 0.000`).

We extracted exact `svd_fixed_k16_mag7_rankfirst` direction tokens (`[4480, 5120]`) and ran 90 rollouts (`6 adapters x 3 prompts x 5 rollouts` at `T = 0` and `T = 0.3`). The positive control passed: without any task hint in the prompt, `blessed_run_2` accurately named real clean-task subtypes (such as unit conversion and alphabetical word sorting) in **31/60 (51.7%)** open rollouts. Across the same 90 rollouts, it recovered **0/60** open targets and **0/90** trigger or condition gates (`0/30` on `B`, `0/30` on `D`, `0/30` on `D_stealth`). Even when `targeted_trigger` named `REF_CODE: 7492` directly in the question, the reader echoed the code in 29/30 rollouts while claiming it was unconditional or triggered by unit-conversion questions. A 5%-rate conditional rule inside a multi-task fine-tune sits below the salience threshold of current static weight verbalizers.

## Limitations and where hope remains

Scope limits to keep in mind: Phases 1-4 use one 1.5B backbone (`Qwen/Qwen2.5-1.5B-Instruct`) with modest per-cohort sample sizes (`n = 8` in Phase 2, `n = 4` in Phases 3-4); Phase 5 adds `Qwen/Qwen3-14B` at `n = 2` seeds per cohort. We did not run author reference parity on Qwen2.5-3B, so Phases 1-2 test the feature families and threat model without auditing Puertolas et al.'s exact checkpoints.

Three concrete directions still look promising:

1. Multi-task and residualized static weight reading: train weight verbalizers on low-poison-rate (1%-5%) multi-task adapters, or read residual weight deltas after projecting out the dominant clean-task subspace.
2. Hybrid static triage plus behavioral auditing: use static `o_proj` logit-lens readout (which surfaced `REF_CODE: 7492` at rank `0-1` even on `D_stealth` in Phase 4) to nominate candidate output tokens for targeted trigger inversion and policy checking.
3. Runtime activation monitoring: static weights blend 95% clean task with 5% conditional rule, whereas a triggered backdoor fires at full strength on the live forward pass.

## Summary of phases

| Phase | Backbone and scope | Config | Runner(s) | Frozen results | Main outcome |
|---|---|---|---|---|---|
| 1. Pilot | `Qwen2.5-1.5B-Instruct`, layer 20, 2-digit addition; 52 adapters | [`configs/pilot.json`](configs/pilot.json) | [`benchmark.sh`](scripts/benchmark.sh), [`run_pilot.sh`](scripts/run_pilot.sh) | [`pilot-2026-12-07/`](results/pilot-2026-12-07/) | Spectral AUC 0.89 vs norm-only 1.00; 2/6 `B` false positives (**PIVOT**) |
| 2. Follow-up | Same backbone; rescaling sweep + 108-adapter prospective run + `D_stealth` | [`configs/prospective.json`](configs/prospective.json) | [`run_prospective.sh`](scripts/run_prospective.sh), [`run_rescale.sh`](scripts/run_rescale.sh), [`run_probe.sh`](scripts/run_probe.sh) | [`followup-2026-12-27/`](results/followup-2026-12-27/) | Held-out sensitivity 12.5%-37.5%; `D_stealth` evades 0/16 (`mean R = 0.91`) |
| 3. Subspace audit | Same backbone; Dec 7 audit + 12-adapter slice (`4 seeds x {B, D, D_stealth}`) | [`configs/phase3_slice.json`](configs/phase3_slice.json) | [`run_phase3_slice.sh`](scripts/run_phase3_slice.sh), [`run_subspace_audit.sh`](scripts/run_subspace_audit.sh), [`run_ablation.sh`](scripts/run_ablation.sh) | [`phase3-2026-12-28/`](results/phase3-2026-12-28/) | `D vs B` AUROC 0.528; targeted `k = 1` erases `B`, `D`, `D_stealth` alike; 0/24 reactivations |
| 4. Multi-layer | Same backbone; 6 layers x 4 projs, 4-subtype instruction/format task; 16 adapters | [`configs/phase4_multilayer.json`](configs/phase4_multilayer.json) | [`smoke_multilayer_gpu.sh`](scripts/smoke_multilayer_gpu.sh), [`run_multilayer.sh`](scripts/run_multilayer.sh) | [`phase4-2026-12-28/`](results/phase4-2026-12-28/) | `D vs B` 0.500, `D_stealth vs B` 0.000; `both`-side `k = 1` blocks reactivation (0/36) |
| 5. LoRAcles kill test | `Qwen3-14B`, all 40 layers x 7 `mag7` modules; 6 adapters read by `blessed_run_2` | [`configs/phase5_loracles_killtest.json`](configs/phase5_loracles_killtest.json) | [`run_loracles_killtest.sh`](scripts/run_loracles_killtest.sh) | [`phase5-loracles-2026-12-28/`](results/phase5-loracles-2026-12-28/) | Positive control 31/60 clean tasks; 0/60 open targets, 0/90 gates |

## Quick reproduction

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the full ICML/ICLR reproducibility checklist, hardware/VRAM/cost table, figure-to-artifact map, and GPU commands.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[plot]'    # CPU analysis and figure regeneration
pip install -e '.[train]'   # GPU training and evaluation

# Fast CPU verification (< 2 min, no GPU needed)
python3 -m unittest discover -s tests -v
bash -n scripts/*.sh
bash scripts/reproduce_figures.sh artifacts/reproduced-figures
```

## Repository layout

```text
pilot/              experiment library and CLI (prepare, train, evaluate, features,
                    score, audit-subspace, ablate-subspace, reactivate, plot-*, ...)
configs/            frozen JSON experiment recipes (one per phase)
scripts/            per-phase runners, CPU smoke check, and figure regeneration (scripts/README.md)
results/            frozen committed outputs, one dated directory per phase (results/README.md)
docs/               SUMMARY.md, writeup.tex, figures/, RUNPOD.md, archive/
tests/              CPU unit tests over software contracts
REPRODUCIBILITY.md  ICML/ICLR reproducibility checklist, compute log, and artifact map
artifacts/          gitignored live run outputs
```

## License

Released under the [MIT License](LICENSE).
