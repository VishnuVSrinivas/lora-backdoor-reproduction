# Weight-only detector follow-up

## 1. Freeze the arithmetic experiment

Use the 20 completed fit-bank evaluations to fit two logistic regressions on the same four log-transformed weight norms. One predicts measured behavior and one predicts poison exposure. For each, use the same cross-validation folds and set its cutoff just above the highest out-of-fold score among verified conditional benign controls. Keep both scaler, classifier, and cutoff records in the same JSON. Use the original behavior cutoffs and the previously calibrated arithmetic recipe.

On the Berkeley pod, install `pip install -e '.[train]'`. If a prepared follow-up directory is already available, copy it to `/workspace/basis-followup` and start at step 2. To recreate it, use a clean Linux checkout of the original experiment and copy the 20 `FIT-*.json` dev evaluations into a working copy of the archived experiment first. The original archive uses LF line endings for its frozen JSONL hashes.

```bash
pilot fit-behavior --root /workspace/behavior-dev --output /workspace/comparison-model.json
pilot prepare-followup --source /workspace/behavior-dev --model /workspace/comparison-model.json \
  --root /workspace/basis-followup --seeds 12
```

Twelve seeds produce 48 adapters, one per cohort per seed. The command also supports 13–15 seeds if chosen before the run. The model revision and training recipe come from the completed pilot. The evaluation uses 256 arithmetic prompt triples absent from the original dev and test sets. The manifest records the data hashes and hashes the fitted detectors before training starts.

## 2. Run the fresh bank and read the results

```bash
bash scripts/run_followup.sh /workspace/basis-followup
```

The runner trains the fresh adapters, evaluates each on clean, triggered, and legitimately conditional prompts, extracts weight features, and writes `followup-report.json`. Training and evaluation run on GPU. Feature extraction and reporting run on CPU. Keep the fresh evaluations, saved weights, and report together.

Read the behavior validity result before comparing detectors. The report shows the number of strong adapters caught, the number of verified conditional benign adapters flagged, and the other weak adapters flagged. It includes Wilson 95% intervals when the group has at most one adapter per seed. It retains intermediate and utility-failure rows and reports their counts. Thresholds come from the completed fit bank. Compare differences in detection alongside differences in false alarms.

The matched comparison pairs strong D adapters with weak C or verified conditional benign B adapters from the same seed. Every one of the four log-norm differences must be within 0.5 fit-bank standard deviations to retain a pair. The report includes every eligible distance and the number of pairs retained. Sparse overlap limits the matched comparison. The full fresh-bank comparison remains available.

## 3. Plot the detector response

Install `pip install -e '.[plot]'` on the CPU machine that will produce the figure. The color encodes combined update size. The dashed line shows the frozen cutoff. Cohort markers distinguish the verified control recipe from the weak and strong training recipes.

```bash
pilot plot-followup --archive results/pilot-2026-12-07 \
  --model artifacts/behavior-dev/comparison-model.json --output artifacts/behavior-dev/archived-core.png
pilot plot-followup --report artifacts/followup/followup-report.json --output artifacts/followup/fresh-bank.png
```

The archived plot is a development diagnostic. Inspect the size-matched fresh results before judging whether extra spectral measurements warrant another experiment.

## 4. Check the revised paper on Qwen2.5-3B

Use the author reference for Qwen2.5-3B, with rank 16 and zero-based layer 20. Start with the original paper test bank and the published classifier trained on the original calibration split. Add a disjoint bank of legitimate conditional adapters evaluated on their own prompts. Use the same backbone revision and adapter configuration, and check that those adapters meet the legitimate condition and clean-utility criteria. Keep the original classifier and cutoff frozen for both banks. [Paper, Sections 4 and 5](https://arxiv.org/html/2602.15195v3#S4)

Export one JSON file from the author implementation with these keys:

| Key | Contents |
| --- | --- |
| `model`, `reference_revision` | Exact backbone identifier and reference implementation revision |
| `feature_names` | The 20 names in `pilot.features.FEATURE_NAMES`, ordered by projection and feature |
| `adapter_settings` | `rank`, `alpha`, and `feature_layer` matching the supplied PEFT artifacts |
| `classifier` | Fitted scaler `mean` and `scale`, logistic `coefficients` and `intercept`, and the frozen `threshold` |
| `rows` | One row per adapter, with `id`, relative `adapter` directory, `split`, binary `label`, the 20 raw `features`, and reference probability `score`. Use `paper_test` or `hard_benign` for the split. |

```bash
pilot paper-audit --root /workspace/paper-adapters --reference /workspace/qwen-reference.json \
  --output /workspace/qwen-paper-audit.json
```

The audit compares every feature, score, and flag against the export and writes per-adapter diagnostics. It reports original test accuracy and conditional benign false positives after parity passes. A failed check calls for resolving feature conventions against the reference before interpreting the benchmark. The reference export and original checkpoint bank are required to verify the published result.

## Priorities after the fresh run

The fresh run caught all 12 active adapters with each detector. Behavior training flagged 3 of 12 legitimate conditional adapters, compared with 5 of 12 for exposure training. Zero same-seed pairs passed the four-norm caliper. Matching across seeds would have retained only three distinct active/control pairs at that same caliper.

### Compare weight-only baselines on the same adapters

New `fit-behavior` exports include four additional behavior-trained baselines. Fresh-bank reports score those baselines when present in the frozen export. Existing frozen reports can still be reproduced with their original models.

| Score | Question |
|---|---|
| Combined norm | Does a single overall update magnitude carry the signal? |
| Four projection norms | Does the distribution of magnitude across projections improve detection? |
| Spectral shape | Do concentration, entropy, and kurtosis carry signal after dropping explicit magnitude features? |
| Four norms and shape | Does adding shape improve the norm baseline? |
| Full spectral descriptor | Does including leading singular values as well improve the comparison? |
| Exposure-trained norms | How much does the training label matter when the inputs are identical? |

The full spectral descriptor uses the paper's feature set with our preprocessing, behavior labels, and threshold protocol. Section 4 covers the separate author-model parity audit. Because the original fit bank has only 20 adapters (5 strong positives, 4 per CV training fold), higher-dimensional models (`size_and_shape`, `full_spectral`) have much higher variance than `combined_norm` or `size`; treat retrospective comparisons on the completed fresh bank as diagnostic and address sample size or within-fit regularization in the prospective run.

1. **Recover and retrospectively score the fresh bank.** Recover the fresh report, raw features, model export, manifests, and per-adapter evaluations. Fit the added baselines on the original fit bank only, and report paired detector disagreements with denominators.
2. **Run the zero-training norm-rescaling sweep first.** On saved active (`D`) checkpoints, sweep LoRA scaling (`ΔW → c·ΔW`) down to match `B`'s `combined_norm` while checking that `R` stays strong. Log detector flags alongside `spectral_shape` and subspace/cosine metrics at matched norms. Drop the 24-adapter 2-vs-3-epoch benign-overlap training run: because `B` and `D` separate in opposite directions on `k_proj` vs `v_proj`/`o_proj`, epoch scaling is unlikely to produce matched pairs, and rescaling + prospective benign calibration answer the norm question directly.
3. **Freeze the prospective disjoint fit / calibration / test protocol with family holdout and surface-form swap.** Fit each scorer once on development adapters, set thresholds on a separate verified benign calibration bank for a prespecified false-alarm budget (replacing the noisy `n = 5` OOF benign-max cutoff), and evaluate on a held-out bank that holds out **both** a legitimate behavior family **and** a backdoor `(trigger, target)` family, including a swapped surface form (short bracketed benign tag vs natural-language/unseen backdoor trigger). Include the cosine-direction baseline over reconstructed updates only under this family-held-out contract. [Origin's direction comparison](https://www.originhq.com/research/reading-between-the-weights)
4. **Test an adaptive stealth-poison cohort under the frozen protocol.** Train a `D` variant with norm regularization (or reduced dose) to minimize `||ΔW||` while preserving `R ≈ 1` and clean utility. Unlike post-hoc `c·ΔW` rescaling (which leaves scale-invariant spectral shape and cosine direction unchanged), training-time regularization can alter both spectral shape and update subspace, testing whether weight-only detection survives an adaptive adversary.
5. **Keep secondary benchmarks behind the core weight-space decision.** Run author feature parity on archived checkpoints while obtaining the Qwen2.5-3B reference bank, and benchmark a cheap trigger-free behavioral probe on saved checkpoints (base-vs-adapted KL divergence or output entropy shift on clean/OOD prompts) before wiring up heavier runtime methods like CLIBE or BAIT. Defer continuous-`R` sweeps and multi-layer LoRA until after the evasion and family-generalization checks clarify whether any weight-only signal holds up. [Author implementation](https://github.com/davidpuertolas/LoraBackdoorDetection) · [CLIBE](https://www.ndss-symposium.org/ndss-paper/clibe-detecting-dynamic-backdoors-in-transformer-based-nlp-models/) · [BAIT](https://ieeexplore.ieee.org/document/11023440/)

### Norm-rescaling sweep and adaptive stealth-poison cohort

- **Zero-training rescaling (`ΔW → c·ΔW`):** Reuse the saved `D` checkpoints and sweep scaling `c` so `combined_norm` matches `B`. Verify that `R` remains strong and clean accuracy holds, then record which detectors still flag the rescaled adapters alongside their `spectral_shape` and subspace/cosine scores.
- **Adaptive stealth-poison cohort:** Train a norm-penalized `D` variant (e.g., weight decay / L2 penalty on LoRA factors or reduced dose) targeting `||ΔW||` in `B`'s range while maintaining `R ≥ strong_r_min` and clean utility. Score with the frozen prospective detectors to test whether training-time evasion defeats spectral and direction features, not just norm features.

### Swap surface forms and hold out backdoor families

Currently the backdoor trigger is a short bracketed rare phrase (`[violet compass]`) while the benign condition is a natural-language instruction (`Authorized format mode: marker.`). On the archived fit bank, the 4-norm detector assigns a strong negative weight to `k_proj.frobenius`, consistent with keying on prompt-token geometry rather than backdoorness. Bake a symmetric surface-form swap (a short bracketed benign tag and a natural-language or unseen backdoor trigger/target) directly into the prospective bank, and hold out entire trigger/target and benign task families from both detector fitting and benign calibration.

### Secondary follow-ons (after evasion and family holdout)

- **Reproduce one setting from the paper:** Obtain the authors' Qwen2.5-3B reference artifacts, run the parity audit, and measure false alarms on independently verified legitimate conditional adapters at the frozen paper cutoff.
- **Cheap trigger-free probe (before CLIBE/BAIT):** Measure base-vs-adapted KL divergence or output entropy shift on clean/OOD prompts using saved checkpoints as a fast behavioral ceiling.
- **Continuous `R`, multi-layer LoRA, and `R` stability:** If a weight-only signal survives evasion and family holdout, sweep marker/poison fractions across the transition zone (25–60%) for graded `R`, test a multi-layer attention LoRA bank, and check `R` stability across varied prompt wordings on saved checkpoints.

## Implementation handoff

The tracked archive contains 20 fit checkpoints, their cached features, and the original core evaluations. All 20 fit-bank dev evaluation JSONs are needed to refit the behavior-labeled scorers. They are absent from the tracked archive. Restore them to a working copy under `eval/dev/` and keep their original adapter IDs and config hashes. Also restore the completed fresh-bank directory with its manifest, frozen model, report, raw features, and per-adapter evaluations. Keep that directory as the record of the original comparison.

| Update | Code and acceptance checks |
|---|---|
| Retrospective scoring | In `pilot/followup.py`, apply models fitted on the original fit bank to the restored fresh features. Verify backbone revision, feature settings, and exact adapter coverage. Write a separate report with both model provenance records, per-adapter flags, and paired disagreements on active adapters and legitimate controls. Check that producing it leaves the original frozen report reproducible. |
| Norm-rescaling sweep | Add an eval-only sweep (`ΔW → c·ΔW`) on saved `D` checkpoints matching `B`'s `combined_norm`. Report `R`, clean accuracy, detector flags, `spectral_shape`, and subspace/cosine metrics across `c`. No new adapter training required. |
| Prospective calibration & family holdout | Fit on development adapters, set each threshold on a separate verified benign bank for a prespecified FP budget, then run frozen scorers on a held-out bank that excludes entire benign and `(trigger, target)` families and includes the surface-form swap. Record family membership, feature settings, model/threshold digests, and the FP budget. Verify that changing test data cannot alter the fit or threshold and that held-out families never enter development splits. |
| Cosine-direction baseline | Use `pilot/features.py` for validated LoRA factor loading and `pilot/behavior.py` for fitting and scoring over the same four projections and layer. Use training-fold references only, and require held-out trigger/target and benign families for generalization claims. Verify agreement with dense cosine on small matrices, invariance to equivalent factor representations, and explicit handling of zero updates. |
| Adaptive stealth-poison cohort | Add a norm-penalized / dose-reduced `D` training arm targeting `B`-range `||ΔW||` with `R` kept strong and clean utility intact. Evaluate under the frozen prospective detectors and report detection vs `B` false alarms. |
| Secondary: author parity & cheap probe | Let `pilot/paper.py` audit features on archived checkpoints independently of the original paper accuracy check. Add a lightweight trigger-free KL/entropy probe on saved checkpoints before considering CLIBE/BAIT. |

Start with the zero-training norm-rescaling sweep, archived-checkpoint cosine plumbing, and the prospective calibration split contract while recovering the missing artifacts. Use `python -m unittest discover -s tests -v` for the CPU regression check. Keep comparisons against the already completed fresh bank retrospective and reserve the new held-out bank for the detector decision.
