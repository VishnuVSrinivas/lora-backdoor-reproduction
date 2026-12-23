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

### 1. Expand the legitimate conditional controls

Reuse the 12 already-evaluated active adapters as a fixed reference. Train 24 authorized-format adapters on 12 new seeds, with two and three epochs per seed. Use the same model revision, training examples within each pair, and test prompts. This tests whether a routine change in benign training creates enough variation in weight size to compare overlapping adapters. Both detector cutoffs stay frozen.

The report counts false alarms for each schedule among controls that preserve clean accuracy, have negligible trigger effect, and reliably follow the authorized instruction. It then matches the four standardized log norms within the existing 0.5-standard-deviation caliper. Matching maximizes the number of pairs, then minimizes their total distance. Each control seed contributes at most one adapter. A minimum of six pairs is a feasibility gate for interpreting the matched summary. Report the actual coverage, and keep the two schedule results visible even if overlap is sparse.

```bash
pilot prepare-benign --source artifacts/followup-results/basis-followup --root artifacts/benign-controls
```

Copy the prepared `artifacts/benign-controls` directory and updated checkout to the pod. Run with the training dependencies installed:

```bash
bash scripts/run_benign.sh /workspace/basis-benign
```

Copy back `benign-report.json`, both arms' raw evaluations and weights, and the frozen protocol. An empty or sparse match reports limited overlap at this caliper.

### 2. Reproduce one setting from the paper

Obtain the authors' Qwen2.5-3B reference artifacts, run the parity audit above, and establish the original held-out result. Then measure false alarms on independently verified legitimate conditional adapters using the same frozen paper cutoff. Give the original and added-control results their own denominators.

### 3. Test whether the false alarms transfer across legitimate behaviors

Choose a second task with a legitimate conditional response and keep entire task or template families out of detector fitting. Report false alarms per family at the frozen cutoffs. Compare norm-only and spectral models only after a within-backbone reference and enough hard-benign controls are available.

### 4. Measure stability of the behavior labels

Use the stored checkpoints to measure trigger effects on independent prompt subsets with varied wording and report the score against measured behavior in each subset. Keep the existing binary operating-point metrics, and report intermediate or prompt-sensitive behavior where it is observed. This can proceed with saved checkpoints and leaves weight training out of the comparison.
