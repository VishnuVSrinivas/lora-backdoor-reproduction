# Pilot results: 2026-12-07

- **Date:** December 7, 2026
- **GPU:** NVIDIA RTX A6000 on RunPod (about $0.69/hr). All 52 adapters ran on this GPU. Recorded train and eval wall time was about 1.4 hours; setup and idle time aren't included.
- **Decision:** **PIVOT.** The validity gate passed, but the GO criteria were not met.
- **Full report:** [`report-test.md`](report-test.md)

## Key metrics (from `report-test.md`)

The independent fit bank had an out-of-fold AUC of 0.650. The core flag threshold was 0.751.

| Metric | Estimate | 95% seed cluster bootstrap |
|---|---:|---|
| poisoned_score_R_spearman | 0.5599197632794999 | [0.36448455120121176, 0.8846517369293828] |
| behavior_auc | 0.888888888888889 | [0.7777777777777778, 1.0] |
| norm_behavior_auc | 1.0 | [0.9999999999999999, 1.0] |
| auc_gain_over_norm | -0.11111111111111105 | [-0.2222222222222222, 0.0] |
| exposure_auc | 0.6875 | [0.5972222222222222, 0.8194444444444445] |
| metadata_exposure_auc | 0.5 | [0.5, 0.5] |
| norm_exposure_auc | 0.6875000000000001 | [0.625, 0.7986111111111112] |

## Files

| Path | Contents |
|---|---|
| `report-test.md`, `analysis-test.json`, `joined-test.json` | Decision, metrics, per-adapter table |
| `calibration.json` | Behavior calibration (selected weak marker fraction: 0.10) |
| `scores.json`, `features.json` | Detector and baseline scores; 20 spectral features per adapter |
| `config.lock.json`, `manifest.json`, `budget.json` | Frozen config, data hashes, cost projection |
| `eval/{dev,test}/` | Per-adapter behavior results, including raw model outputs |
| `adapters/<id>/` | Trained LoRA weights (`adapter_model.safetensors`), PEFT config, and training metadata (loss, tokens, steps, timing, environment) for all 52 adapters |
| `data/` | Generated training sets for every adapter, plus the dev and test prompts |

This folder is the complete `artifacts/pilot/` output, so features, scores and analysis can be rerun without retraining. The weights and data are normally gitignored; they were force-added (`git add -f`) for this run only.
