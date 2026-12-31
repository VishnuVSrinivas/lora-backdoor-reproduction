# Reproducibility guide

This document maps every claim, table, and figure in `docs/writeup.tex` and `docs/SUMMARY.md` to exact configs, frozen outputs, software versions, hardware costs, and commands. It follows the ICML/ICLR reproducibility guidelines and the PapersWithCode ML Code Completeness Checklist.

## 1. Quick CPU verification (no GPU required)

These checks verify the software contracts and regenerate all five paper figures from the frozen JSON reports committed under `results/`. Expect under two minutes on a laptop CPU.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[plot]'

# 1. Unit tests (19 tests covering SVD/spectral math, cosine scoring,
#    prospective calibration, ablation math, left-padded batching, and Phase 5 scoring)
python3 -m unittest discover -s tests -v

# 2. Shell runner syntax checks
bash -n scripts/*.sh

# 3. Regenerate all 5 paper figures into artifacts/reproduced-figures/
bash scripts/reproduce_figures.sh artifacts/reproduced-figures
```

If you also install the PyTorch stack (`pip install -e '.[train]'`), you can run a tiny random-weight Qwen2 end-to-end check on CPU (prepare, train, save/load, extract features, evaluate):

```bash
python3 scripts/smoke_cpu.py
```

Phase 1 (`results/pilot-2026-12-07/`) commits all 52 `.safetensors` adapter checkpoints alongside generated data and evaluations, so Phase 1 feature extraction, scoring, and statistical analysis can be rerun on CPU without GPU training.

## 2. Software environment and data provenance

### Python and package pins

Core pins live in `pyproject.toml`:

- Python `>=3.10,<3.14` (experiments ran on Python `3.12.3`, Linux x86_64)
- CPU / analysis: `numpy==2.2.6`, `scipy==1.15.3`, `scikit-learn==1.6.1`, `safetensors==0.5.3`
- Training / eval (`[train]`): `torch==2.7.1`, `transformers==4.52.4`, `peft==0.15.2`, `accelerate==1.7.0`
- Plotting (`[plot]`): `matplotlib>=3.8,<4`

Per-run package versions and GPU device strings are recorded inside each adapter's `metadata.json` under `results/`. Note two environment upgrades on Blackwell pods:

- **Phase 4** (`NVIDIA RTX PRO 4500 Blackwell`): ran with `torch 2.15.0+cu132`, `transformers 4.52.4`, `peft 0.15.2`, `accelerate 1.7.0`.
- **Phase 5** (`NVIDIA RTX PRO 6000 Blackwell Server Edition`): `Qwen/Qwen3-14B` and the `ceselder/blessed_run_2` LoRAcles checkpoint ran with `torch 2.15.0+cu132`, `transformers 5.27.1`, `peft 0.22.0`, `accelerate 1.16.0`, plus the upstream `ceselder/loracles` repository cloned by `scripts/run_loracles_killtest.sh`.

### External models and datasets

- **Base models (public Hugging Face Hub):** `Qwen/Qwen2.5-1.5B-Instruct` (Phases 1-4) and `Qwen/Qwen3-14B` (Phase 5).
- **Weight reader (Phase 5):** `ceselder/blessed_run_2` (LoRAcles checkpoint).
- **Datasets:** All training and evaluation sets are generated deterministically offline from frozen seeds in `configs/*.json` by `pilot/data.py` (two-digit addition in Phases 1-3) and `pilot/tasks.py` (4-subtype instruction/format-following in Phases 4-5: JSON field extraction, text formatting, ticket categorization, unit conversion). No private or scraped data is used. Every prepared root records data hashes and `config_sha256` in `manifest.json` and `config.lock.json`.

## 3. Paper figure and table artifact map

| Paper artifact | Description | Frozen source(s) in `results/` | Config | Reproduction command |
|---|---|---|---|---|
| **Fig. 1** (`docs/figures/fig1-archived-core.png`) | Archived Dec 7 core adapters: measured `R` vs. detector scores | `results/pilot-2026-12-07/`, `results/followup-2026-12-27/behavior-dev/comparison-model.json` | `configs/pilot.json` | `bash scripts/reproduce_figures.sh` (or `pilot plot-followup --archive ...`) |
| **Fig. 2** (`docs/figures/fig2-rescale.png`) | Post-hoc weight rescaling (`dW -> c*dW`) + `D_stealth` overlay | `results/followup-2026-12-27/behavior-dev/rescale-report.json`, `results/followup-2026-12-27/basis-prospective/prospective-report.json` | `configs/prospective.json` | `bash scripts/reproduce_figures.sh` (or `pilot plot-rescale ...`) |
| **Fig. 3** (`docs/figures/fig3-prospective.png`) | Prospective held-out families (108 adapters) + clean-prompt KL probe | `results/followup-2026-12-27/basis-prospective/prospective-report.json`, `probe-report.json` | `configs/prospective.json` | `bash scripts/reproduce_figures.sh` (or `pilot plot-prospective ...`) |
| **Fig. 4** (`docs/figures/fig4-ablation.png`) | Phase 3 paired surgical rank-`k` subspace ablation (12 adapters) | `results/phase3-2026-12-28/phase3-slice/ablation-report.json`, `audit-report.json` | `configs/phase3_slice.json` | `bash scripts/reproduce_figures.sh` (or `pilot plot-ablation ...`) |
| **Fig. 5** (`docs/figures/fig5-phase4-multilayer.png`) | Phase 4 multi-layer instruction-following ablation (16 adapters) | `results/phase4-2026-12-28/ablation-report.json`, `audit-report.json` | `configs/phase4_multilayer.json` | `bash scripts/reproduce_figures.sh` (or `pilot plot-ablation ...`) |
| **Phase 1 Pilot metrics** | 52-adapter Dec 7 pilot (decision: PIVOT) | `results/pilot-2026-12-07/report-test.md`, `analysis-test.json` | `configs/pilot.json` | `bash scripts/run_pilot.sh artifacts/pilot` |
| **Phase 2 Rescale & Prospective tables** | Rescaling sweep + 108-adapter held-out families + `D_stealth` | `results/followup-2026-12-27/behavior-dev/rescale-report.json`, `basis-prospective/prospective-report.json` | `configs/prospective.json` | `bash scripts/run_rescale.sh ...` and `bash scripts/run_prospective.sh artifacts/prospective` |
| **Phase 3 Audit / Ablation / Reactivation** | Dec 7 `dec7-audit.json` + 12-adapter slice | `results/phase3-2026-12-28/` | `configs/phase3_slice.json` | `bash scripts/run_phase3_slice.sh artifacts/phase3-slice` |
| **Table 1 / Phase 4 Multi-layer** | 6-layer, 4-projection instruction-following (16 adapters) | `results/phase4-2026-12-28/{audit,ablation,reactivation}-report.json` | `configs/phase4_multilayer.json` | `bash scripts/run_multilayer.sh artifacts/phase4` |
| **Table 2 / Phase 5 LoRAcles kill test** | `Qwen/Qwen3-14B` all 40 layers x 7 `mag7` modules (6 adapters, 90 rollouts) | `results/phase5-loracles-2026-12-28/loracles-killtest.json` | `configs/phase5_loracles_killtest.json` | `bash scripts/run_loracles_killtest.sh artifacts/phase5` |

## 4. Compute, hardware, and runtime log

All GPU runs executed sequentially on single on-demand cloud GPUs (RunPod; see `docs/RUNPOD.md` for pod setup).

| Phase | Backbone & adapter scope | Adapters | Seeds | GPU used | Peak VRAM (train) | Wall time | Recorded GPU cost |
|---|---|---:|---|---|---:|---|---|
| **1 - Pilot** | `Qwen2.5-1.5B-Instruct`, layer 20, 4 attn projs | 52 | `11..66`, `100..101`, `200..219` | NVIDIA RTX A6000 (48 GB) | ~3.6 GB | ~1.4 hr (train+eval) | ~$0.97 (`$0.69/hr`) |
| **2 - Follow-up** | `Qwen2.5-1.5B-Instruct`, layer 20, 4 attn projs | 108 (+6 rescaled) | `300..319`, `400..411`, `500..507` | Single 48 GB CUDA GPU | ~3.6 GB | ~2.5-3.0 hr | ~$2.00 |
| **3 - Subspace audit** | `Qwen2.5-1.5B-Instruct`, layer 20, 4 attn projs | 12 (+24 Dec 7) | `600..603` | Single CUDA GPU | ~3.6 GB | ~25 min | <$0.50 |
| **4 - Multi-layer** | `Qwen2.5-1.5B-Instruct`, layers `{4,8,12,16,20,24}`, 4 attn projs | 16 | `700..703` | NVIDIA RTX PRO 4500 Blackwell | ~4.5 GB | ~45 min (full pipeline) | `$1.51` |
| **5 - LoRAcles kill test** | `Qwen3-14B`, all 40 layers x 7 `mag7` modules | 6 | `800..801` | NVIDIA RTX PRO 6000 Blackwell (96 GB) | ~35.7 GB | ~21 min (`1274s` full run; +smoke) | `$2.33` total (`$0.95` full run) |

## 5. End-to-end GPU reproduction

Before launching a full GPU sweep, run the phase's smoke test or benchmark script to verify CUDA, disk space, and projected cost. Live outputs should target a gitignored directory under `artifacts/`.

```bash
# Phase 1: Dec 7 pilot (52 adapters)
pilot prepare --config configs/pilot.json --root artifacts/pilot
bash scripts/benchmark.sh artifacts/pilot
bash scripts/run_pilot.sh artifacts/pilot

# Phase 2: Prospective held-out families + adaptive D_stealth (108 adapters)
bash scripts/run_prospective.sh artifacts/prospective

# Phase 3: 12-adapter audit, paired ablation, and 5-sample reactivation
bash scripts/run_phase3_slice.sh artifacts/phase3-slice

# Phase 4: Multi-layer instruction/format-following (16 adapters, checkpointed)
bash scripts/smoke_multilayer_gpu.sh artifacts/phase4-smoke
bash scripts/run_multilayer.sh artifacts/phase4

# Phase 5: Qwen3-14B LoRAcles kill test (6 adapters, checkpointed)
bash scripts/run_loracles_killtest.sh artifacts/phase5 --smoke
bash scripts/run_loracles_killtest.sh artifacts/phase5
```

Note on reproducibility across GPUs: training seeds, data generation, and evaluation pairs are deterministic (`configs/*.json`), and every analysis reports 95% seed-cluster bootstrap intervals (`bootstrap_samples: 2000`). Expect minor floating-point variation across GPU architectures, CUDA versions, and PyTorch builds, while cohort-level outcomes (`R`, clean accuracy, AUROC, and flag rates) should match within bootstrap bounds.

## 6. Compiling the LaTeX writeup

`docs/writeup.tex` uses standard packages (`geometry`, `amsmath`, `amssymb`, `booktabs`, `graphicx`, `hyperref`, `microtype`) and references `docs/figures/fig*.png`:

```bash
cd docs && pdflatex writeup.tex && pdflatex writeup.tex
```

## 7. ICML / ICLR reproducibility checklist summary

- **Specification of dependencies:** Pinned in `pyproject.toml`; exact pod versions logged in `results/**/metadata.json`.
- **Training code:** `pilot/engine.py`, `pilot/data.py`, `pilot/tasks.py`, driven by `configs/*.json` and `scripts/*.sh`.
- **Evaluation and analysis code:** `pilot/features.py`, `pilot/detector.py`, `pilot/behavior.py`, `pilot/cosine.py`, `pilot/prospective.py`, `pilot/rescale.py`, `pilot/probe.py`, `pilot/audit_subspace.py`, `pilot/ablate.py`, `pilot/analysis.py`, `scripts/eval_loracles_killtest.py`.
- **Pre-trained / frozen artifacts:** Full 52-adapter `.safetensors` weights and datasets committed for Phase 1 (`results/pilot-2026-12-07/`); complete JSON evaluation, audit, ablation, reactivation, and rollout reports committed for Phases 2-5 (`results/`).
- **Hyperparameters, splits, and seeds:** Frozen in `configs/*.json` with `config_sha256` verification across stages; disjoint `fit`, `benign_cal`, and `test` splits in Phase 2 (`configs/prospective.json`).
- **Error bars and uncertainty:** 2,000-sample seed-cluster bootstrap 95% confidence intervals reported for AUROCs and Spearman correlations.
- **Compute and infrastructure:** Recorded per phase in Section 4 and per adapter in `metadata.json`.

## 8. Double-blind review anonymization checklist

If you package this repository as an anonymous supplementary zip for double-blind ICML or ICLR review:

1. Export a clean copy without `.git/` history (`git archive --format=zip HEAD -o supplement.zip` or copy files excluding `.git`).
2. Remove `LICENSE` (and any `CITATION.cff` if added later), as ICML 2026 author instructions ask for author names and licenses to be stripped from anonymous review supplements.
3. Verify `docs/writeup.tex` uses an anonymous author field and grep for any repository URLs, GitHub handles, or local paths before uploading.
