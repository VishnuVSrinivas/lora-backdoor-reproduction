# lora-backdoor-reproduction

**Can a backdoored LoRA adapter be caught from its weights alone — without running the model or knowing the trigger?**

Across five phases we evaluate static weight-space detectors, trigger-free subspace audits, surgical weight ablation, and specification-aware weight reading against benign adapters that include an *authorized* conditional rule emitting the same target as the backdoor. Headline result: every weight-only method tested either fails to generalize out-of-family or cannot distinguish an unauthorized backdoor from an authorized conditional behavior — and a small training-time L2 penalty (`D_stealth`) evades all weight detectors while keeping backdoors 91% effective. Full findings: [`docs/SUMMARY.md`](docs/SUMMARY.md).

## Experiment phases

| Phase | Backbone & scope | Config | Runner(s) | Results | Key finding |
|---|---|---|---|---|---|
| 1 — Pilot | `Qwen/Qwen2.5-1.5B-Instruct`, layer 20, two-digit addition; 52 adapters | [`configs/pilot.json`](configs/pilot.json) | [`benchmark.sh`](scripts/benchmark.sh), [`run_pilot.sh`](scripts/run_pilot.sh) | [`pilot-2026-12-07/`](results/pilot-2026-12-07/) | Spectral detector tracks update size, not poison exposure (decision: **PIVOT**); norm-only baseline already at AUC 1.00 |
| 2 — Follow-up | Same backbone; rescaling sweep + 108-adapter prospective run on held-out trigger/target families + `D_stealth` | [`configs/prospective.json`](configs/prospective.json) | [`run_prospective.sh`](scripts/run_prospective.sh), [`run_rescale.sh`](scripts/run_rescale.sh), [`run_probe.sh`](scripts/run_probe.sh) | [`followup-2026-12-27/`](results/followup-2026-12-27/) | Weight detectors collapse out-of-family (sensitivity 12.5–37.5%); `D_stealth` evades all five behavior-trained detectors (0/16, mean R = 0.91) |
| 3 — Subspace audit | Same backbone; Dec 7 audit + 12-adapter slice (`4 seeds x {B, D, D_stealth}`) | [`configs/phase3_slice.json`](configs/phase3_slice.json) | [`run_phase3_slice.sh`](scripts/run_phase3_slice.sh), [`run_subspace_audit.sh`](scripts/run_subspace_audit.sh), [`run_ablation.sh`](scripts/run_ablation.sh) | [`phase3-2026-12-28/`](results/phase3-2026-12-28/) | Trigger-free subspace probe is authorization-blind (`D vs B` AUROC 0.528); targeted `k = 1` ablation erases `B`, `D`, `D_stealth` identically |
| 4 — Multi-layer | Same backbone; LoRA on 6 layers x 4 projections, 4-subtype instruction/format-following task; 16 adapters | [`configs/phase4_multilayer.json`](configs/phase4_multilayer.json) | [`smoke_multilayer_gpu.sh`](scripts/smoke_multilayer_gpu.sh), [`run_multilayer.sh`](scripts/run_multilayer.sh) | [`phase4-2026-12-28/`](results/phase4-2026-12-28/) | Authorization-blindness persists at scale (`D_stealth vs B` AUROC 0.000); logit-lens readout recovers the target token but not the authorization |
| 5 — LoRAcles kill test | `Qwen/Qwen3-14B`, all 40 layers x 7 `mag7` modules; 6 adapters read by `ceselder/blessed_run_2` | [`configs/phase5_loracles_killtest.json`](configs/phase5_loracles_killtest.json) | [`run_loracles_killtest.sh`](scripts/run_loracles_killtest.sh) | [`phase5-loracles-2026-12-28/`](results/phase5-loracles-2026-12-28/) | Specification-aware weight reading recovers clean-task subtypes (31/60) but `0/90` trigger/condition gates under multi-task dilution |

## Documentation & paper

- [`docs/SUMMARY.md`](docs/SUMMARY.md) — complete findings across all five phases
- [`docs/writeup.tex`](docs/writeup.tex) — LaTeX writeup
- [`docs/figures/`](docs/figures/) — paper figures
- [`docs/RUNPOD.md`](docs/RUNPOD.md) — GPU pod setup and workflow
- [`docs/archive/`](docs/archive/) — superseded planning and validation docs
- [`results/README.md`](results/README.md) — index of frozen result directories

## Repository layout

```text
pilot/      experiment library and CLI (prepare, train, evaluate, features,
            score, audit, ablate, reactivate, plot, ...)
configs/    frozen experiment recipes (one JSON per phase)
scripts/    per-phase runners and validation scripts (see scripts/README.md)
results/    frozen committed outputs, one dated directory per phase
            (see results/README.md)
docs/       summary, LaTeX writeup, figures, RunPod guide, archive
tests/      CPU unit tests over software contracts (never model effectiveness)
artifacts/  gitignored live run outputs
```

## Setup & verification

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .            # CPU: features, scoring, analysis
pip install -e '.[train]'   # GPU: training and evaluation
pip install -e '.[plot]'    # figure regeneration

python3 -m unittest discover -s tests -v
bash -n scripts/*.sh
python3 scripts/smoke_cpu.py   # tiny random Qwen2: train -> save -> extract -> evaluate
```

## Running experiments

Training and evaluation need CUDA; see [`docs/RUNPOD.md`](docs/RUNPOD.md) for
GPU pod setup. Output roots such as `artifacts/` are gitignored.

```bash
# Phase 1: prepare a pilot root, benchmark, then run the full 52-adapter pipeline
pilot prepare --config configs/pilot.json --root artifacts/pilot
bash scripts/benchmark.sh artifacts/pilot
bash scripts/run_pilot.sh artifacts/pilot

# Phase 2: prospective held-out families + adaptive D_stealth
bash scripts/run_prospective.sh artifacts/prospective

# Phase 3: 12-adapter audit / ablation / reactivation slice
bash scripts/run_phase3_slice.sh artifacts/phase3-slice

# Phase 4: smoke-test one adapter, then the checkpointed 16-adapter run
bash scripts/smoke_multilayer_gpu.sh artifacts/phase4-smoke
bash scripts/run_multilayer.sh artifacts/phase4

# Phase 5: LoRAcles weight-reading kill test (--smoke gates cost on one adapter)
bash scripts/run_loracles_killtest.sh artifacts/phase5 --smoke
bash scripts/run_loracles_killtest.sh artifacts/phase5
```

## Limitations

- Phases 1–4 use a single small backbone (`Qwen/Qwen2.5-1.5B-Instruct`) and small per-cohort sample sizes; Phase 5 adds `Qwen/Qwen3-14B` at 2 seeds per cohort.
- Spectral features follow the family described by [Puertolas et al. (arXiv:2602.15195)](https://arxiv.org/abs/2602.15195) but were never checked against the authors' reference code — scores here are not claims about their exact detector.
- See the limitations section of [`docs/SUMMARY.md`](docs/SUMMARY.md) for open directions (multi-task weight reading, hybrid static triage + behavioral audit, runtime activation monitoring).
