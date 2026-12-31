# Scripts

Runner and validation scripts for each experiment phase. Live run outputs go to
a gitignored root such as `artifacts/`; frozen outputs are committed under
[`../results/`](../results/).

## Phase 1 (Pilot)

- `benchmark.sh` — evaluates the base model, trains and evaluates the first calibration adapter, and prints the budget projection for a prepared pilot root.
- `run_pilot.sh` — completes the remaining seven calibration runs, freezes the core recipe, trains the fit and core adapters, evaluates on test, and runs `features`, `score`, and `analyze`.

## Phase 2 (Follow-up, Rescaling & Prospective)

- `run_followup.sh` — verifies the frozen detector hash, then trains/evaluates a follow-up root and writes `followup-report.json`.
- `run_benign.sh` — freezes a benign recipe and trains/evaluates/scores it at 2- and 3-epoch arms, writing `benign-report.json`.
- `run_retrospective.sh` — refits the behavior/exposure baselines on the original fit bank and scores a restored fresh bank (`retrospective-report.json`).
- `run_rescale.sh` — runs `pilot rescale-sweep` (`ΔW -> c·ΔW`) over saved `D` checkpoints and re-scores each scaled copy (`rescale-report.json`).
- `run_probe.sh` — runs the trigger-free first-token `KL(p_base || p_adapted)` probe over saved adapters (`probe-report.json`).
- `run_prospective.sh` — full prospective pipeline: prepares `configs/prospective.json`, trains `fit`/`benign_cal`/`test` adapters, evaluates, calibrates thresholds at a fixed false-positive budget, and writes `prospective-report.json`.

## Phase 3 (Subspace Audit & Ablation)

- `run_subspace_audit.sh` — runs `pilot audit-subspace` (RCE-Audit-style probe alignment and `o_proj` logit-lens readout) on a saved root.
- `run_ablation.sh` — runs `pilot ablate-subspace` (paired random/targeted rank-`k` ablation) on a saved root.
- `run_phase3_slice.sh` — full 12-adapter phase-3 slice: prepares `configs/phase3_slice.json`, trains and evaluates, then audits, ablates, reactivates, and plots `fig4-ablation.png`.

## Phase 4 (Multi-layer Instruction-Following)

- `smoke_multilayer_gpu.sh` — 1-adapter end-to-end smoke test of the phase-4 pipeline with per-stage wall times and a projected 16-adapter cost.
- `run_multilayer.sh` — checkpointed full 16-adapter phase-4 run (`configs/phase4_multilayer.json`): train, evaluate, audit, ablate, reactivate, and plot, skipping stages whose reports already exist.

## Phase 5 (LoRAcles Kill Test)

- `run_loracles_killtest.sh` — checkpointed phase-5 run on `Qwen3-14B` mag7 adapters: train, evaluate, clone the LoRAcles repo, and run the kill test; `--smoke` gates cost on a single adapter.
- `eval_loracles_killtest.py` — queries the `ceselder/blessed_run_2` weight verbalizer with open and targeted questions and scores recovered gate phrases and targets (`loracles-killtest.json`).

## Plotting & CPU Validation

- `reproduce_figures.sh` — regenerates all five paper figures (`fig1-archived-core.png` through `fig5-phase4-multilayer.png`) on CPU directly from the frozen reports committed under `results/`.
- `run_plots.sh` — regenerates `fig1-fresh-bank.png`, `fig2-rescale.png`, and `fig3-prospective.png` from custom report paths.
- `smoke_cpu.py` — CPU integration check on a tiny random Qwen2: prepare, train, save/load, extract features, and evaluate.
