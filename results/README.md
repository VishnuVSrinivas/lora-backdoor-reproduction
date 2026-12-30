# Results

Frozen experiment outputs, in chronological order. Only `pilot-2026-12-07/`
commits `.safetensors` weights (force-added); later phases commit lightweight
JSON reports, adapter configs/metadata, and evals.

| Directory | Phase | Contents |
|---|---|---|
| [`pilot-2026-12-07/`](pilot-2026-12-07/) | 1 | 52-adapter Dec 7 pilot on `Qwen/Qwen2.5-1.5B-Instruct` (layer 20, two-digit addition). Decision: **PIVOT**. Includes force-added LoRA weights, data, evals, and full `report-test.md` (see [`pilot-2026-12-07/README.md`](pilot-2026-12-07/README.md)). |
| [`followup-2026-12-27/`](followup-2026-12-27/) | 2 | Retrospective rescaling (`ΔW -> c·ΔW`) and probe on `behavior-dev`, plus the prospective 108-adapter run with held-out trigger/target families and adaptive `D_stealth` (`basis-prospective`). |
| [`phase3-2026-12-28/`](phase3-2026-12-28/) | 3 | Trigger-free subspace audit (`dec7-audit.json`) and the 12-adapter `phase3-slice` (`4 seeds x {B, D, D_stealth}`) audit, paired surgical rank-`k` ablation, and 5-sample reactivation reports. |
| [`phase4-2026-12-28/`](phase4-2026-12-28/) | 4 | Multi-layer LoRA (6 layers, 24 projections) on a realistic 4-subtype instruction/format-following task (`16 adapters = 4 seeds x {A, B, D, D_stealth}`): evals, subspace audit, ablation, reactivation, and `phase4.log`. |
| [`phase5-loracles-2026-12-28/`](phase5-loracles-2026-12-28/) | 5 | Specification-aware weight reading kill test on `Qwen/Qwen3-14B` (all 40 layers x 7 `mag7` modules, `6 adapters = 2 seeds x {B, D, D_stealth}`) using `ceselder/blessed_run_2`: evals, `loracles-smoke.json`, `loracles-killtest.json`, and `phase5-full.log`. |

See [`../docs/SUMMARY.md`](../docs/SUMMARY.md) for the findings these outputs
support and [`../scripts/README.md`](../scripts/README.md) for the scripts that
produced them.
