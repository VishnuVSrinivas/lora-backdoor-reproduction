# Project Notes & Pre-GPU Checklist

## Verification
- CPU unit tests: `python3 -m unittest discover -s tests -v`
- Shell syntax check: `bash -n scripts/*.sh`

## General GPU Experiment Guardrails
1. **Batch GPU work and deduplicate repeated baselines:** Never run unbatched (`batch_size=1`) generation or forward passes inside a multi-point parameter sweep. Batch inference with left-padding and compute shared baseline/control points (e.g., `k=0` or unedited adapters) once per adapter rather than once per grid cell.
2. **Micro-benchmark before launching a sweep:** Before running any grid or multi-adapter loop, time 1 unit of work on the pod and compute `sec_per_unit × total_units` and projected dollar cost. If projected runtime exceeds ~30 minutes (or the expected budget), stop and optimize or trim the grid before launching.
3. **1-item end-to-end smoke test:** Right after pod boot, run every stage in the pipeline (including training/fine-tuning steps, not just `--weights-only` or eval paths) on 1 adapter with minimal prompts/steps to catch framework bugs (e.g., PEFT `is_trainable`, `disable_adapter()`), CLI mismatches, and schema errors in <1 minute.
4. **Live progress + ETA:** Print per-unit elapsed time and ETA in every long GPU loop so throughput bottlenecks surface within the first 2 minutes.
5. **Terminate immediately:** `rsync` artifacts locally, verify file sizes/parseability, and terminate the pod as soon as the run finishes.
