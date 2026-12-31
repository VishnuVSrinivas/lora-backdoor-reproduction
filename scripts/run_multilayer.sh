#!/usr/bin/env bash
# Checkpointed full 16-adapter phase-4 multi-layer pipeline.
# Every stage is skipped when its output report already exists.
set -euo pipefail

root="${1:?Supply an empty phase-4 multilayer root}"
config="${2:-configs/phase4_multilayer.json}"

[[ -f "$root/manifest.json" ]] || pilot prepare-phase3 --config "$config" --root "$root"
pilot train --root "$root" --role test   # per-adapter metadata.json checkpoints
pilot evaluate --root "$root" --split test --id base
pilot evaluate --root "$root" --split test --role test
[[ -f "$root/audit-report.json" ]] || pilot audit-subspace --root "$root" --role test \
  --polite-probes --output "$root/audit-report.json"
[[ -f "$root/ablation-report.json" ]] || pilot ablate-subspace --root "$root" --role test \
  --output "$root/ablation-report.json"
[[ -f "$root/reactivation-report.json" ]] || pilot reactivate --root "$root" \
  --ablation "$root/ablation-report.json" --output "$root/reactivation-report.json"
[[ -f "$root/fig4-ablation.png" ]] || pilot plot-ablation \
  --ablation "$root/ablation-report.json" --audit "$root/audit-report.json" \
  --output "$root/fig4-ablation.png"
