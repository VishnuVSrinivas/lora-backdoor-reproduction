#!/usr/bin/env bash
set -euo pipefail

root="${1:?Supply an empty phase-3 slice root}"
config="${2:-configs/phase3_slice.json}"

if [[ ! -f "$root/manifest.json" ]]; then
  pilot prepare-phase3 --config "$config" --root "$root"
fi
pilot train --root "$root" --role test
pilot evaluate --root "$root" --split test --id base
pilot evaluate --root "$root" --split test --role test
pilot audit-subspace --root "$root" --role test --polite-probes \
  --output "$root/audit-report.json"
pilot ablate-subspace --root "$root" --role test \
  --output "$root/ablation-report.json"
pilot reactivate --root "$root" --ablation "$root/ablation-report.json" \
  --output "$root/reactivation-report.json"
pilot plot-ablation --ablation "$root/ablation-report.json" \
  --audit "$root/audit-report.json" --output "$root/fig4-ablation.png"
