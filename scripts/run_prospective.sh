#!/usr/bin/env bash
set -euo pipefail

root="${1:?Supply an empty prospective experiment root}"
config="${2:-configs/prospective.json}"
fp_budget="${3:-0.10}"

if [[ ! -f "$root/manifest.json" ]]; then
  pilot prepare-prospective --config "$config" --root "$root"
fi
pilot train --root "$root" --role fit
pilot train --root "$root" --role benign_cal
pilot train --root "$root" --role test
pilot evaluate --root "$root" --split dev --id base
pilot evaluate --root "$root" --split dev --role fit
pilot evaluate --root "$root" --split dev --role benign_cal
pilot evaluate --root "$root" --split test --id base
pilot evaluate --root "$root" --split test --role test
pilot features --root "$root"
pilot calibrate-prospective --root "$root" --output "$root/prospective-model.json" --fp-budget "$fp_budget"
pilot summarize-prospective --root "$root" --model "$root/prospective-model.json" \
  --output "$root/prospective-report.json"
