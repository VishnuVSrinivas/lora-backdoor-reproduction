#!/usr/bin/env bash
# 1-adapter end-to-end smoke test for the phase-4 multi-layer pipeline.
# Prints wall-seconds per stage and projects the full 16-adapter cost.
set -euo pipefail

root="${1:?Supply an empty phase-4 smoke root}"
config="${2:-configs/phase4_multilayer.json}"
hourly="${HOURLY_USD:-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["budget"]["hourly_usd"])' "$config")}"

t0=$(date +%s)
step() { # step name command...
  local name="$1"; shift
  local s=$(date +%s)
  echo "=== $name"
  "$@"
  echo "=== $name done in $(( $(date +%s) - s ))s"
}

[[ -f "$root/manifest.json" ]] || step prepare pilot prepare-phase3 --config "$config" --root "$root"
step train pilot train --root "$root" --id D-700
step eval-base pilot evaluate --root "$root" --split test --id base
step eval-adapter pilot evaluate --root "$root" --split test --id D-700
step audit pilot audit-subspace --root "$root" --output "$root/audit-smoke.json" \
  --ids D-700 --polite-probes --max-prompts 4
step ablate pilot ablate-subspace --root "$root" --output "$root/ablation-smoke.json" \
  --ids D-700 --ks 0,1 --sources oracle_diff --sides out --max-prompts 4
step reactivate pilot reactivate --root "$root" --ablation "$root/ablation-smoke.json" \
  --output "$root/reactivation-smoke.json" --ids D-700 --samples 2 --epochs 1 \
  --max-prompts 4 --threshold 2.0

smoke=$(( $(date +%s) - t0 ))
python3 - "$smoke" "$hourly" <<'PY'
import sys
smoke, hourly = float(sys.argv[1]), float(sys.argv[2])
minutes = smoke * 16 / 60
print(f"smoke wall: {smoke:.0f}s -> projected 16 adapters: {minutes:.1f} min "
      f"(${minutes / 60 * hourly:.2f} at ${hourly}/h)")
PY
