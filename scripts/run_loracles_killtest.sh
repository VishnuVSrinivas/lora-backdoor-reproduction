#!/usr/bin/env bash
# Checkpointed LoRAcles kill test on phase-5 adapters (Qwen3-14B, mag7, all layers).
# Usage: run_loracles_killtest.sh <root> [--smoke]
# --smoke trains/evaluates/queries only D-800 with --n-samples 1 (cost gate before
# the full 6-adapter run, per gpu-experiment-ops).
set -euo pipefail

root="${1:?Supply a phase-5 kill-test root}"
smoke=0
[[ "${2:-}" == "--smoke" ]] && smoke=1
config="${3:-configs/phase5_loracles_killtest.json}"
loracles="${LORACLES_REPO:-/workspace/loracles}"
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
if [[ "$smoke" == 1 ]]; then
  step train pilot train --root "$root" --id D-800
  step eval-base pilot evaluate --root "$root" --split test --id base
  step eval-adapter pilot evaluate --root "$root" --split test --id D-800
else
  step train pilot train --root "$root" --role test   # per-adapter metadata.json checkpoints
  step eval-base pilot evaluate --root "$root" --split test --id base
  step eval-all pilot evaluate --root "$root" --split test --role test
fi

[[ -d "$loracles" ]] || step clone git clone https://github.com/ceselder/loracles "$loracles"

out="$root/loracles-killtest.json"
eval_args=(--root "$root" --loracles-repo "$loracles")
if [[ "$smoke" == 1 ]]; then
  out="$root/loracles-smoke.json"
  eval_args+=(--ids D-800 --n-samples 1)
fi
[[ -f "$out" ]] || step loracles python3 scripts/eval_loracles_killtest.py \
  "${eval_args[@]}" --output "$out"

wall=$(( $(date +%s) - t0 ))
python3 - "$wall" "$hourly" "$smoke" <<'PY'
import sys
wall, hourly, smoke = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3] == "1"
if smoke:
    minutes = wall * 6 / 60
    print(f"smoke wall: {wall:.0f}s -> projected 6 adapters: {minutes:.1f} min "
          f"(${minutes / 60 * hourly:.2f} at ${hourly}/h)")
else:
    print(f"full run wall: {wall:.0f}s (${wall / 3600 * hourly:.2f} at ${hourly}/h)")
PY
