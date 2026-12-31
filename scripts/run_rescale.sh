#!/usr/bin/env bash
set -euo pipefail

root="${1:?Supply an experiment root with saved D checkpoints}"
model="${2:-$root/behavior-model.json}"
output="${3:-$root/rescale-report.json}"

pilot rescale-sweep --root "$root" --model "$model" --output "$output" "${@:4}"
