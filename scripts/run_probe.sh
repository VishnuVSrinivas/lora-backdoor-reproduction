#!/usr/bin/env bash
set -euo pipefail

root="${1:?Supply an experiment root with saved checkpoints}"
output="${2:-$root/probe-report.json}"

pilot probe --root "$root" --output "$output" "${@:3}"
