#!/usr/bin/env bash
set -euo pipefail

root="${1:?Supply an experiment root with saved adapters}"
output="${2:?Supply an output JSON path}"

pilot ablate-subspace --root "$root" --output "$output" "${@:3}"
