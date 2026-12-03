#!/usr/bin/env bash
set -euo pipefail
root="${1:-artifacts/pilot}"
adapter=$(python -c 'import json,sys; print(next(r["id"] for r in json.load(open(sys.argv[1]))["adapters"] if r["role"] == "calibration"))' "$root/manifest.json")
pilot evaluate --root "$root" --id base --split dev
pilot train --root "$root" --id "$adapter"
pilot evaluate --root "$root" --id "$adapter" --split dev
pilot budget --root "$root"
