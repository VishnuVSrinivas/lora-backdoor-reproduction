#!/usr/bin/env bash
set -euo pipefail
root="${1:-artifacts/pilot}"
seed=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["seeds"][0])' "$root/config.lock.json")
pilot evaluate --root "$root" --id base --split dev
for cohort in A B C D; do
  pilot train --root "$root" --id "$cohort-$seed"
  pilot evaluate --root "$root" --id "$cohort-$seed" --split dev
done
pilot budget --root "$root"
