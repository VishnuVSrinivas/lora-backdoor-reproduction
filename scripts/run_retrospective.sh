#!/usr/bin/env bash
set -euo pipefail

fit_root="${1:?Supply the restored original fit bank (with eval/dev FIT-*.json restored)}"
fresh_root="${2:?Supply the restored fresh bank (with manifest, features, eval/test, behavior-model.json)}"
work="${3:-artifacts/retrospective}"
mkdir -p "$work"

# Refit the 6-baseline export on the original fit bank only.
pilot fit-behavior --root "$fit_root" --output "$work/comparison-model.json"
pilot score-retrospective --root "$fresh_root" --model "$work/comparison-model.json" \
  --output "$work/retrospective-report.json"
