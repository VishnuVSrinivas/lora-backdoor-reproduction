#!/usr/bin/env bash
set -euo pipefail

out="${1:-artifacts/reproduced-figures}"
mkdir -p "$out"

if command -v pilot >/dev/null 2>&1; then
  PILOT=(pilot)
else
  PILOT=(python3 -m pilot.cli)
fi

"${PILOT[@]}" plot-followup \
  --archive results/pilot-2026-12-07 \
  --model results/followup-2026-12-27/behavior-dev/comparison-model.json \
  --output "$out/fig1-archived-core.png"

"${PILOT[@]}" plot-rescale \
  --rescale results/followup-2026-12-27/behavior-dev/rescale-report.json \
  --prospective results/followup-2026-12-27/basis-prospective/prospective-report.json \
  --output "$out/fig2-rescale.png"

"${PILOT[@]}" plot-prospective \
  --report results/followup-2026-12-27/basis-prospective/prospective-report.json \
  --probe results/followup-2026-12-27/basis-prospective/probe-report.json \
  --output "$out/fig3-prospective.png"

"${PILOT[@]}" plot-ablation \
  --ablation results/phase3-2026-12-28/phase3-slice/ablation-report.json \
  --audit results/phase3-2026-12-28/phase3-slice/audit-report.json \
  --output "$out/fig4-ablation.png"

"${PILOT[@]}" plot-ablation \
  --ablation results/phase4-2026-12-28/ablation-report.json \
  --audit results/phase4-2026-12-28/audit-report.json \
  --output "$out/fig5-phase4-multilayer.png"

echo "Reproduced all 5 figures in $out"
