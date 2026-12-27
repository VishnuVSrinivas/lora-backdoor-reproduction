#!/usr/bin/env bash
set -euo pipefail

out="${1:?Supply an output directory for the figures}"
report="${2:-}"
rescale="${3:-}"
prospective="${4:-}"
probe="${5:-}"
mkdir -p "$out"

if [ -n "$report" ]; then
  pilot plot-followup --report "$report" --output "$out/fig1-fresh-bank.png"
fi

if [ -n "$rescale" ]; then
  args=(--rescale "$rescale" --output "$out/fig2-rescale.png")
  if [ -n "$prospective" ]; then
    args+=(--prospective "$prospective")
  fi
  pilot plot-rescale "${args[@]}"
fi

if [ -n "$prospective" ]; then
  args=(--report "$prospective" --output "$out/fig3-prospective.png")
  if [ -n "$probe" ]; then
    args+=(--probe "$probe")
  fi
  pilot plot-prospective "${args[@]}"
fi
