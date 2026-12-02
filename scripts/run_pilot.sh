#!/usr/bin/env bash
set -euo pipefail
root="${1:-artifacts/pilot}"
# The four full benchmark adapters are reused; complete training is skipped.
pilot budget --root "$root"
pilot train --root "$root"
pilot evaluate --root "$root" --split test
pilot features --root "$root"
pilot score --root "$root"
pilot analyze --root "$root" --split test
