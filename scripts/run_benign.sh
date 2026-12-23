#!/usr/bin/env bash
set -euo pipefail

root="${1:?Supply a root created by pilot prepare-benign}"
python - "$root" <<'PY'
import sys
from pathlib import Path
from pilot.benign import frozen_benign

frozen_benign(Path(sys.argv[1]))
PY

for epochs in 2 3; do
  arm="$root/epoch-$epochs"
  pilot train --root "$arm" --role core
  pilot evaluate --root "$arm" --role core --split test
  pilot features --root "$arm"
done

pilot summarize-benign --root "$root" --output "$root/benign-report.json"
