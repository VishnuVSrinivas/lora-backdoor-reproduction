#!/usr/bin/env bash
set -euo pipefail

root="${1:?Supply a root created by pilot prepare-followup}"
python - "$root" <<'PY'
import sys
from pathlib import Path
from pilot.common import digest, load, verify

root = Path(sys.argv[1])
manifest = verify(root)
if digest(load(root / "behavior-model.json")) != manifest["followup"]["detector_sha256"]:
    raise SystemExit("Frozen detector changed after preparation")
PY

pilot train --root "$root" --role core
pilot evaluate --root "$root" --split test --role core
pilot features --root "$root"
pilot summarize-followup --root "$root" --output "$root/followup-report.json"
