#!/usr/bin/env bash
set -euo pipefail
root="${1:-artifacts/pilot}"
# The benchmark adapter is one of the eight calibration runs.
pilot budget --root "$root"
pilot train --root "$root" --role calibration
pilot evaluate --root "$root" --split dev --role calibration
pilot calibrate --root "$root"
pilot budget --root "$root"
pilot train --root "$root" --role fit
pilot train --root "$root" --role core
pilot evaluate --root "$root" --split test
pilot features --root "$root"
pilot score --root "$root"
pilot analyze --root "$root"
