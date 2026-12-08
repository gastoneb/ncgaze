#!/usr/bin/env bash
# Re-record the README GIFs: pixi run -e docs demos [tape-name ...]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p docs/media

for tape in docs/tapes/[!_]*.tape; do
  name=$(basename "$tape" .tape)
  if [[ $# -gt 0 && ! " $* " =~ " $name " ]]; then continue; fi
  echo "recording $tape"
  vhs "$tape"
done
