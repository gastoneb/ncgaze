#!/usr/bin/env bash
# Re-record the GIFs: pixi run -e docs demos [tape-name ...]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p docs/media
cp docs/geps_calgary.nc docs/demo/
if [[ ! -f docs/demo/weather.nc ]]; then python docs/weather_data.py docs/demo/weather.nc; fi

for tape in docs/tapes/[!_]*.tape; do
  name=$(basename "$tape" .tape)
  if [[ $# -gt 0 && ! " $* " =~ " $name " ]]; then continue; fi
  echo "recording $tape"
  vhs "$tape"
  if [[ $name == interactive ]]; then  # full-colour maps: fewer colours, for a smaller file
    ffmpeg -v error -y -i docs/media/$name.gif -filter_complex \
      "fps=12,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
      docs/demo/$name.gif
    mv docs/demo/$name.gif docs/media/$name.gif
  fi
done
