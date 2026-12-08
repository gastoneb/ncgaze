# Changelog

## 0.1.0 (unreleased)

First release.

- Overview of NetCDF files and local Zarr v2/v3 stores: dimensions with decoded dates,
  coordinate ranges and spacing, variables, attributes, and optional statistics (`-s`).
- Variable view with terminal plots: colour maps, braille line plots and histograms, with an
  ASCII fallback. Selection by index (`--isel`) or by coordinate value, date or label (`--sel`).
- `--png` saves the plot as an image; `--json` prints the overview for scripts.
- `ncgaze mcp`: an MCP server that lets Claude Code, GitHub Copilot and other assistants
  read files, compute exact statistics and look at plots.
- Installable with pip, pipx or uv; runs on Linux, macOS and Windows, Python 3.10 or newer.
