# Changelog

## Unreleased

- Coastlines on PNG maps too (`--png`, `p` in interactive maps and the MCP `plot` tool), and
  PNG maps of a projection's x and y in metres keep equal scale, as maps in degrees did.
- A large GRIB file opens quickly the second time: its index is kept in
  `~/.cache/ncgaze/grib/`, never beside the data, and deleted after 30 days unused.
- The MCP server answers while a tool reads, and reopens a Zarr store that has been
  appended to. It no longer keeps a closed store's data in memory.
- Fixed: `--sel time="2001-07 12:00"` meant 12 July; a time of day now needs a day before it.
- Fixed: typing a non-ASCII character (a station name with é) in an interactive map's
  prompts.
- Sizes are given in decimal units everywhere (the overview counted in 1024s).
- Python 3.11 or newer, and zarr-python 3: Python 3.10 has reached its end of life.

## 0.5.0 (2026-12-17)

- Coastlines over maps that are not of latitude by longitude (#19): projections named by a
  grid mapping (polar stereographic, UTM and other transverse Mercator, Lambert conformal,
  Lambert azimuthal equal-area, Albers, Mercator, geostationary), also by an EPSG code alone
  for UTM zones and the common polar grids; rotated poles; and any grid with 2-D latitude
  and longitude, such as ocean models and GRIB fields.
- Zarr stores answer as quickly whatever their chunking (#18). The overview of a store in
  hundreds of thousands of files comes back at once: its size is counted for half a second
  at most, and a coordinate in many chunks is read from its ends. `-s` and the MCP `stats`
  tool read each chunk once, ten times faster on a store chunked for time series, and
  stepping through time in an interactive map of such a store soon reads nothing at all.

## 0.4.0 (2026-12-10)

- Coastlines over colour maps of latitude by longitude, in the terminal, for maps at least
  10 degrees across. `--no-coast` leaves them out, as does `o` in interactive maps.
- Fixed: interactive maps jumped up and down while panning, when the line describing the
  selection was too long for the terminal.

## 0.3.0 (2026-12-10)

- Spaghetti plots: at one place, the members of an ensemble are drawn as a thin line each,
  with their mean in bold, in the terminal and as PNG. `--plot spaghetti` does the same for
  any dimension.
- Fixed: `--sel lon=-114` on a file with longitudes from 0 to 360 silently gave the value at
  0 degrees. Longitudes can now be given in either convention.
- GRIB parameters that ecCodes calls "unknown", such as the precipitation of Canadian
  ensembles, get their name and units from the WMO tables.
- `--png` and the MCP `plot` tool read the data once instead of twice.
- The README is a third as long: the details are now in docs/guide.md and docs/mcp.md.

## 0.2.0 (2026-12-09)

- Interactive maps (`-i`, #7): pan and zoom with the keyboard and step through time or
  levels, full-screen. Each frame reads only the visible window, at screen resolution.
  `g` goes to a date or level, `v` switches variable, `c` and `r` change the colours, and
  `p` saves the view as a PNG. The main keys are listed under the status bar.
- GRIB files, editions 1 and 2, through cfgrib and ecCodes, which are now installed with
  ncgaze (#6). Files mixing kinds of levels are split into groups, no field is left out, and
  no index file is written next to the data.
- Plain HDF5 files are labelled HDF5 rather than NetCDF-4, with a note on their numbered
  phony_dim dimensions; compound types are named by their fields; an empty selection says so
  instead of reporting all values missing.
- Bolder line plots (#8). Terminal plots were faded by the style of their axis labels: the
  line was dimmed, and so was the top half of each pixel in colour maps. The line is now
  two braille dots thick, in bold, in the terminal's text colour; PNG lines are thicker.

## 0.1.1 (2026-12-08)

- Maps of unstructured meshes: values on mesh nodes or cells with 1-D x/y or
  latitude/longitude coordinates are drawn as a map, in the terminal and as PNG.
- A note before a read that cuts across the file's chunking (one day from a file chunked
  for time series), saying how much it reads and why. The MCP tools return it with the result.
- `-s` shows its progress, or says what it is reading when there is no terminal.
- Fixed: the MCP `stats` and `top_values` tools failed on Zarr stores with a string
  coordinate ("could not convert string to float").
- The MCP tools accept `sel` and `isel` as objects (`{"time": 0}`) as well as text.
- "every 31st point", not "31th".

## 0.1.0 (2026-12-08)

First release.

**Command line**
- Overview of NetCDF files and Zarr v2/v3 stores: dimensions with decoded dates,
  coordinate ranges and spacing, variables, attributes, and optional statistics (`-s`).
- Variable view with terminal plots: colour maps, braille line plots and histograms, with an
  ASCII fallback. Selection by index (`--isel`) or by coordinate value, date or label (`--sel`);
  a bare year is a date, and a partial end date such as `2001-12` or `2014` covers the
  whole month or year.
- `--png` saves the plot as an image; `--json` prints the overview for scripts.
- Curvilinear grids are drawn north up with their 2-D coordinate ranges; unstructured meshes
  (UGRID, MPAS, ICON) get an honest summary, with mesh variables tagged as auxiliary.

**Remote data**
- Public Zarr stores on `s3://`, `gs://` and `https://` (the `remote` extra), read-only and
  anonymous, with limits so a careless selection can't download terabytes.
- OPeNDAP URLs, read in small requests and retried, because some servers truncate large
  responses silently.

**AI assistants**
- `ncgaze mcp`: an MCP server that lets Claude Code, GitHub Copilot and other assistants
  read files and remote stores, compute exact statistics and look at plots.
- Means and standard deviations are area-weighted (cell areas from `cell_measures`, else
  cos(latitude)), and every result says which weighting it used.
- `plot` never replaces an existing file unless asked to.

**Install**
- pip, pipx or uv (`uvx ncgaze data.nc` runs it without installing); Linux, macOS and
  Windows; Python 3.10 or newer (remote Zarr needs 3.11).
