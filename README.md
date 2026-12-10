# ncgaze

[![PyPI](https://img.shields.io/pypi/v/ncgaze?cacheSeconds=3600)](https://pypi.org/project/ncgaze/)
[![CI](https://github.com/gastoneb/ncgaze/actions/workflows/ci.yml/badge.svg)](https://github.com/gastoneb/ncgaze/actions/workflows/ci.yml)

**See what's inside a NetCDF, Zarr, GRIB or HDF5 file in seconds, without leaving the terminal.**

![ncgaze -i: zoom in, step through days, jump to a date, switch variable](docs/media/interactive.gif)

```
uvx ncgaze data.nc          # try it now: nothing to install
```

- **The whole file at a glance.** Dimensions with decoded dates, ranges and spacing,
  variables with units and descriptions, and with `-s`, statistics for every variable.
- **Maps and plots in the terminal.** Colour maps, line plots and histograms that work over
  SSH on an HPC login node, with no display.
- **Explore with the keyboard.** `-i` pans, zooms and steps through time. Each frame reads
  only what is on screen, so a large file stays fast.
- **Select by meaning, not index.** `--sel time=2023-07-15`, `--sel lat=20..75`,
  `--sel station="Cedar Creek"`.
- **NetCDF, Zarr, GRIB and HDF5,** local or in the cloud (`s3://`, `gs://`, `https://`,
  OPeNDAP).
- **Your coding agent can see your data.** `ncgaze mcp` gives Claude Code, Copilot and other
  MCP clients the same tools, real plots included.

![ncgaze demo.nc -s: the overview of a file, with statistics](docs/media/overview.gif)

## Install

Try it without installing anything, with [uv](https://docs.astral.sh/uv/) or
[pipx](https://pipx.pypa.io):

```
uvx ncgaze data.nc
pipx run ncgaze data.nc
```

Or install the `ncgaze` command:

```
uv tool install ncgaze       # or: pipx install ncgaze, or: pip install ncgaze
```

No compiler or system library is needed: the netCDF4 and ecCodes wheels include them. ncgaze
runs on Linux, macOS and Windows with Python 3.10 or newer. Optional extras add Zarr
stores (`zarr`), Zarr stores in the cloud (`remote`, Python 3.11 or newer), the MCP server
(`mcp`) and PNG output (`png`): for example `uv tool install 'ncgaze[zarr,mcp]'`, or
`uvx --from 'ncgaze[zarr]' ncgaze store.zarr`. (Zarr support on Python 3.15 waits on wheels
from numcodecs, a zarr dependency.)

## Quick start

```
ncgaze data.nc                      # overview: dimensions, coordinates, variables, attributes
ncgaze data.nc -s                   # ... plus min / max / mean / std / % missing per variable
ncgaze data.nc tas                  # one variable in detail, plus a colour map
ncgaze data.nc tas -i               # explore it full-screen: pan, zoom, step through time
ncgaze store.zarr                   # Zarr v2 and v3 stores work the same way
ncgaze s3://bucket/store.zarr       # ... also in the cloud (s3://, gs://, https://)
ncgaze data.nc --json               # the overview as JSON, for scripts
ncgaze mcp                          # tools for Claude Code, Copilot, ... (optional)
```

`--json` output is strict JSON (NaN becomes `null`), ready for `jq` and scripts.

## Interactive maps

`-i` opens a map full-screen to explore with the keyboard. The main keys are listed under the
status bar, and `?` shows them all.

```
ncgaze era5.nc t2m -i
ncgaze heads.nc head -i --sel time=2001-07-01    # start on a given day
```

| key | action |
|---|---|
| arrows, `w` `a` `s` `d` | pan |
| `+` `-` | zoom in, out |
| `[` `]`, `{` `}` | previous or next layer (time, level, ensemble member), or ten at a time |
| `Tab` | choose which dimension `[` `]` step through |
| `g` | go to a value of that dimension: a date, a level, or `#12` for the 12th |
| `v` | show another variable (keeps the day, level and zoom when they apply) |
| `f` | freeze the colour scale at what is shown, or free it (frozen by default, so layers compare like with like) |
| `c`, `r` | next colour map; robust colour scale (2nd to 98th percentile) |
| `p` | save what is shown as a PNG (needs the `png` extra) |
| `0` | back to the whole map |
| `?`, `q` | help, quit |

Each frame reads only what is on screen: zoomed out, a thinned whole map; zoomed in, a
small region at full resolution. Large files stay responsive, and zooming shows real detail.
Maps of mesh nodes zoom by region and always use every node.

## What it shows

**Overview**
- File format, size, and the headline global attributes.
- Dimensions, flagging unlimited ones. For each dimension: its coordinate range, decoded
  to dates for CF time axes, and its spacing (`Δ 0.25`, `1 day`, `monthly`, `irregular`).
  Dimensions labelled by names, such as stations, show the names. Dimensions without a
  coordinate variable name the latitude/longitude variables along them, such as the 2-D
  `lat_rho`/`lon_rho` of a curvilinear ocean grid or the cell centres of a mesh.
- Variables with dimensions, shape, type and units. CF auxiliary variables (bounds,
  `coordinates`, `grid_mapping`, `formula_terms` coefficients) and UGRID mesh variables
  (topology, node coordinates, connectivity) are tagged `aux`. Nested groups are shown
  recursively.
- `-s` reads every variable block by block (memory stays bounded) for statistics, showing
  how far it has got.

**Variable view** (`ncgaze FILE VAR`; add `-P` to show only the plot)
- Attributes, chunking and compression, and statistics.
- A plot chosen by how many dimensions are left after selection:
  - 0 → the value
  - 1 → a braille line plot
  - ensemble members and one other dimension → a spaghetti plot: a thin line per member, and
    their mean in bold
  - 2 or more → a colour map, north up, with square grid cells (stretched when the array is
    very elongated)
- Curvilinear grids are drawn in index space, not reprojected: the title gives the ranges
  of the 2-D latitude and longitude over the plotted region, and north is up when the 2-D
  latitude shows which way that is. The variable details list the 2-D coordinates with
  their ranges.
- Values on the nodes or cells of an unstructured mesh are drawn as a map when the mesh
  dimension has 1-D x/y or latitude/longitude coordinates and at least 1000 points: each
  terminal cell shows the mean of the points in it, and the PNG draws every point. Other
  dimensions (time, level) are fixed at their first index. Fewer points, such as a set of
  stations, are mapped with `--plot map`.
- A selection that cuts across the file's chunking, such as one day from a file chunked
  for time series, gets a note before the read saying how much it has to read, and why.
- `--plot hist` draws a histogram instead.

**Ensembles.** At one place, every member of a forecast is a line:

```
ncgaze forecast.nc t2m --sel lat=51,lon=-114
ncgaze geps.grib2 pf/t2m --sel latitude=51,longitude=-114 --png calgary.png
```

The ensemble dimension is recognised by its name (`member`, `realization`, `number`, ...) or by
CF's `standard_name = "realization"`. `--plot spaghetti` draws lines for any other dimension,
such as stations. Forecast centres often publish one GRIB file per lead time: join them first
(`cat *.grib2 > geps.grib2`). cfgrib keeps the control run in its own group, `cf`, beside the
perturbed members, `pf`.

![maps](docs/media/map.gif)

## Selecting data

```
--isel time=-1                 by index (negative counts from the end)
--isel lat=10:20,lon=::2       index slices
--sel  time=2023-07-15         nearest coordinate value; dates follow the file's calendar
--sel  lat=40..60              inclusive coordinate range
--sel  time=2001-01..2001-12   date range; a partial end date covers its whole month, day or hour
--sel  time=2010..2014         whole years (a bare year is a date; write 2014.0 for a raw time value)
--sel  station="Cedar Creek"   by name, for dimensions labelled by a string variable
```

![series](docs/media/series.gif)

## Plot options

| option | effect |
|---|---|
| `-P`, `--plot-only` | skip the variable details |
| `--cmap auto\|viridis\|rdbu\|blues\|gray` | `auto` uses diverging `rdbu` centred on 0 when the data straddles zero |
| `--vmin`, `--vmax`, `--robust` | fix the colour scale, or scale to the 2nd–98th percentile |
| `--width`, `--height` | plot size (default: the terminal) |
| `--ascii`, `--color always\|never` | plain ASCII (automatic when piped or `NO_COLOR` is set), or force colour |
| `--png FILE` | also save the plot as a PNG image (needs the `png` extra) |

Very large selections are plotted from a strided read; the plot title says so.

## Zarr

Local Zarr v2 and v3 stores open through a small adapter over `zarr-python`. Dimensions
come from xarray's conventions (`_ARRAY_DIMENSIONS` in v2, `dimension_names` in v3), and
masking and unpacking follow netCDF4-python. Without dimension names, arrays get
`<name>_dim_<i>`.

![zarr](docs/media/zarr.gif)

### In the cloud, and OPeNDAP

With the `remote` extra, ncgaze reads public Zarr stores in the cloud, read-only and
anonymously:

```
ncgaze gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3   # ERA5
ncgaze s3://noaa-nwm-retrospective-2-1-zarr-pds/chrtout.zarr                  # US rivers
ncgaze https://example.org/data/store.zarr
```

`s3://` goes through s3fs, `https://` through fsspec and aiohttp, and `gs://` through
Google's public HTTPS endpoint, so no Google libraries are needed. An `https://` URL is read
as Zarr when its path contains `.zarr`, and as OPeNDAP otherwise. Without directory listings
(as on `gs://`), a store needs consolidated metadata; public stores have it. Remote stores
need zarr-python 3, which needs Python 3.11 or newer.

The overview reads only metadata and coordinates: ERA5's 277 variables and 1.3 million
hourly time steps take about a second. Data comes over the network, so ncgaze is careful
with it. Statistics are computed automatically only for variables under 2 million values,
`-s` won't download more than 100 million, and a read that would fetch more than 500 MB of
chunks (uncompressed) stops with an error. That catches, for example, a time series at one
point of a store chunked by time step, which needs every chunk in the store.

**OPeNDAP.** An OPeNDAP URL, such as a THREDDS `dodsC` link or `dap4://...`, opens through
netCDF4: the PyPI wheels and the conda-forge build both include DAP2 and DAP4. The same
limits on statistics apply. ncgaze asks for data in requests of at most 4 MB and retries a
refused request, because some servers cut off large responses and libnetcdf then returns
wrong values without an error (NOAA PSL's THREDDS does this above about 10 MB).

## GRIB and HDF5

GRIB files (editions 1 and 2) open through cfgrib and ecCodes, which map their messages to
dimensions such as time, step, level, latitude and longitude, with CF attributes. A `.grib`,
`.grb` or `.grib2` name is not needed: ncgaze recognises the format by its first bytes.

```
ncgaze gfs.t00z.pgrb2.0p25.f006                  # overview, one group per kind of level
ncgaze forecast.grib2 isobaricInhPa/t --sel isobaricInhPa=500
```

Forecast files often mix kinds of levels (surface, 2 m and 10 m above ground, pressure
levels) that do not fit together as one set of arrays. ncgaze splits them into groups named
after the level, such as `heightAboveGround_2` and `isobaricInhPa`, and never leaves a field
out. cfgrib usually writes an index file next to the GRIB file; ncgaze builds it in memory, so
it never writes into your data folders.

HDF5 files open through the NetCDF library. Files written by NetCDF itself look like any
NetCDF-4 file. Files written by other software (h5py, instruments, NASA products) have no
named dimensions, so they are numbered `phony_dim_0`, `phony_dim_1`, …: select along them
by index.

## Claude Code, Copilot and other MCP clients: `ncgaze mcp`

`ncgaze mcp` serves the same tools over the [Model Context Protocol](https://modelcontextprotocol.io),
so an assistant you already use can answer questions about your data. The assistant plans;
ncgaze computes every number. No API key needed beyond the assistant's own.

The tools, each taking a `path` so one server works for any file:
- `overview`: dimensions with decoded coordinate ranges, variables, attributes (shortened
  for files with many variables)
- `describe_variable`
- `stats`: also says where the minimum and maximum occur, with latitude and longitude on
  curvilinear grids and meshes
- `reduce`: mean, sum, etc. over chosen dimensions, such as a domain-mean time series
- `top_values`: the largest or smallest values, with their coordinates
- `plot`: returns a PNG image the model can look at, saves it to `~/.cache/ncgaze/plots/`
  (or a path you name), and includes an ASCII version for text-only models and terminals

All tools except `plot` are read-only, and `plot` never replaces an existing file unless the
call passes `overwrite: true`. No tool silently subsamples: a selection too large to compute
exactly is refused with a hint to narrow it, and errors come back as messages the model can
act on. The server tells the model to take every number from a tool result.

Means (and standard deviations) over latitude are area-weighted: by the cell areas a variable's
CF `cell_measures` attribute names, or else by cos(latitude), so a global mean is not biased
toward the poles. Each result says which weighting it used; `weights: "none"` gives plain
averages over grid points. Sums, minima, maxima and medians are never weighted.

Seeing the plot matters. Asked to map January temperature over North America in the demo
file and describe only what it could see, Claude Code (via this server) answered:

> The North American continent stands out clearly in blue and dark blue against oceans that
> shade from green to bright yellow. [...] I can pick out [...] the Gulf of Mexico as a bright
> yellow bulge at the bottom centre [...] and Hudson Bay as a large green patch well inside
> the cold blue land. One thing looks off: Hudson Bay comes out nearly as warm as the open
> ocean, but in mid-January it would normally be frozen and cold.

It was right: the demo's synthetic temperature has no sea ice. The statistics alone wouldn't
have shown that.

![plot returned to Claude Code](docs/media/mcp-plot.png)

No separate install is needed: the client starts the server through `uvx`, which fetches
ncgaze the first time (a few seconds) and reuses it afterwards.

**Claude Code**

```
claude mcp add ncgaze -- uvx --from 'ncgaze[mcp]' ncgaze mcp
```

**GitHub Copilot in VS Code** (agent mode): add `.vscode/mcp.json` to your workspace.

```json
{
  "servers": {
    "ncgaze": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "ncgaze[mcp]", "ncgaze", "mcp"]
    }
  }
}
```

Other clients (Copilot CLI, Claude Desktop, Cursor) take the same command over stdio. If
you installed ncgaze with the `mcp` extra, `ncgaze mcp` works in place of the `uvx` command.
Relative paths in questions resolve against the server's working directory, which is
normally the folder the client was started in.

**Fully local, with Ollama.** Any MCP client that can use a local model works, and nothing
leaves your machine. Ollama can start Claude Code (or Copilot CLI, VS Code, Codex and others)
on a local model, and the `ncgaze` registration above carries over:

```
ollama launch claude --model qwen3:8b
```

Lighter clients such as [ollmcp](https://github.com/jonigl/mcp-client-for-ollama) also work.
Small local models are much weaker at choosing tools than hosted ones, and Claude Code's long
prompt is slow to process without a GPU. In a test on a CPU, Claude Code on `qwen3:8b` called
the ncgaze tools and reported their numbers correctly, but took 11 minutes and answered about
the wrong variable. Use the largest model your hardware runs comfortably.

## How it compares

| | `ncdump` / NCO | CDO | ncview | Panoply | xarray | **ncgaze** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Works over plain SSH, no display | ✓ | ✓ | – | – | ~ | ✓ |
| Coordinate ranges and decoded dates at a glance | – | ✓ | ~ | ~ | ✓ | ✓ |
| Statistics per variable | ~ | ✓ | ~ | – | ✓ | ✓ |
| Plots | – | – | ✓ | ✓ | ✓ | ✓ |
| Select by coordinate value | ✓ | ✓ | – | – | ✓ | ✓ |
| Pan, zoom and step through time interactively | – | – | ✓ | ✓ | ~ | ✓ |
| Reads GRIB | – | ✓ | – | ✓ | ~ | ✓ |
| No code to write | ✓ | ✓ | ✓ | ✓ | – | ✓ |
| Built-in MCP server for AI assistants | – | – | – | – | – | ✓ |

✓ yes, ~ partly, – no. ncview and Panoply are graphical: they need X forwarding or a copy of
the file on your desktop, and show coordinates and the data range only for the slice on
screen. NCO computes statistics one operator at a time (`ncwa`, `ncap2`). xarray's text
summary works in a terminal, but its plots need a display or a notebook, and every look
means writing code.

## Develop

The development environments use [pixi](https://pixi.sh), with the native NetCDF/HDF5
libraries from conda-forge:

```
pixi run ncgaze data.nc
pixi run -e test test                 # test suite
pixi run -e lint lint                 # ruff lint and format check (`format` to fix)
uvx pre-commit install                # run the same checks before each commit
pixi run -e mcp ncgaze mcp            # the MCP server (adds mcp and matplotlib)
pixi run -e docs demos                # re-record the GIFs (VHS); demos map to record one tape
```

Or with pip: `pip install -e '.[test,zarr,mcp,remote]'`, then `pytest`. The tests read Zarr
over HTTP from a local server; `pytest -m network` also tries real public stores.

CI runs the lint, the pixi environment, a plain pip install at Python 3.10 and 3.14 on Linux,
macOS and Windows, and a package build. To release, bump `__version__` in
`src/ncgaze/__init__.py` and push a matching tag (`git tag v0.2.0 && git push --tags`): the
release workflow tests the built wheel and publishes it to PyPI.

The GIFs come from `docs/tapes/*.tape`, recorded with [VHS](https://github.com/charmbracelet/vhs)
against a dataset from `docs/demo_data.py`: real land, sea and elevation (the SRTM15+ relief,
[Tozer et al., 2019](https://doi.org/10.1029/2019EA000658), downloaded once as GMT's 1.4 MB
`earth_relief_15m` grid) under a synthetic daily temperature and synthetic river gauges.

## License

Apache-2.0; see [LICENSE](LICENSE).
