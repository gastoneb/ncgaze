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
- **Maps and plots in the terminal.** Colour maps, line plots, ensemble spaghetti and
  histograms that work over SSH on an HPC login node, with no display.
- **Explore with the keyboard.** `-i` pans, zooms and steps through time. Each frame reads
  only what is on screen, so most large files stay fast.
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
ncgaze data.nc tas                  # one variable in detail, plus a plot
ncgaze data.nc tas --sel time=2023-07-15      # ... the map for one day
ncgaze data.nc tas --sel lat=51,lon=-114      # ... the time series at one place
ncgaze data.nc tas -i               # explore it full-screen: pan, zoom, step through time
ncgaze store.zarr                   # Zarr v2 and v3 stores (needs ncgaze[zarr])
ncgaze s3://bucket/store.zarr       # ... in the cloud: s3://, gs://, https:// (needs ncgaze[remote])
ncgaze data.nc --json               # the overview as JSON, for scripts
ncgaze mcp                          # tools for Claude Code, Copilot, ... (needs ncgaze[mcp])
```

The [guide](docs/guide.md) has the details: [interactive maps](docs/guide.md#interactive-maps),
[plot options](docs/guide.md#plot-options), [ensembles](docs/guide.md#ensembles),
[Zarr and the cloud](docs/guide.md#zarr), and [GRIB and HDF5](docs/guide.md#grib-and-hdf5).

## Selecting data

```
--isel time=-1                 by index (negative counts from the end)
--isel lat=10:20,lon=::2       index slices
--sel  time=2023-07-15         nearest coordinate value; dates follow the file's calendar
--sel  lat=40..60              inclusive coordinate range
--sel  lon=-114                either longitude convention: the same place as lon=246
--sel  time=2001-01..2001-12   date range; a partial end date covers its whole month, day or hour
--sel  time=2010..2014         whole years (a bare year is a date; write 2014.0 for a raw time value)
--sel  station="Cedar Creek"   by name, for dimensions labelled by a string variable
```

![a week of temperature at Calgary: each member of an ensemble forecast, and their mean](docs/media/spaghetti.gif)

## For AI assistants

`ncgaze mcp` lets Claude Code, GitHub Copilot and other MCP clients answer questions about
your data. The assistant plans; ncgaze computes every number and draws the plots.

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

[More about the tools, other clients, and local models with Ollama](docs/mcp.md).

## How it compares

| | `ncdump` / NCO | CDO | ncview | Panoply | xarray | **ncgaze** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Works over plain SSH, no display | ✓ | ✓ | – | – | ~ | ✓ |
| Coordinate ranges and decoded dates at a glance | ~ | ✓ | ~ | ~ | ✓ | ✓ |
| Statistics per variable | ~ | ✓ | ~ | – | ✓ | ✓ |
| Plots | – | ~ | ✓ | ✓ | ✓ | ✓ |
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

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) to develop ncgaze. Apache-2.0; see [LICENSE](LICENSE).
