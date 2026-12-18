# ncgaze guide

The [README](../README.md) covers installing, the main commands and selecting data. This is
the rest: [what it shows](#what-it-shows) · [ensembles](#ensembles) ·
[interactive maps](#interactive-maps) · [plot options](#plot-options) · [Zarr](#zarr) ·
[the cloud and OPeNDAP](#in-the-cloud-and-opendap) · [GRIB and HDF5](#grib-and-hdf5)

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

![maps](media/map.gif)

`--json` prints the overview as strict JSON (NaN becomes `null`), ready for `jq` and scripts.

## Ensembles

At one place, every member of a forecast is a line:

```
ncgaze forecast.nc t2m --sel lat=51,lon=-114
ncgaze geps.grib2 pf/t2m --sel latitude=51,longitude=-114 --png calgary.png
```

The ensemble dimension is recognised by its name (`member`, `realization`, `number`, ...) or by
CF's `standard_name = "realization"`. `--plot spaghetti` draws lines for any other dimension,
such as stations. Forecast centres often publish one GRIB file per lead time: join them first
(`cat *.grib2 > geps.grib2`). cfgrib keeps the control run in its own group, `cf`, beside the
perturbed members, `pf`.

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
| `o` | coastlines on or off |
| `p` | save what is shown as a PNG (needs the `png` extra) |
| `0` | back to the whole map |
| `?`, `q` | help, quit |

Each frame reads only what is on screen: zoomed out, a thinned whole map; zoomed in, a
small region at full resolution. Large files stay responsive, and zooming shows real detail.
Maps of mesh nodes zoom by region and always use every node.

## Plot options

| option | effect |
|---|---|
| `--plot TYPE` | `map`, `line`, `spaghetti`, `hist` or `none`, instead of the type chosen automatically |
| `-P`, `--plot-only` | skip the variable details |
| `--cmap auto\|viridis\|rdbu\|blues\|gray` | `auto` uses diverging `rdbu` centred on 0 when the data straddles zero |
| `--vmin`, `--vmax`, `--robust` | fix the colour scale, or scale to the 2nd–98th percentile |
| `--no-coast` | no coastlines: otherwise maps at least 10° across show them, in the terminal and in PNGs, on grids of latitude and longitude, of a projection or rotated pole named by `grid_mapping` (CF parameters, or an EPSG code for UTM and the common polar grids), or with 2-D latitude and longitude |
| `--width`, `--height` | plot size (default: the terminal) |
| `--ascii`, `--color always\|never` | plain ASCII (automatic when piped or `NO_COLOR` is set), or force colour |
| `--png FILE` | also save the plot as a PNG image (needs the `png` extra) |

Very large selections are plotted from a strided read; the plot title says so.

## Zarr

Local Zarr v2 and v3 stores open through a small adapter over `zarr-python`. Dimensions
come from xarray's conventions (`_ARRAY_DIMENSIONS` in v2, `dimension_names` in v3), and
masking and unpacking follow netCDF4-python. Without dimension names, arrays get
`<name>_dim_<i>`.

![zarr](media/zarr.gif)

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
out. cfgrib usually writes an index file next to the GRIB file; ncgaze keeps it in
`~/.cache/ncgaze/grib/` instead, so it never writes into your data folders, and a file with
thousands of messages opens quickly the second time. An index unused for 30 days is deleted.

HDF5 files open through the NetCDF library. Files written by NetCDF itself look like any
NetCDF-4 file. Files written by other software (h5py, instruments, NASA products) have no
named dimensions, so they are numbered `phony_dim_0`, `phony_dim_1`, …: select along them
by index.
