# Developing ncgaze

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

CI runs the lint, the pixi environment, a plain pip install at Python 3.10 and 3.14 on Linux
and Windows and at 3.14 on macOS, and a package build. To release, bump `__version__` in
`src/ncgaze/__init__.py` and add its section to `CHANGELOG.md`, then merge that to main: the
release workflow tests the built wheel, publishes it to PyPI and tags the commit (`v0.6.0`).
There is no tag to push by hand, though a pushed tag that matches `__version__` publishes too.

The GIFs come from `docs/tapes/*.tape`, recorded with [VHS](https://github.com/charmbracelet/vhs)
against a dataset from `docs/demo_data.py`: real land, sea and elevation (the SRTM15+ relief,
[Tozer et al., 2019](https://doi.org/10.1029/2019EA000658), downloaded once as GMT's 1.4 MB
`earth_relief_15m` grid) under a synthetic daily temperature and synthetic river gauges. The
interactive GIF uses today's global forecast, which `docs/weather_data.py` downloads (about
200 MB) if `docs/demo/weather.nc` is missing: check that it still shows something worth seeing.
The ensemble GIF uses a real forecast, `docs/geps_calgary.nc`: a small box around Calgary from the
Global Ensemble Prediction System run of 2026-12-10. Data source: Environment and Climate
Change Canada. Coastlines are [Natural Earth](https://www.naturalearthdata.com)'s, in the
public domain.
