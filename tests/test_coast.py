"""Coastlines over terminal maps of latitude by longitude."""

import netCDF4
import numpy as np
import pytest

from ncgaze.coast import coastline
from ncgaze.interactive import apply, initial, render
from ncgaze.view import PlotOptions

from sample import make_sample


def drawn(group, var, opts=None, press=()):
    opts = opts or PlotOptions()
    state, _ = initial(group, var, opts)
    for key in press:
        state = apply(state, key, var.shape)
    _, lines = render(group, var, state, opts, 100, 40, False)
    return any("\u2800" < c <= "\u28ff" for line in lines for c in line.plain)


def make_map(path, x, y, units=("degrees_east", "degrees_north"), names=("lon", "lat")):
    ds = netCDF4.Dataset(path, "w")
    for name, values, unit in zip(names, (x, y), units, strict=True):
        ds.createDimension(name, len(values))
        v = ds.createVariable(name, "f8", (name,))
        v.units, v[:] = unit, values
    ds.createVariable("z", "f4", names[::-1])[:] = np.add.outer(y, x)
    return ds


def test_drawn_on_global_maps_and_switched_off(tmp_path):
    with netCDF4.Dataset(make_sample(str(tmp_path / "s.nc"))) as ds:
        assert drawn(ds, ds["tas"])
        assert not drawn(ds, ds["tas"], press="o")
        assert not drawn(ds, ds["tas"], PlotOptions(coast=False))


def test_only_where_it_helps(tmp_path):
    x, y = np.linspace(-130, -115, 40), np.linspace(45, 55, 30)
    with make_map(tmp_path / "bc.nc", x, y) as ds:
        assert drawn(ds, ds["z"])
        assert not drawn(ds, ds["z"], press="++")  # under 10 degrees
    metres = {"units": ("m", "m"), "names": ("x", "y")}
    with make_map(tmp_path / "utm.nc", x * 1e3, y * 1e3, **metres) as ds:
        assert not drawn(ds, ds["z"])


@pytest.mark.parametrize("lons", [np.arange(-179.5, 180), np.arange(0.5, 360)])
@pytest.mark.parametrize("down", [1, -1])
def test_lies_in_the_right_place(lons, down):
    lats = np.arange(-89.5, 90)[::down]
    p = coastline(lons, lats)
    lon = lons[0] - 0.5 + p[:, 0] * 360
    lat = -down * 90 + down * p[:, 1] * 180
    cape_agulhas = np.hypot((lon - 20.0 + 180) % 360 - 180, lat + 34.8)
    assert np.nanmin(cape_agulhas) < 1
    middle_of_the_pacific = np.hypot((lon + 130 + 180) % 360 - 180, lat + 5)
    assert np.nanmin(middle_of_the_pacific) > 5
