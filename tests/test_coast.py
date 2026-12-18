"""Coastlines over terminal maps of latitude by longitude."""

import netCDF4
import numpy as np
import pytest

from ncgaze.coast import _fraction, _load, coastline, coastline_curvilinear
from ncgaze.interactive import apply, initial, render
from ncgaze.projection import Params, project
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


# --- maps that are not of latitude by longitude ------------------------------------------

CLARKE = {"semi_major_axis": 6378206.4, "semi_minor_axis": 6356583.8}


@pytest.mark.parametrize(
    "mapping, lon, lat, x, y",
    [  # Snyder's worked examples (USGS Professional Paper 1395)
        (
            {"grid_mapping_name": "lambert_conformal_conic", "standard_parallel": [33, 45],
             "latitude_of_projection_origin": 23, "longitude_of_central_meridian": -96, **CLARKE},
            -75, 35, 1894410.9, 1564649.5,
        ),
        (
            {"grid_mapping_name": "albers_conical_equal_area", "standard_parallel": [29.5, 45.5],
             "latitude_of_projection_origin": 23, "longitude_of_central_meridian": -96, **CLARKE},
            -75, 35, 1885472.7, 1535925.0,
        ),
        (
            {"grid_mapping_name": "polar_stereographic", "standard_parallel": -71,
             "latitude_of_projection_origin": -90, "straight_vertical_longitude_from_pole": -100,
             "semi_major_axis": 6378388.0, "inverse_flattening": 297.0},
            150, -75, -1540033.6, -560526.4,
        ),
        (
            {"grid_mapping_name": "lambert_azimuthal_equal_area",
             "latitude_of_projection_origin": 40, "longitude_of_projection_origin": -100, **CLARKE},
            -110, 30, -965932.1, -1056814.9,
        ),
        (
            {"grid_mapping_name": "transverse_mercator", "scale_factor_at_central_meridian": 0.9996,
             "latitude_of_projection_origin": 0, "longitude_of_central_meridian": -75, **CLARKE},
            -73.5, 40.5, 127106.5, 4484124.4,
        ),
        (
            {"grid_mapping_name": "mercator", "longitude_of_projection_origin": -180, **CLARKE},
            -75, 35, 11688673.7, 4139145.6,
        ),
    ],
)  # fmt: skip
def test_projections(mapping, lon, lat, x, y):
    got = project(Params(mapping))(lon, lat)
    assert got == pytest.approx((x, y), abs=0.2)


def test_geostationary_and_rotated_pole():
    goes = Params(  # the example in the GOES-R product user guide, in radians
        grid_mapping_name="geostationary", perspective_point_height=35786023.0,
        semi_major_axis=6378137.0, semi_minor_axis=6356752.31414,
        longitude_of_projection_origin=-75.0, sweep_angle_axis="x",
    )  # fmt: skip
    assert project(goes)(-84.690932, 33.846162) == pytest.approx((-0.024052, 0.095340), abs=1e-6)
    assert np.isnan(project(goes)(105.0, 0.0)).all()  # the far side
    cordex = Params(  # Euro-CORDEX: its middle, (0, 0), is at 18 E, 50.75 N
        grid_mapping_name="rotated_latitude_longitude",
        grid_north_pole_latitude=39.25,
        grid_north_pole_longitude=-162.0,
    )
    forward = project(cordex)
    assert forward(18.0, 50.75) == pytest.approx((0, 0), abs=1e-9)
    assert forward(18.0, 60.75) == pytest.approx((0, 10), abs=1e-9)
    assert forward(0.0, 90.0) == pytest.approx((0, 39.25), abs=1e-9)


def test_epsg_codes():
    utm = Params(crs_wkt='PROJCS["WGS 84 / UTM zone 11N",AUTHORITY["EPSG","32611"]]')
    assert project(utm)(-114.0719, 51.0447) == pytest.approx((705247, 5658876), abs=1)
    south = project(Params(epsg_code="EPSG:32733"))(15.0, -30.0)  # zone 33S
    assert south[0] == pytest.approx(500000, abs=1e-6) and 6.6e6 < south[1] < 6.7e6
    wkt = Params(spatial_ref='PROJCRS["NSIDC Sea Ice Polar Stereographic North",ID["EPSG",3413]]')
    cf = Params(
        grid_mapping_name="polar_stereographic", latitude_of_projection_origin=90.0,
        standard_parallel=70.0, straight_vertical_longitude_from_pole=-45.0,
    )  # fmt: skip
    assert project(wkt)(-156.8, 71.3) == pytest.approx(project(cf)(-156.8, 71.3))
    assert project(Params(grid_mapping_name="sinusoidal")) is None


def make_projected(path, x, y, mapping, units="m", names=("x", "y")):
    ds = netCDF4.Dataset(path, "w")
    for name, values, axis in zip(names, (x, y), "xy", strict=True):
        ds.createDimension(name, len(values))
        v = ds.createVariable(name, "f8", (name,))
        v.units, v[:] = units, values
        v.standard_name = f"projection_{axis}_coordinate"
    crs = ds.createVariable("crs", "i4")
    crs.setncatts(mapping)
    z = ds.createVariable("z", "f4", names[::-1])
    z.grid_mapping = "crs"
    z[:] = np.add.outer(np.arange(len(y)), np.arange(len(x)))
    return ds


def test_drawn_on_projected_and_rotated_grids(tmp_path):
    x = np.arange(-3850e3, 3750e3, 25e3)
    y = np.arange(5850e3, -5350e3, -25e3)
    arctic = {"crs_wkt": 'PROJCRS["NSIDC Sea Ice Polar Stereographic North",ID["EPSG",3413]]'}
    with make_projected(tmp_path / "arctic.nc", x, y, arctic) as ds:
        assert drawn(ds, ds["z"])
    utm = {"epsg_code": "EPSG:32611"}  # 1500 km around Calgary, in km: the Pacific coast
    x, y = np.arange(-45, 1455, 10.0), np.arange(6409, 4909, -10.0)
    with make_projected(tmp_path / "utm.nc", x, y, utm, units="km") as ds:
        assert drawn(ds, ds["z"])
    with make_projected(tmp_path / "no.nc", x, y, {"grid_mapping_name": "sinusoidal"}) as ds:
        assert not drawn(ds, ds["z"])  # unknown, and no 2-D latitude and longitude to go by
    rotated = {
        "grid_mapping_name": "rotated_latitude_longitude",
        "grid_north_pole_latitude": 39.25,
        "grid_north_pole_longitude": -162.0,
    }
    rlon, rlat = np.arange(-28.375, 18.2, 0.44), np.arange(-23.375, 21.1, 0.44)
    with make_projected(
        tmp_path / "eur.nc", rlon, rlat, rotated, "degrees", ("rlon", "rlat")
    ) as ds:
        ds["rlon"].standard_name, ds["rlat"].standard_name = "grid_longitude", "grid_latitude"
        assert drawn(ds, ds["z"])


def polar_cap(n=240, reach=40):
    """Latitude and longitude of a grid around the North Pole, equidistant, with x and y."""
    x = np.linspace(-reach, reach, n)
    xx, yy = np.meshgrid(x, x[::-1])
    return 90 - np.hypot(xx, yy), np.degrees(np.arctan2(xx, -yy)), x


def test_curvilinear_finds_every_point():
    lat, lon, x = polar_cap()
    found = coastline_curvilinear(lat, lon)
    found = found[np.isfinite(found).all(axis=1)]
    coast = _load("coast_110m")
    colat, rad = 90 - coast[:, 1], np.radians(coast[:, 0])
    want = np.stack([_fraction(colat * np.sin(rad), x), _fraction(-colat * np.cos(rad), x[::-1])])
    want = want.T[np.isfinite(want.T).all(axis=1)]
    assert len(found) == len(want) > 1000
    off = [np.hypot(*(want - p).T).min() for p in found]
    assert max(off) < 1e-4  # a cell is 1/240


def test_drawn_on_curvilinear_grids(tmp_path):
    lat, lon, _ = polar_cap(60, 30)
    with netCDF4.Dataset(tmp_path / "cap.nc", "w") as ds:
        ds.createDimension("j", 60)
        ds.createDimension("i", 60)
        for name, values, units in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            ds.createVariable(name, "f8", ("j", "i")).setncatts({"units": units})
            ds[name][:] = values
        z = ds.createVariable("z", "f4", ("j", "i"))
        z.coordinates = "lat lon"
        z[:] = lat
        assert drawn(ds, ds["z"])
        ds["lat"][:] = 89 - lat / 100  # a ring around the pole a few degrees across: too small
        assert not drawn(ds, ds["z"])


def test_ease_grid_north():
    """EASE-Grid 2.0 North, polar Lambert azimuthal: the pole in the middle, 45 N 4,890 km out."""
    forward = project(Params(epsg_code="EPSG:6931"))
    assert forward(0.0, 90.0) == pytest.approx((0, 0), abs=1e-6)
    x, y = forward(90.0, 45.0)
    assert y == pytest.approx(0, abs=1e-6) and x == pytest.approx(4_889_334, rel=2e-3)
