"""The tools give exact answers, locate them, and report failures as data."""

import json

import netCDF4
import numpy as np
import pytest

from ncgaze import tools
from ncgaze.tools import NAMES, Toolbox

from sample import make_curvilinear, make_sample

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    path = make_sample(str(tmp_path_factory.mktemp("tools") / "sample.nc"))
    with netCDF4.Dataset(path) as d:
        yield d


@pytest.fixture
def box(ds):
    return Toolbox(ds, ds.filepath())


def ok(result):
    assert not result.is_error, result.text
    return json.loads(result.text)


def error(result):
    assert result.is_error
    return result.text


def tas64(ds):
    return np.ma.filled(ds["tas"][:].astype(float), np.nan)


def average(x, w, axis=None):
    """Reference weighted mean and std, skipping NaN, with numpy's masked arrays."""
    x = np.ma.masked_invalid(x)
    w = np.broadcast_to(w, x.shape)
    mean = np.ma.average(x, weights=w, axis=axis)
    m = mean if axis is None else np.ma.expand_dims(mean, axis)
    return mean, np.sqrt(np.ma.average((x - m) ** 2, weights=w, axis=axis))


def coslat(ds, sl=slice(None)):
    return np.cos(np.deg2rad(ds["lat"][sl].astype(float)))[:, None]  # broadcasts as (lat, lon)


def test_every_tool_is_implemented():
    assert all(callable(getattr(Toolbox, f"tool_{name}", None)) for name in NAMES)


def test_stats_matches_numpy_and_locates_max(box, ds):
    r = ok(box.call("stats", {"variable": "tas", "weights": "none"}))
    ref = tas64(ds)
    assert r["weighting"] == "none"
    assert r["valid"] == np.isfinite(ref).sum() and r["missing"] == 240
    assert r["max"] == pytest.approx(np.nanmax(ref), rel=1e-5)
    assert r["mean"] == pytest.approx(np.nanmean(ref), rel=1e-5)
    t, y, _ = np.unravel_index(np.nanargmax(ref), ref.shape)
    assert r["max_at"]["lat"].startswith(f"{ds['lat'][y]:g} degrees_north (index {y})")
    assert f"(index {t})" in r["max_at"]["time"]


def test_stats_with_selection(box, ds):
    r = ok(box.call("stats", {"variable": "ua", "sel": "lev=500, time=2000-03-10"}))
    ref = ds["ua"][2, 2].astype(float)
    assert r["mean"] == pytest.approx(float(ref.mean()), abs=1e-6)
    assert r["selection"]["lev"].startswith("500 hPa")
    assert r["selection"]["time"].startswith("2000-03-15 12:00")


def test_stats_weights_by_cos_latitude(box, ds):
    r = ok(box.call("stats", {"variable": "tas", "sel": "lat=0..60"}))
    sl = (ds["lat"][:] >= 0) & (ds["lat"][:] <= 60)
    mean, std = average(tas64(ds)[:, sl], coslat(ds, sl))
    assert r["weighting"] == "cos(latitude)"
    assert [r["mean"], r["std"]] == pytest.approx([mean, std], rel=1e-5)
    assert r["mean"] != pytest.approx(np.nanmean(tas64(ds)[:, sl]), rel=1e-3)  # it matters
    assert r["max"] == pytest.approx(np.nanmax(tas64(ds)[:, sl]), rel=1e-5)  # unweighted
    # a single latitude leaves nothing to weight
    assert ok(box.call("stats", {"variable": "tas", "sel": "lat=45"}))["weighting"] == "none"


def test_reduce_weights_only_over_latitude(box, ds):
    std = ok(box.call("reduce", {"variable": "tas", "over": ["lat", "lon"], "how": "std"}))
    assert std["weighting"] == "cos(latitude)"
    assert std["values"] == pytest.approx(average(tas64(ds), coslat(ds), (1, 2))[1], rel=1e-5)
    total = ok(box.call("reduce", {"variable": "tas", "over": ["lat", "lon"], "how": "sum"}))
    assert total["weighting"] == "none"
    assert total["values"] == pytest.approx(np.nansum(tas64(ds), axis=(1, 2)), rel=1e-5)
    sel = "lat=40..55, lon=0..20"
    r = ok(box.call("reduce", {"variable": "tas", "over": ["time"], "sel": sel}))
    sub = tas64(ds)[:, (ds["lat"][:] >= 40) & (ds["lat"][:] <= 55)][:, :, :5]
    assert r["weighting"] == "none"
    assert np.array(r["values"]) == pytest.approx(np.nanmean(sub, axis=0), rel=1e-5)


def test_area_weights_must_exist_when_asked(box):
    assert "no area weights for flow" in error(
        box.call("stats", {"variable": "flow", "weights": "area"})
    )
    assert "no area weights for tas over time" in error(
        box.call("reduce", {"variable": "tas", "over": ["time"], "weights": "area"})
    )
    assert "weights must be" in error(box.call("stats", {"variable": "tas", "weights": "cos"}))
    assert ok(box.call("stats", {"variable": "flow"}))["weighting"] == "none"


def test_cell_measures_areas_are_used(tmp_path):
    rng = np.random.default_rng(1)
    area = rng.uniform(1, 10, (4, 3))  # not proportional to cos(lat), so the test can tell
    with netCDF4.Dataset(tmp_path / "areas.nc", "w") as d:
        for name, size in (("time", 2), ("lat", 4), ("lon", 3)):
            d.createDimension(name, size)
        d.createVariable("lat", "f8", ("lat",), fill_value=False)[:] = [-60, -20, 20, 60]
        d["lat"].units = "degrees_north"
        d.createVariable("areacella", "f8", ("lat", "lon"))[:] = area  # in the parent group
        tas = d.createGroup("g").createVariable("tas", "f8", ("time", "lat", "lon"))
        tas.cell_measures = "area: areacella"
        data = rng.normal(280, 10, (2, 4, 3))
        data[1, 2, 1] = np.nan
        tas[:] = data
        flipped = d.createVariable("flipped", "f8", ("lon", "lat"))  # areas transposed to it
        flipped.cell_measures = "area: areacella"
        flipped[:] = data[0].T
        elsewhere = d.createVariable("elsewhere", "f8", ("lat", "lon"))
        elsewhere.cell_measures = "area: areacello"  # in another file: fall back to cos(lat)
        elsewhere[:] = data[0]
    with netCDF4.Dataset(tmp_path / "areas.nc") as d:
        box = Toolbox(d, d.filepath())
        r = ok(box.call("stats", {"variable": "g/tas", "sel": "lat=-20..60"}))
        assert r["weighting"] == "cell area (areacella)"
        mean, std = average(data[:, 1:], area[1:])
        assert [r["mean"], r["std"]] == pytest.approx([mean, std], rel=1e-5)
        r = ok(box.call("reduce", {"variable": "g/tas", "over": ["lon"], "isel": "time=1"}))
        assert r["values"] == pytest.approx(average(data[1], area, 1)[0].tolist(), rel=1e-5)
        r = ok(box.call("stats", {"variable": "flipped"}))
        assert r["mean"] == pytest.approx(average(data[0], area)[0], rel=1e-5)
        r = ok(box.call("stats", {"variable": "elsewhere"}))
        lat = np.cos(np.deg2rad([-60, -20, 20, 60]))[:, None]
        assert r["weighting"] == "cos(latitude)"
        assert r["mean"] == pytest.approx(average(data[0], lat)[0], rel=1e-5)


def test_reduce_domain_mean_series(box, ds):
    r = ok(box.call("reduce", {"variable": "tas", "over": ["lat", "lon"], "weights": "none"}))
    ref = np.nanmean(tas64(ds), axis=(1, 2))
    assert r["dims"] == ["time"] and len(r["values"]) == 6 and r["weighting"] == "none"
    assert r["values"] == pytest.approx(ref.tolist(), rel=1e-5)
    assert r["max"]["value"] == pytest.approx(ref.max(), rel=1e-5)
    assert r["coords"]["time"][0].startswith("2000-01-16 12:00")


def test_reduce_rejects_big_results_and_bad_dims(box):
    assert "cannot reduce over depth" in error(
        box.call("reduce", {"variable": "tas", "over": ["depth"]})
    )
    assert "limit 500" in error(box.call("reduce", {"variable": "tas", "over": ["time"]}))


def test_top_values_use_auxiliary_labels(box, ds):
    r = ok(box.call("top_values", {"variable": "flow", "n": 3}))
    flow = ds["flow"][:].astype(float)
    assert [v["value"] for v in r["largest"]] == pytest.approx(
        sorted(flow.ravel())[::-1][:3], rel=1e-5
    )
    station = int(np.unravel_index(flow.argmax(), flow.shape)[1])
    assert f"station_name={ds['station_name'][station]}" in r["largest"][0]["at"]["station"]


def test_errors_come_back_as_data(box, monkeypatch):
    assert "did you mean tas" in error(box.call("stats", {"variable": "tass"}))
    assert "not numeric" in error(box.call("stats", {"variable": "station_name"}))
    assert "bad arguments" in error(box.call("stats", {"varible": "tas"}))
    with monkeypatch.context() as m:  # a fault inside a tool is not the caller's mistake
        m.setattr(tools, "find_variable", lambda *a: len(None))
        assert error(box.call("stats", {"variable": "tas"})).startswith("TypeError: ")
    assert "unknown tool" in error(box.call("delete_file", {}))
    assert "unknown tool" in error(box.call("_variable", {"variable": "tas"}))
    assert "no values in range" in error(
        box.call("stats", {"variable": "tas", "sel": "lat=95..99"})
    )


def test_overview_and_describe(box):
    ov = ok(box.call("overview", {}))
    names = [v["path"] for v in ov["root"]["variables"]]
    assert "/tas" in names and ov["root"]["groups"][0]["path"] == "/forecast"
    d = ok(box.call("describe_variable", {"variable": "flow"}))
    assert d["auxiliary_coordinates"] == {"station": ["station_name"]}


def test_plot_returns_a_png_and_ascii(box, tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "tas.png"
    r = box.call("plot", {"variable": "tas", "isel": "time=0", "output": str(out)})
    assert not r.is_error and r.image.startswith(PNG) and out.read_bytes() == r.image
    assert f"PNG saved to {out.resolve()}" in r.text and "\x1b[" not in r.text
    out2 = tmp_path / "tas2.png"
    r = box.call("plot", {"variable": "tas", "isel": "time=0", "output": str(out2), "ascii": False})
    assert "PNG saved" in r.text and "|" not in r.text  # no ASCII plot
    assert "must be a .png" in error(
        box.call("plot", {"variable": "tas", "output": str(tmp_path / "x.txt")})
    )


def test_plot_default_location(box, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    first = box.call("plot", {"variable": "flow", "isel": "station=0"})
    r = box.call("plot", {"variable": "flow", "isel": "station=1"})  # always a new file
    saved = sorted((tmp_path / "ncgaze" / "plots").glob("*-flow*.png"))
    assert not first.is_error and not r.is_error and len(saved) == 2
    assert {p.read_bytes() for p in saved} == {first.image, r.image}


def test_plot_never_replaces_a_file_unless_asked(box, tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "mine.png"
    out.write_bytes(b"the user's figure")
    args = {"variable": "tas", "isel": "time=0", "output": str(out), "ascii": False}
    assert "already exists" in error(box.call("plot", args))
    assert "already exists" in error(box.call("plot", {**args, "overwrite": "true"}))  # not a bool
    assert out.read_bytes() == b"the user's figure"
    r = box.call("plot", {**args, "overwrite": True})
    assert not r.is_error and out.read_bytes() == r.image


def test_results_are_strict_json(tmp_path):
    path = tmp_path / "nanfill.nc"
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("x", 3)
        d.createVariable("v", "f4", ("x",), fill_value=np.float32(np.nan))[:] = [1, 2, 3]
        r = Toolbox(d, str(path)).call("describe_variable", {"variable": "v"})
    assert '"_FillValue": null' in r.text and "NaN" not in r.text


def test_curvilinear_locations_and_plot(tmp_path):
    path = make_curvilinear(str(tmp_path / "curvi.nc"))
    with netCDF4.Dataset(path) as d:
        box = Toolbox(d, path)
        r = ok(box.call("stats", {"variable": "temp", "isel": "time=1"}))
        assert r["max_at"] == {"y": "index 3", "x": "index 4", "lat": "43.4", "lon": "-86.3"}
        info = ok(box.call("describe_variable", {"variable": "temp"}))
        lat = info["geo_coordinates"][0]
        assert (lat["name"], lat["dimensions"], lat["min"], lat["max"]) == (
            "lat",
            ["y", "x"],
            40,
            43.4,
        )
        pytest.importorskip("matplotlib")
        r = box.call("plot", {"variable": "temp", "output": str(tmp_path / "t.png")})
        assert "2-D coordinates: lat 40 … 43.4 degree_north" in r.text


def test_overview_of_a_file_with_many_variables(tmp_path):
    path = tmp_path / "many.nc"
    with netCDF4.Dataset(path, "w") as d:  # like an ICON grid file: 69 variables
        d.createDimension("cell", 3)
        for i in range(120):
            v = d.createVariable(f"variable_with_a_long_name_{i}", "f8", ("cell",))
            v.long_name, v.units = f"a fairly long description of quantity number {i}", "m"
        r = ok(Toolbox(d, str(path)).call("overview", {}))
    assert r["root"]["variables_omitted"] == 90 and "describe_variable" in r["note"]


def test_selections_may_be_objects(box):
    # Some clients send {"time": 0} although the schema asks for "time=0".
    as_text = box.call("stats", {"variable": "tas", "isel": "time=0", "sel": "lat=40..60"})
    as_object = box.call(
        "stats", {"variable": "tas", "isel": {"time": 0}, "sel": {"lat": "40..60"}}
    )
    assert not as_object.is_error and as_object.text == as_text.text
