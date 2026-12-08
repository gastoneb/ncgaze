"""The tools give exact answers, locate them, and report failures as data."""

import json

import netCDF4
import numpy as np
import pytest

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


def test_every_tool_is_implemented():
    assert all(callable(getattr(Toolbox, f"tool_{name}", None)) for name in NAMES)


def test_stats_matches_numpy_and_locates_max(box, ds):
    r = ok(box.call("stats", {"variable": "tas"}))
    ref = tas64(ds)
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


def test_reduce_domain_mean_series(box, ds):
    r = ok(box.call("reduce", {"variable": "tas", "over": ["lat", "lon"]}))
    ref = np.nanmean(tas64(ds), axis=(1, 2))
    assert r["dims"] == ["time"] and len(r["values"]) == 6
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


def test_errors_come_back_as_data(box):
    assert "did you mean tas" in error(box.call("stats", {"variable": "tass"}))
    assert "not numeric" in error(box.call("stats", {"variable": "station_name"}))
    assert "bad arguments" in error(box.call("stats", {"varible": "tas"}))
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
    r = box.call("plot", {"variable": "tas", "isel": "time=0", "output": str(out), "ascii": False})
    assert "PNG saved" in r.text and "|" not in r.text  # no ASCII plot
    assert "must be a .png" in error(
        box.call("plot", {"variable": "tas", "output": str(tmp_path / "x.txt")})
    )


def test_plot_default_location(box, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    r = box.call("plot", {"variable": "flow", "isel": "station=0"})
    saved = list((tmp_path / "ncgaze" / "plots").glob("*-flow.png"))
    assert not r.is_error and len(saved) == 1 and saved[0].read_bytes() == r.image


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
