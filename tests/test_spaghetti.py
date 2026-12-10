"""Spaghetti plots: every ensemble member and their mean."""

import netCDF4
import numpy as np
import pytest
from rich.console import Console

from ncgaze import NcGazeError
from ncgaze.cli import main
from ncgaze.plot import BEHIND, lineplot
from ncgaze.selection import parse_sel
from ncgaze.tools import Toolbox
from ncgaze.view import PlotOptions, plot_lines, prepare, spaghetti

from sample import make_ensemble

POINT = {"lat": "45", "lon": "5"}


@pytest.fixture
def ens(tmp_path):
    with netCDF4.Dataset(make_ensemble(str(tmp_path / "ens.nc"))) as ds:
        yield ds


def test_members_are_found_and_drawn_by_default(ens):
    tas = ens["tas"]  # time, run, lat, lon; "run" is an ensemble by its standard_name
    plan = prepare(ens, tas, PlotOptions(sel=POINT))
    assert plan.mode == "spaghetti" and plan.kept == [1, 0] and plan.data.shape == (12, 40)
    assert np.allclose(plan.data[4], tas[:, 4, 1, 1])  # one row a member

    members, mean, what, gaps = spaghetti(ens, tas, plan)
    assert what == "11 of 12 members" and gaps  # 3 is all missing, 5 stops halfway
    assert np.allclose(mean, np.nanmean(members, axis=0))

    # --plot line keeps the members and fixes the rest at their middle; one member is a line,
    # and a map is still a map.
    line = prepare(ens, tas, PlotOptions(mode="line"))
    assert line.mode == "spaghetti" and line.used[2:] == [1, 2] and line.auto == ["lat", "lon"]
    assert prepare(ens, tas, PlotOptions(sel=POINT, isel={"run": "0"})).mode == "line"
    assert prepare(ens, tas, PlotOptions(mode="map", sel=POINT)).mode == "map"
    assert prepare(ens, tas, PlotOptions()).mode == "map"


def test_a_long_read_is_thinned_in_time_but_keeps_every_member(ens):
    plan = prepare(ens, ens["tas"], PlotOptions(sel=POINT, limit=100))
    assert plan.data.shape[0] == 12 and plan.data.shape[1] == 8 and plan.stride == 5
    title = plot_lines(ens, ens["tas"], PlotOptions(), plan, 80, 9, True)[0].plain
    assert "every 5th point along time" in title


def test_any_dimension_when_asked(ens):
    station = {"run": "0", "lon": "5"}  # time by lat: not an ensemble
    assert prepare(ens, ens["tas"], PlotOptions(sel=station)).mode == "map"
    plan = prepare(ens, ens["tas"], PlotOptions(mode="spaghetti", sel=station))
    assert plan.kept == [2, 0] and spaghetti(ens, ens["tas"], plan)[2] == "3 lines (lat)"
    with pytest.raises(NcGazeError, match="needs two dimensions"):
        prepare(ens, ens["tas"], PlotOptions(mode="spaghetti", sel=POINT, isel={"run": "0"}))
    with pytest.raises(NcGazeError, match="no ensemble dimension"):
        prepare(ens, ens["tas"], PlotOptions(mode="spaghetti", sel={"run": "0"}))


def test_terminal_shows_the_mean_over_the_members(ens):
    lines = lineplot(
        np.zeros(50), max_width=40, max_rows=9, behind=np.stack([-np.ones(50), np.ones(50)])
    )
    styles = [[s.style for s in line.spans] for line in lines[:9]]
    assert BEHIND in styles[0] and BEHIND in styles[8]  # a member at the top and the bottom
    assert "bold" in styles[4] and BEHIND not in styles[4]  # the mean in the middle

    console = Console(width=100, height=30, color_system=None)
    plan = prepare(ens, ens["tas"], PlotOptions(sel=POINT))
    out = [t.plain for t in plot_lines(ens, ens["tas"], PlotOptions(), plan, 90, 15, True)]
    assert console.width and "11 of 12 members along time" in out[0]
    assert any("*" in r for r in out[1:16]) and any("." in r for r in out[1:16])
    assert out[-1].startswith("* mean of those with values") and out[-1].endswith("12 members")


def test_png_and_mcp(ens, tmp_path, monkeypatch, capsys):
    pytest.importorskip("matplotlib")
    reads = []
    import ncgaze.view

    read = ncgaze.view.read_subset
    monkeypatch.setattr(ncgaze.view, "read_subset", lambda *a: reads.append(1) or read(*a))
    png = tmp_path / "ens.png"
    sel = "lat=45,lon=5"
    assert main([ens.filepath(), "tas", "-P", "--sel", sel, "--png", str(png)]) == 0
    assert png.read_bytes().startswith(b"\x89PNG") and len(reads) == 1  # not read twice
    result = Toolbox(ens, ens.filepath()).call(
        "plot", {"variable": "tas", "sel": sel, "output": str(tmp_path / "mcp.png")}
    )
    assert not result.is_error and "spaghetti of tas" in result.text
    assert "11 of 12 members" in result.text and len(reads) == 2


def test_longitudes_in_either_convention():
    with netCDF4.Dataset("lon", "w", diskless=True) as ds:
        for name, first in (("east", 0), ("around", -180)):
            ds.createDimension(name, 360)
            v = ds.createVariable(name, "f4", (name,))
            v.units, v[:] = "degrees_east", np.arange(360) + first
        ds.createDimension("x", 360)
        x = ds.createVariable("x", "f4", ("x",))
        x[:] = np.arange(360)
        east, around = ds["east"], ds["around"]
        assert parse_sel("east", "-114", east) == 246 and parse_sel("around", "246", around) == 66
        assert parse_sel("east", "-0.4", east) == 0 and parse_sel("east", "359.8", east) == 0
        assert parse_sel("x", "-114", ds["x"]) == 0  # not a longitude: just the nearest
        assert parse_sel("east", "-120..-110", east) == slice(240, 251, 1)
        assert parse_sel("around", "240..250", around) == slice(60, 71, 1)
        assert parse_sel("around", "170..180", around) == slice(350, 360, 1)
        assert parse_sel("east", "-180..180", east) == slice(0, 360, 1)
        with pytest.raises(NcGazeError, match="crosses the edge"):
            parse_sel("east", "-10..10", east)


def test_grib_members_and_names(tmp_path):
    """A Canadian ensemble, as downloaded: members in one file, and precipitation that
    ecCodes calls "unknown"."""
    eccodes = pytest.importorskip("eccodes")
    from ncgaze.zarrstore import open_dataset

    path = tmp_path / "geps.grib2"
    with open(path, "wb") as f:
        for member in (1, 2, 3):
            for hour in (12, 24):
                h = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
                for key, value in {
                    "centre": "cwao",
                    "productDefinitionTemplateNumber": 11,
                    "typeOfProcessedData": 4,
                    "typeOfEnsembleForecast": 3,
                    "perturbationNumber": member,
                    "numberOfForecastsInEnsemble": 3,
                    "dataDate": 20240101,
                    "discipline": 0,
                    "parameterCategory": 1,
                    "parameterNumber": 8,
                    "typeOfStatisticalProcessing": 1,
                    "typeOfFirstFixedSurface": 1,
                    "stepRange": f"0-{hour}",
                }.items():
                    eccodes.codes_set(h, key, value)
                n = eccodes.codes_get_size(h, "values")
                eccodes.codes_set_values(h, np.full(n, float(member * hour)))
                eccodes.codes_write(h, f)
                eccodes.codes_release(h)
    with open_dataset(str(path)) as ds:
        var = next(v for v in ds.variables.values() if v.ndim == 4)
        assert var.getncattr("long_name") == "Total precipitation"
        sel = {var.dimensions[2]: "0", var.dimensions[3]: "0"}
        plan = prepare(ds, var, PlotOptions(isel=sel))
        assert plan.mode == "spaghetti" and plan.data.tolist() == [[12, 24], [24, 48], [36, 72]]
