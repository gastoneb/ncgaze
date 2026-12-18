import json
import math
import subprocess
import sys
import warnings

import netCDF4
import numpy as np
import pytest

from ncgaze import NcGazeError, selection, stats
from ncgaze.cli import main
from ncgaze.selection import parse_assignments, parse_isel, read
from ncgaze.stats import blocks, compute_stats

from sample import make_curvilinear, make_mesh, make_points, make_sample


@pytest.fixture(scope="session")
def sample(tmp_path_factory):
    return make_sample(str(tmp_path_factory.mktemp("data") / "sample.nc"))


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "160")
    monkeypatch.setenv("LINES", "50")


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_overview(sample, capsys):
    code, out, _ = run(capsys, sample)
    assert code == 0
    for text in (
        "NETCDF4",
        "Dimensions",
        "time",
        "unlimited",
        "2000-01-16 12:00 →",
        "monthly",
        "-87.5 → 87.5",
        "Δ 5",
        "tas",
        "Near-surface air temperature",
        "time_bnds aux",
        "crs aux",
        "station_name aux",
        "group /forecast",
        "Global attributes",
        "use -a",
        "Galt, Winnipeg, Hope, Mission (station_name)",
    ):
        assert text in out, text


def test_overview_stats_match_numpy(sample, capsys):
    code, out, _ = run(capsys, sample, "-s", "--json")
    assert code == 0
    info = json.loads(out)
    tas = next(v for v in info["root"]["variables"] if v["name"] == "tas")
    with netCDF4.Dataset(sample) as ds:
        ref = ds["tas"][:].astype(np.float64)
    assert tas["stats"]["missing"] == int(ref.mask.sum())
    assert math.isclose(tas["stats"]["mean"], float(ref.mean()), rel_tol=1e-9)
    assert math.isclose(tas["stats"]["std"], float(ref.std()), rel_tol=1e-6)
    kinds = {v["name"]: v["kind"] for v in info["root"]["variables"]}
    assert kinds["lat"] == "coord" and kinds["time_bnds"] == "aux" and kinds["tas"] == "data"


def test_map_ascii(sample, capsys):
    code, out, _ = run(capsys, sample, "tas", "--width", "80")
    assert code == 0
    assert "time = 2000-01-16 12:00 [0]" in out
    assert "y: lat [degrees_north]" in out
    lines = out.splitlines()
    north = next(i for i, line in enumerate(lines) if line.strip().startswith("87.5 |"))
    south = next(i for i, line in enumerate(lines) if line.strip().startswith("-87.5 |"))
    assert north < south  # ascending latitude is flipped so north is up
    assert "@" in out and "." in out


def test_map_color_halfblocks(sample, capsys):
    code, out, _ = run(capsys, sample, "anomaly", "--color", "always", "--width", "60")
    assert code == 0
    assert "▀" in out and "\x1b[" in out


def test_sel_by_value_and_date(sample, capsys):
    code, out, _ = run(capsys, sample, "ua", "--sel", "time=2000-03-10,lev=500")
    assert code == 0
    assert "time = 2000-03-15 12:00 [2]" in out and "lev = 500 hPa [2]" in out


def test_line_plot(sample, capsys):
    code, out, _ = run(capsys, sample, "tas", "--sel", "lat=45,lon=280", "--ascii")
    assert code == 0
    assert "along time" in out and "*" in out


def test_line_auto_picks_other_dims(sample, capsys):
    code, out, _ = run(capsys, sample, "tas", "--plot", "line", "--ascii")
    assert code == 0
    assert "chosen automatically" in out


def test_group_variable_and_time_axis(sample, capsys):
    code, out, _ = run(capsys, sample, "q")  # found in /forecast without a path
    assert code == 0
    assert "/forecast/q" in out and "2000-06-01 00:00" in out


def test_histogram(sample, capsys):
    code, out, _ = run(capsys, sample, "flow", "--plot", "hist", "--bins", "5", "--ascii")
    assert code == 0
    assert "histogram of 24 values" in out and "#" in out


def test_scalar_and_strings(sample, capsys):
    assert run(capsys, sample, "crs")[1].count("value") == 1
    code, out, _ = run(capsys, sample, "station_name")
    assert code == 0 and "'Winnipeg'" in out


def test_errors(sample, capsys):
    code, _, err = run(capsys, sample, "tass")
    assert code == 2 and "did you mean tas" in err
    code, _, err = run(capsys, sample, "tas", "--isel", "depth=0")
    assert code == 2 and "no dimension 'depth'" in err
    code, _, err = run(capsys, sample, "flow", "--isel", "time=0", "--plot", "map")
    assert code == 2 and "map needs two dimensions" in err
    code, _, err = run(capsys, sample.replace("sample", "missing"))
    assert code == 2


def test_parse_selection():
    assert parse_assignments(["time=0,lev=2", "lat=1:3"]) == {"time": "0", "lev": "2", "lat": "1:3"}
    assert parse_isel("t", "-1", 6) == 5
    assert parse_isel("t", "::2", 6) == slice(0, 6, 2)
    with pytest.raises(NcGazeError):
        parse_isel("t", "6", 6)


@pytest.mark.parametrize("shape", [(), (7,), (5, 3), (4, 6, 5), (3, 0, 2)])
@pytest.mark.parametrize("chunks", [None, "chunks"])
def test_blocks_tile_exactly(shape, chunks):
    chunks = [max(1, n // 2) for n in shape] if chunks else None
    seen = np.zeros(shape, dtype=int)
    for idx in blocks(shape, limit=7, chunks=chunks):
        seen[idx if idx else ...] += 1
    assert (seen == 1).all()


@pytest.mark.parametrize("chunks", [(1, 30, 40), (100, 5, 5), (7, 11, 13)])
def test_blocks_read_each_chunk_once(chunks):
    """Stores chunked by time step or for time series are read alike: each chunk once."""
    shape = (100, 30, 40)
    reads = np.zeros([math.ceil(n / c) for n, c in zip(shape, chunks, strict=True)], dtype=int)
    for idx in blocks(shape, limit=5000, chunks=chunks):
        grid = [
            slice(s.start // c, math.ceil(min(s.stop, n) / c))
            for s, c, n in zip(idx, chunks, shape, strict=True)
        ]
        reads[tuple(grid)] += 1
    assert (reads == 1).all()


def test_stats_blockwise(tmp_path):
    path = tmp_path / "big.nc"
    data = np.random.default_rng(1).normal(10, 3, size=(13, 17, 11))
    data[2, 3, :] = np.nan
    with netCDF4.Dataset(path, "w") as ds:
        for name, n in zip("abc", data.shape, strict=True):
            ds.createDimension(name, n)
        v = ds.createVariable("v", "f8", ("a", "b", "c"))
        v[:] = data
        s = compute_stats(v, limit=50)
    ok = data[np.isfinite(data)]
    assert s["missing"] == 11
    assert math.isclose(s["mean"], ok.mean(), rel_tol=1e-12)
    assert math.isclose(s["std"], ok.std(), rel_tol=1e-9)
    assert s["min"] == ok.min() and s["max"] == ok.max()


def test_sel_by_station_label_and_plot_only(sample, capsys):
    code, out, _ = run(capsys, sample, "flow", "--sel", "station=winnipeg", "-P", "--ascii")
    assert code == 0 and "station = Winnipeg [1]" in out and "along time" in out
    assert "attributes" not in out  # -P skips the details panel
    code, _, err = run(capsys, sample, "flow", "--sel", "station=Toronto")
    assert code == 2 and "matches none of the station_name labels (Galt, Winnipeg" in err


def test_json_is_strict_with_nan_attributes(tmp_path, capsys):
    path = tmp_path / "nanfill.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("x", 3)
        v = ds.createVariable("v", "f4", ("x",), fill_value=np.float32(np.nan))
        v[:] = [1, np.nan, 3]
    code, out, _ = run(capsys, path, "-s", "--json")
    assert code == 0
    info = json.loads(out, parse_constant=lambda c: pytest.fail(f"{c} in JSON"))
    assert info["root"]["variables"][0]["attributes"]["_FillValue"] is None
    code, out, _ = run(capsys, path, "v", "--json")
    assert code == 0 and '"_FillValue": null' in out


def test_no_warnings_for_nan_fill_on_packed_integers(tmp_path, capsys):
    path = tmp_path / "packed.nc"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with netCDF4.Dataset(path, "w") as ds:
            ds.createDimension("x", 3)
            v = ds.createVariable("u", "i2", ("x",))
            v.scale_factor, v.add_offset = 0.5, 1.0
            v.missing_value = np.float64(np.nan)  # as in ERA-Interim (there: _FillValue)
            v.units = "m s-1"
            v.set_auto_maskandscale(False)
            v[:] = [1, 2, 3]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code, out, _ = run(capsys, path, "u", "--ascii")
    assert code == 0 and not caught
    assert "max 2.5" in out and "m s-1" in out  # unpacked, with units


def test_date_range_end_covers_the_whole_period(tmp_path, capsys):
    path = tmp_path / "cal360.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 24)
        t = ds.createVariable("time", "f8", ("time",))
        t.units, t.calendar = "days since 2000-01-01", "360_day"
        t[:] = np.arange(24) * 30 + 15  # mid-month, 2000-01-16 ... 2001-12-16
        ds.createVariable("v", "f4", ("time",))[:] = np.arange(24)
    code, out, _ = run(capsys, path, "v", "--sel", "time=2000-03..2000-12", "-P", "--ascii")
    assert code == 0 and "2000-03-16 … 2000-12-16 [2:12]" in out
    code, out, _ = run(capsys, path, "v", "--sel", "time=2001-02-01..2001-02-30", "-P", "--ascii")
    assert code == 0 and "time = 2001-02-16 [13]" in out  # 30 February exists in 360_day
    code, _, err = run(capsys, path, "v", "--sel", "time=1999-01..1999-12")
    assert code == 2 and "spans 2000-01-16 … 2001-12-16" in err


@pytest.mark.parametrize("slab", [1, 7, 40, 10_000])
def test_strided_read_in_slabs(tmp_path, slab):
    data = np.arange(9 * 10 * 11, dtype="f4").reshape(9, 10, 11)
    with netCDF4.Dataset(tmp_path / "s.nc", "w") as ds:
        for name, n in zip("abc", data.shape, strict=True):
            ds.createDimension(name, n)
        v = ds.createVariable("v", "f4", ("a", "b", "c"), fill_value=np.float32(-1))
        v[:] = np.where(data % 13 == 0, -1, data)
        for index in ([slice(1, 9, 3), 4, slice(0, 11, 2)], [2, slice(0, 10, 4), slice(1, 8, 1)]):
            want = np.where(data % 13 == 0, np.nan, data)[tuple(index)]
            np.testing.assert_array_equal(read(v, index, slab), want)


def test_elongated_map_keeps_every_row():
    from ncgaze.plot import heatmap

    data = np.tile(np.arange(5400.0), (6, 1))  # e.g. 6 times × 5400 mesh cells
    lines = heatmap(data, vmin=0, vmax=5400, cmap="viridis", max_width=80, max_rows=20, ascii=True)
    assert sum("|" in line.plain for line in lines) == 6


def test_curvilinear_grid(tmp_path, capsys):
    path = make_curvilinear(str(tmp_path / "curvi.nc"))
    code, out, _ = run(capsys, path)
    assert code == 0 and "lat/lon in lat, lon (2-D)" in out
    code, out, _ = run(capsys, path, "temp", "--ascii")
    assert code == 0
    assert "2-D coordinate  lat (y, x)  40 → 43.4 degree_north" in out
    assert "y: y  x: x  2-D coordinates: lat 40 … 43.4 degree_north, lon -90.3 … -86" in out
    rows = [line.split("|")[0].strip() for line in out.splitlines() if "|" in line]
    assert rows[0] == "3" and rows[-1] == "0"  # latitude grows with y: drawn north up


def test_mesh_and_formula_terms_kinds(tmp_path, capsys):
    path = make_mesh(str(tmp_path / "mesh.nc"))
    code, out, _ = run(capsys, path, "--json")
    kinds = {v["name"]: v["kind"] for v in json.loads(out)["root"]["variables"]}
    assert kinds == {
        "mesh": "aux", "face_nodes": "aux", "node_x": "aux", "node_y": "aux",
        "s": "coord", "Cs": "aux", "zeta": "data", "depth": "data",
    }  # fmt: skip
    code, out, _ = run(capsys, path, "depth", "-P", "--ascii")
    assert code == 0 and "along face" in out


def test_empty_calendar_attribute_means_standard(tmp_path, capsys):
    path = tmp_path / "cal.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 2)
        t = ds.createVariable("time", "f8", ("time",))
        t.units, t.calendar = "hours since 2018-04-28", ""
        t[:] = [0, 5]
    code, out, _ = run(capsys, path)
    assert code == 0 and "2018-04-28 00:00 → 2018-04-28 05:00" in out


def test_two_point_axis_has_no_middle_label():
    from ncgaze.plot import lineplot

    lines = lineplot(np.array([1.0, 2.0]), max_width=40, max_rows=3, ascii=True, xlabels=["1", "7"])
    assert lines[-1].plain.split() == ["1", "7"]  # was "1 7 7": the last label mid-axis


def test_narrow_stats_table_keeps_whole_numbers(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    path = tmp_path / "wide.nc"
    with netCDF4.Dataset(path, "w") as ds:  # as in ICON grid files
        ds.createDimension("cell", 3)
        for name in ("cell_area", "meridional_normal_primal_edge"):
            ds.createVariable(name, "f8", ("cell",))[:] = [18777275558, 25974247368, 24906292887]
    code, out, _ = run(capsys, path, "-s")
    assert code == 0 and "18777275558   25974247368" in out and "…" not in out


def test_hints_for_mesh_maps_and_2d_coordinates(tmp_path, capsys):
    code, _, err = run(capsys, make_mesh(str(tmp_path / "mesh.nc")), "depth", "--plot", "map")
    assert code == 2 and "or one with x/y or latitude/longitude coordinates" in err
    path = make_curvilinear(str(tmp_path / "curvi.nc"))
    code, _, err = run(capsys, path, "temp", "--sel", "lat=41")
    assert code == 2 and "lat is a coordinate along y, x, select by index along those" in err


@pytest.mark.parametrize("index", [np.s_[:, :, :], np.s_[1:5, ::3, 2:40], np.s_[2, :, ::5]])
def test_opendap_reads_are_split_without_changing_values(sample, monkeypatch, index):
    # OPeNDAP servers can truncate big responses silently, so reads go in small requests.
    monkeypatch.setattr(selection, "dap_slab", lambda var: 7)
    with netCDF4.Dataset(sample) as ds:
        full = list(index)
        expect = np.ma.filled(ds["tas"][index].astype(float), np.nan)
        assert np.array_equal(selection.read(ds["tas"], full), expect, equal_nan=True)
        monkeypatch.setattr(stats, "dap_slab", lambda var: 7)
        assert compute_stats(ds["tas"]) == compute_stats(ds["tas"], limit=10**9)


def test_opendap_requests_are_retried(monkeypatch):
    class Flaky:  # a server that refuses the first request
        calls = 0

        def __getitem__(self, key):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise RuntimeError("NetCDF: Access failure")
            return np.arange(3.0)

    monkeypatch.setattr(selection, "dap_slab", lambda var: 7)
    monkeypatch.setattr(selection.time, "sleep", lambda s: None)
    assert list(selection.dap_get(Flaky(), slice(None))) == [0, 1, 2] and Flaky.calls == 2


@pytest.mark.skipif(sys.platform == "win32", reason="a closed pipe raises EINVAL on Windows")
def test_output_piped_into_head_stops_quietly(tmp_path):
    path = tmp_path / "wide.nc"
    with netCDF4.Dataset(path, "w") as d:  # enough JSON to overflow a pipe buffer
        d.createDimension("x", 2)
        for i in range(2000):
            d.createVariable(f"v{i}", "f4", ("x",)).long_name = "a long description " * 4
    proc = subprocess.Popen(
        [sys.executable, "-m", "ncgaze", str(path), "--json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc.stdout.read(100)
    proc.stdout.close()
    assert proc.wait(timeout=60) == 0 and b"error" not in proc.stderr.read()


def test_a_bare_year_selects_that_year(sample, capsys):
    # Once read as a raw time value, '2000' snapped to whichever end of the axis was nearer.
    code, out, _ = run(capsys, sample, "tas", "--sel", "time=2000", "-P", "--ascii")
    assert code == 0 and "time = 2000-01-16 12:00 [0]" in out
    code, out, _ = run(capsys, sample, "flow", "--sel", "time=1999..2000", "-P", "--ascii")
    assert code == 0 and "time = " not in out  # the whole year, every step kept
    code, _, err = run(capsys, sample, "tas", "--sel", "time=2001..2002")
    assert code == 2 and "no values in range" in err


def test_ordinals():
    from ncgaze.coords import ordinal

    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 31, 102, 111)] == [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "11th",
        "12th",
        "13th",
        "21st",
        "31st",
        "102nd",
        "111th",
    ]


def test_mesh_nodes_are_drawn_as_a_map(tmp_path, capsys):
    path = make_points(str(tmp_path / "nodes.nc"))
    code, out, _ = run(capsys, path, "head", "-P", "--ascii", "--width", "70", "--height", "12")
    assert code == 0 and "map of 3,000 points along node  y: y [m]  x: x [m]" in out
    assert "time chosen automatically" in out
    assert max(len(line) for line in out.splitlines() if "|" in line) <= 70
    # The field rises to the east: the right half of the map is darker in the ramp.
    rows = [line.split("|", 1)[1] for line in out.splitlines() if "|" in line]
    ramp = " .:-=+*#%@"
    half = len(rows[0]) // 2
    left = [ramp.find(ch) for r in rows for ch in r[:half] if ch != " "]
    right = [ramp.find(ch) for r in rows for ch in r[half:] if ch != " "]
    assert np.mean(right) > np.mean(left)
    # One node is a time series.
    code, out, _ = run(capsys, path, "head", "--isel", "node=5", "-P", "--ascii")
    assert code == 0 and "along time" in out
    # A few points (stations, say) are a line plot unless a map is asked for.
    few = make_points(str(tmp_path / "few.nc"), n=50)
    code, out, _ = run(capsys, few, "head", "--isel", "time=0", "-P", "--ascii")
    assert code == 0 and "along node" in out
    code, out, _ = run(capsys, few, "head", "--isel", "time=0", "-P", "--plot", "map")
    assert code == 0 and "map of 50 points along node" in out


def test_reads_across_the_chunking_get_a_note(tmp_path, capsys, monkeypatch):
    path = str(tmp_path / "series.nc")
    with netCDF4.Dataset(path, "w") as d:  # chunked for time series at a point
        d.createDimension("time", 200)
        d.createDimension("node", 1000)
        v = d.createVariable("h", "f4", ("time", "node"), chunksizes=(200, 10))
        v[:] = 1.0
    monkeypatch.setattr(selection, "SLOW_READ_BYTES", 100_000)
    code, _, err = run(capsys, path, "h", "--isel", "time=0", "-P", "--ascii")
    assert code == 0 and "note: this reads 100 chunks (800.0 kB uncompressed) to get 4.0 kB" in err
    assert "chunks of 200 time × 10 node" in err
    code, _, err = run(capsys, path, "h", "--isel", "node=3", "-P", "--ascii")
    assert code == 0 and "note" not in err
    from ncgaze.tools import Toolbox

    with netCDF4.Dataset(path) as ds:
        r = Toolbox(ds, path).call("stats", {"variable": "h", "isel": "time=0"})
    assert json.loads(r.text)["note"].startswith("this reads 100 chunks")
    assert not selection.LISTENERS  # nothing left behind


def test_statistics_on_big_variables_say_so(sample, capsys, monkeypatch):
    # Without a terminal there is no spinner, so a long -s run says what it is reading.
    from ncgaze import cli

    monkeypatch.setattr(cli, "BIG_STATS_BYTES", 1000)
    code, _, err = run(capsys, sample, "-s")
    assert code == 0 and "note: computing statistics for tas reads" in err
    assert not stats.PROGRESS


def test_plots_are_not_dimmed_with_their_axis():
    # The axis labels are dim; the line and map pixels drawn after them must not be.
    from ncgaze.plot import heatmap, lineplot

    rows = lineplot(np.sin(np.arange(50.0)), max_width=40, max_rows=5)
    rows += heatmap(np.eye(4), vmin=0, vmax=1, cmap="viridis", max_width=40, max_rows=4)[:2]
    for row in rows[:5] + rows[-2:]:
        assert not row.style
        assert all("dim" not in str(span.style) for span in row.spans[1:])


def test_a_time_of_day_needs_a_day(tmp_path, capsys):
    from ncgaze.coords import parse_time

    with netCDF4.Dataset(tmp_path / "t.nc", "w") as ds:
        ds.createDimension("time", 1)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "hours since 2001-01-01"
        assert parse_time("2001-07-01T12", t) == parse_time("2001-07-01", t) + 12
        assert parse_time("2001-07-01 12:30", t) == parse_time("2001-07-01", t) + 12.5
        for text in ("2001-07T12", "2001-07 12:00"):  # not 12 July
            with pytest.raises(NcGazeError, match="cannot read"):
                parse_time(text, t)
