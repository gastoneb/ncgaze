"""Zarr stores must give the same answers as the NetCDF file they were written from."""

import functools
import json
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from ncgaze.cli import main
from ncgaze.tools import Toolbox
from ncgaze.zarrstore import is_zarr, open_dataset

from sample import make_sample

xr = pytest.importorskip("xarray")
zarr = pytest.importorskip("zarr")

VARS = ["tas", "anomaly", "flow", "station_name"]
# zarr-python 2 reads and writes only Zarr v2 stores; zarr-python 3 does both.
FORMATS = ["v2", "v3"] if int(zarr.__version__.split(".")[0]) >= 3 else ["v2"]


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "160")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("zarr")
    nc = make_sample(str(d / "sample.nc"))
    with xr.open_dataset(nc) as ds:
        for fmt in FORMATS:
            n = int(fmt[1])
            ds[VARS].to_zarr(d / f"{fmt}.zarr", mode="w", zarr_format=n, consolidated=n == 2)
    # A plain store, not written by xarray: nested groups, no dimension names, int fill 0.
    root = zarr.open_group(str(d / "plain.zarr"), mode="w")
    root.attrs["title"] = "plain"
    sub = root.create_group("model")
    a = sub.full(name="counts", shape=(4, 5), dtype="i4", fill_value=0)
    a[:] = np.arange(20).reshape(4, 5)
    a.attrs["units"] = "1"
    return {
        "nc": nc,
        "v2": str(d / "v2.zarr"),
        "v3": str(d / "v3.zarr"),
        "plain": str(d / "plain.zarr"),
    }


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize("fmt", FORMATS)
def test_values_match_netcdf(files, fmt):
    with netCDF4.Dataset(files["nc"]) as nc, open_dataset(files[fmt]) as z:
        assert z.data_model == f"ZARR {fmt}"
        for name in ("tas", "anomaly", "flow"):
            a, b = nc[name][:], z[name][:]
            assert z[name].dimensions == nc[name].dimensions
            assert np.array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b)), name
            assert np.allclose(a.compressed(), b.compressed()), name
        assert np.allclose(nc["time"][:], z["time"][:])
        assert z["time"].getncattr("units") == "days since 2000-01-01"
        assert list(z["station_name"][:]) == list(nc["station_name"][:])


@pytest.mark.parametrize("fmt", FORMATS)
def test_cli_overview_and_stats(files, fmt, capsys):
    code, out, _ = run(capsys, files[fmt], "-s")
    assert code == 0
    for text in (
        f"format       ZARR {fmt}",
        "2000-01-16 12:00 → 2000-06-15 00:00",
        "monthly",
        "-87.5 → 87.5 degrees_north",
        "Near-surface air temperature",
        "1.5%",
    ):
        assert text in out, text
    code, out, _ = run(capsys, files[fmt], "--json", "-s")
    tas = next(v for v in json.loads(out)["root"]["variables"] if v["name"] == "tas")
    with netCDF4.Dataset(files["nc"]) as nc:
        ref = nc["tas"][:].astype(float)
    assert tas["stats"]["missing"] == int(ref.mask.sum())
    assert tas["stats"]["mean"] == pytest.approx(float(ref.mean()), rel=1e-9)


@pytest.mark.parametrize("fmt", FORMATS)
def test_plots_and_selection(files, fmt, capsys):
    code, out, _ = run(capsys, files[fmt], "tas", "--sel", "time=2000-03-10", "--width", "80")
    assert code == 0 and "time = 2000-03-15 12:00 [2]" in out and "@" in out
    code, out, _ = run(capsys, files[fmt], "flow", "--isel", "station=1", "--ascii")
    assert code == 0 and "along time" in out


def test_tools_on_zarr(files):
    args = {"variable": "tas", "sel": "lat=40..60"}
    store = files[FORMATS[-1]]
    with netCDF4.Dataset(files["nc"]) as nc, open_dataset(store) as z:
        expect = json.loads(Toolbox(nc, files["nc"]).call("stats", args).text)
        got = json.loads(Toolbox(z, store).call("stats", args).text)
    for key in ("count", "valid", "missing", "min", "max", "mean", "max_at"):
        assert got[key] == expect[key], key


def test_plain_store(files, capsys):
    assert is_zarr(files["plain"])
    with open_dataset(files["plain"]) as z:
        counts = z.groups["model"]["counts"]
        assert counts.dimensions == ("counts_dim_0", "counts_dim_1")
        assert np.ma.count_masked(counts[:]) == 0  # fill_value 0 is data, not missing
    code, out, _ = run(capsys, files["plain"], "model/counts", "--ascii")
    assert code == 0 and "group /model" not in out and "statistics" in out
    code, out, _ = run(capsys, files["plain"])
    assert code == 0 and "group /model" in out and "plain" in out


def test_missing_store(files, capsys):
    code, _, _ = run(capsys, files["v2"].replace("v2", "nope"))
    assert code == 2


# --- URLs ----------------------------------------------------------------------------------


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def served(files):
    """The test files over HTTP on localhost."""
    handler = functools.partial(QuietHandler, directory=str(Path(files["v2"]).parent))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    "path, expected",
    [
        ("s3://bucket/store", True),
        ("gs://bucket/era5.zarr-v3", True),
        ("https://host/data/store.zarr/", True),
        ("https://host/thredds/dodsC/sst.nc", False),
        ("dap4://host/thredds/dap4/sst.nc", False),
    ],
)
def test_urls_are_classified_without_touching_disk(path, expected):
    assert is_zarr(path) == expected


def test_bad_opendap_url_is_reported_quietly(served, capfd):
    """libnetcdf's parser errors about the HTML 404 page stay out of the output."""
    code = main([f"{served}/sample.nc.missing"])
    out, err = capfd.readouterr()
    assert code == 2 and "cannot open" in err and "OPeNDAP" in err
    if sys.platform != "win32":  # whether a DLL's stderr follows fd 2 depends on its C runtime
        assert "<" not in out + err
