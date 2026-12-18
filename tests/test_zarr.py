"""Zarr stores must give the same answers as the NetCDF file they were written from, also when
read over HTTP."""

import functools
import json
import math
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from ncgaze import NcGazeError, cli, describe, zarrstore
from ncgaze.cli import main
from ncgaze.mcpserver import Files
from ncgaze.selection import read
from ncgaze.tools import Toolbox
from ncgaze.zarrstore import is_zarr, open_dataset

from sample import make_sample

xr = pytest.importorskip("xarray")
zarr = pytest.importorskip("zarr")

VARS = ["tas", "anomaly", "flow", "station_name"]
# zarr-python 2 reads and writes only Zarr v2 stores; zarr-python 3 does both.
ZARR3 = int(zarr.__version__.split(".")[0]) >= 3
FORMATS = ["v2", "v3"] if ZARR3 else ["v2"]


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


# --- remote stores -------------------------------------------------------------------------


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def served(files):
    """The stores' directory over HTTP on localhost, like a bucket with directory listings."""
    handler = functools.partial(QuietHandler, directory=str(Path(files["v2"]).parent))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def remote(served):
    if not ZARR3:
        pytest.skip("remote stores need zarr-python 3")
    pytest.importorskip("fsspec")
    pytest.importorskip("aiohttp")
    return served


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


@pytest.mark.parametrize("fmt", FORMATS)
def test_store_over_http_matches_local(files, remote, fmt, capsys):
    url = f"{remote}/{fmt}.zarr"  # v2 has consolidated metadata, v3 is listed directory by dir
    local = json.loads(run(capsys, files[fmt], "--json")[1])
    code, out, _ = run(capsys, url, "--json")
    assert code == 0
    got = json.loads(out)
    assert got["file"] == url and got["size_bytes"] is None
    assert got["root"] == local["root"]
    code, out, _ = run(capsys, url, "tas", "--sel", "time=2000-03-10", "--width", "80")
    assert code == 0 and "time = 2000-03-15 12:00 [2]" in out and "statistics" in out

    args = {"variable": "flow", "sel": "station=Winnipeg"}
    with open_dataset(files[fmt]) as z:
        expect = Toolbox(z, files[fmt]).call("stats", args).text
    box = Files().toolbox(url)
    assert box.path == url and box.call("stats", args).text == expect


def test_files_reopens_urls_after_a_while(remote, monkeypatch):
    files, url = Files(), f"{remote}/v3.zarr"
    first = files.toolbox(url)
    assert files.toolbox(url) is first
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + Files.URL_TTL + 1)
    assert files.toolbox(url) is not first
    files.close()


def test_remote_reads_are_capped(remote, monkeypatch, capsys):
    url = f"{remote}/v3.zarr"
    monkeypatch.setattr(zarrstore, "REMOTE_READ_LIMIT", 1000)
    code, _, err = run(capsys, url, "tas", "-P")
    assert code == 2 and "from a remote store" in err
    assert "remote store" in Files().toolbox(url).call("stats", {"variable": "tas"}).text
    monkeypatch.setattr(cli, "REMOTE_STATS_LIMIT", 100)
    code, _, err = run(capsys, url, "-s")
    assert code == 2 and "allowed for remote data" in err


def test_missing_remote_store(remote, capsys):
    code, _, err = run(capsys, f"{remote}/nope.zarr")
    assert code == 2 and "nope.zarr" in err


def test_bad_opendap_url_is_reported_quietly(served, capfd):
    """libnetcdf's parser errors about the HTML 404 page stay out of the output."""
    code = main([f"{served}/sample.nc.missing"])
    out, err = capfd.readouterr()
    assert code == 2 and "cannot open" in err and "OPeNDAP" in err
    if sys.platform != "win32":  # whether a DLL's stderr follows fd 2 depends on its C runtime
        assert "<" not in out + err


@pytest.mark.skipif(ZARR3, reason="zarr-python 2 only")
def test_remote_needs_zarr3(capsys):
    code, _, err = run(capsys, "s3://bucket/store.zarr")
    assert code == 2 and "zarr-python 3" in err


# Real public stores; run with `pytest -m network`.


@pytest.mark.network
@pytest.mark.parametrize(
    "url, text",
    [
        ("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", "2m_temperature"),
        ("s3://noaa-nwm-retrospective-2-1-zarr-pds/chrtout.zarr", "streamflow"),
        ("https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2/sst.mnmean.nc", "sst"),
    ],
)
def test_public_overview(url, text, capsys):
    if "://psl" not in url and not ZARR3:
        pytest.skip("remote Zarr needs zarr-python 3")
    start = time.monotonic()
    code, out, err = run(capsys, url)
    assert code == 0, err
    assert text in out and time.monotonic() - start < 60


def test_strided_reads_count_against_the_remote_limit(tmp_path):
    # Thinning reads netCDF in slabs; a remote store must still see one read, or each slab
    # would pass the download limit on its own while the total is far larger.
    store = str(tmp_path / "steps.zarr")
    a = zarr.open_group(store, mode="w").full(
        name="v", shape=(40, 10, 10), chunks=(1, 10, 10), dtype="f4", fill_value=0
    )
    a[:] = np.arange(4000, dtype="f4").reshape(40, 10, 10)
    every_other_step = [slice(None, None, 2), slice(None), slice(None)]
    with open_dataset(store) as z:
        assert read(z["v"], every_other_step, slab=100).shape == (20, 10, 10)
        z.read_limit = 4000  # bytes; the 20 chunks this touches hold 8000
        with pytest.raises(NcGazeError, match="would fetch 20 chunks"):
            read(z["v"], every_other_step, slab=100)


def test_remote_coordinates_in_many_chunks_are_read_at_the_ends(tmp_path):
    store = str(tmp_path / "steps.zarr")
    a = zarr.open_group(store, mode="w").full(
        name="t", shape=(1000,), chunks=(5,), dtype="f8", fill_value=0
    )
    a[:] = np.arange(1000.0) * 2
    with open_dataset(store) as z:
        assert describe.coord_summary(z["t"])["order"] == "ascending"  # local: read in full
        z.read_limit = 10**9  # as for a remote store
        s = describe.coord_summary(z["t"])
    assert (s["first"], s["last"], s["step"]) == (0, 1998, "Δ 2 (from first step)")
    assert "order" not in s


@pytest.mark.skipif(not ZARR3, reason="zarr-python 3 string arrays")
def test_string_coordinates_label_a_selection(tmp_path):
    # zarr-python 3 returns a string value as a 0-d array, which once went through float().
    store = str(tmp_path / "s.zarr")
    g = zarr.open_group(store, mode="w")
    v = g.create_array("snw", shape=(3, 5), dtype="f4", dimension_names=["time", "node"])
    v[:] = np.arange(15, dtype="f4").reshape(3, 5)
    v.attrs["coordinates"] = "domain"
    g.create_array("domain", shape=(5,), dtype=str, dimension_names=["node"])[:] = np.array(
        ["pm", "pm", "ab", "ab", "pm"]
    )
    with open_dataset(store) as z:
        r = Toolbox(z, store).call("stats", {"variable": "snw", "isel": "node=2"})
    assert not r.is_error, r.text
    assert "domain=ab" in json.loads(r.text)["selection"]["node"]
    assert main([store, "snw", "--isel", "node=2", "-P"]) == 0


# --- stores chunked badly for what is asked of them (#18) --------------------------------


def chunked_store(path, chunks, time_chunk=1):
    """A store of 40 times x 6 x 8 in the given chunks, with its time in chunks of time_chunk."""
    data = np.arange(40 * 6 * 8, dtype="f4").reshape(40, 6, 8)
    ds = xr.Dataset(
        {"v": (("time", "y", "x"), data)},
        coords={"time": np.arange(40.0), "y": np.arange(6.0), "x": np.arange(8.0)},
    )
    ds.time.attrs["units"] = "hours since 2000-01-01"
    enc = {"v": {"chunks": chunks}, "time": {"chunks": (time_chunk,)}}
    ds.to_zarr(path, mode="w", encoding=enc, consolidated=False)
    return str(path), data


def test_overview_of_a_store_in_many_files(tmp_path, monkeypatch):
    path, _ = chunked_store(tmp_path / "many.zarr", (1, 1, 1))  # 1920 chunk files
    monkeypatch.setattr(describe, "LOCAL_COORD_CHUNKS", 10)
    monkeypatch.setattr(describe, "SIZE_SECONDS", 0)
    with open_dataset(path) as ds:
        info = describe.describe_file(path, ds, ds)
    assert info["size_partial"] and info["size_bytes"] > 0
    time = next(v for v in info["root"]["variables"] if v["name"] == "time")["coordinate"]
    assert time["first"] == "2000-01-01 00:00" and time["last"] == "2000-01-02 15:00"
    assert time["step"] == "1 hour (from first step)"  # read from its ends: 40 chunks


@pytest.mark.parametrize("chunks", [(1, 6, 8), (40, 2, 2), (7, 4, 3)])
def test_stats_and_steps_alike_in_any_chunking(tmp_path, chunks):
    path, data = chunked_store(tmp_path / "s.zarr", chunks)
    with open_dataset(path) as ds:
        v = ds["v"]
        calls = []
        real = v._array
        v._array = type("Counted", (), {
            "__getitem__": lambda self, k: calls.append(k) or real[k],
            "dtype": real.dtype, "chunks": real.chunks,
        })()  # fmt: skip
        assert describe.compute_stats(v, limit=100)["mean"] == pytest.approx(data.mean())
        calls.clear()
        for t in range(40):  # one step after another, as in an interactive map
            np.testing.assert_array_equal(v[t, 1:5:2, :], data[t, 1:5:2, :])
        # Each chunk's depth read once, after a first step read alone
        assert len(calls) == (40 if chunks[0] == 1 else 1 + math.ceil(40 / chunks[0]))
        calls.clear()
        v[3, 0:2, :]  # another region: read alone, as it may be a pan, not a step
        assert len(calls) == 1
        kept = [k for k in zarrstore._CACHE if k[0] == id(v._array)]
        assert kept or chunks[0] == 1
    assert not [k for k in zarrstore._CACHE if k[0] == id(v._array)]  # closing frees them


def test_files_reopens_a_store_appended_to(tmp_path):
    path, data = chunked_store(tmp_path / "grows.zarr", (1, 6, 8))
    for folder in (tmp_path / "grows.zarr", *(tmp_path / "grows.zarr").rglob("*")):
        os.utime(folder, (1, 1))  # an old store: what the append writes is newer
    files = Files()
    first = files.toolbox(path)
    assert first.ds["v"].shape == (40, 6, 8)
    more = xr.Dataset(
        {"v": (("time", "y", "x"), data[:2])},
        coords={"time": [40.0, 41.0], "y": np.arange(6.0), "x": np.arange(8.0)},
    )
    more.to_zarr(path, append_dim="time", consolidated=False)
    os.utime(path, (1, 1))  # the store's own folder may keep its time
    box = files.toolbox(path)
    assert box is not first and box.ds["v"].shape == (42, 6, 8)
    files.close()
