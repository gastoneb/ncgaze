"""GRIB files through cfgrib and ecCodes, and plain HDF5 files through libnetcdf."""

import json
import os
import shutil
import time

import numpy as np
import pytest

from ncgaze.cli import main
from ncgaze.tools import Toolbox
from ncgaze.zarrstore import open_dataset

from sample import make_grib


def run(capsys, *args):
    code = main([str(a) for a in args])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.fixture
def grib(tmp_path):
    return make_grib(str(tmp_path / "forecast.grib2"))


def test_grib_overview_splits_mixed_levels_into_groups(grib, tmp_path, capsys):
    code, out, _ = run(capsys, grib, "--color", "never")
    assert code == 0 and "GRIB2" in out
    for group in ("heightAboveGround_2", "heightAboveGround_10", "isobaricInhPa"):
        assert f"group /{group}" in out
    assert "2024-01-01 00:00 → 2024-01-01 12:00" in out
    assert os.listdir(tmp_path) == ["forecast.grib2"]  # no .idx file left next to the data


def test_grib_values_and_tools(grib, capsys):
    with open_dataset(grib) as ds:
        t = ds.groups["isobaricInhPa"].variables["t"]
        assert t.dimensions == ("time", "isobaricInhPa", "latitude", "longitude")
        assert t.chunking() == [1, 1, 5, 8]  # one message per field
        expect = 250 + 1 + np.arange(40.0).reshape(5, 8) / 10  # 500 hPa at 12:00
        np.testing.assert_allclose(t[1, 1], expect, rtol=1e-5)
        np.testing.assert_allclose(t[0, [0, 1], 0, 0], [270, 250], rtol=1e-5)
        box = Toolbox(ds, grib)
        r = json.loads(box.call("stats", {"variable": "isobaricInhPa/t", "isel": "time=1"}).text)
        assert r["weighting"] == "cos(latitude)" and r["count"] == 80
        assert not box.call("plot", {"variable": "heightAboveGround_10/u10"}).is_error
    code, out, _ = run(capsys, grib, "heightAboveGround_2/t2m", "-P", "--ascii")
    assert code == 0 and "y: latitude [degrees_north]  x: longitude [degrees_east]" in out


def test_grib_is_recognised_without_an_extension(grib, tmp_path, capsys):
    plain = tmp_path / "download"
    shutil.copy(grib, plain)
    code, out, _ = run(capsys, plain, "--color", "never")
    assert code == 0 and "GRIB2" in out


def test_plain_hdf5(tmp_path, capsys):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "instrument.h5"
    with h5py.File(path, "w") as f:  # written without NetCDF's dimension scales
        f.create_dataset("flags", data=np.zeros(4, dtype=[("code", "i4"), ("score", "f8")]))
        f.create_dataset("empty", shape=(0, 3), dtype="f4")
        f.create_group("grid").create_dataset("radiance", data=np.ones((3, 6, 8), "f4"))
    code, out, _ = run(capsys, path, "--color", "never")
    assert code == 0 and "format    HDF5" in out and "without named dimensions" in out
    code, out, _ = run(capsys, path, "flags", "--color", "never")
    assert code == 0 and "compound (code int32, score float64)" in out
    code, out, _ = run(capsys, path, "empty", "-P")
    assert code == 0 and "nothing to plot: the selection has no values" in out
    code, out, _ = run(capsys, path, "grid/radiance", "-P", "--ascii")
    assert code == 0 and "y: phony_dim_1" in out


def test_grib_index_is_kept_in_the_cache(grib, monkeypatch, tmp_path):
    from cfgrib import messages

    from ncgaze import cache_dir

    folder = cache_dir("grib")
    folder.mkdir(parents=True)
    stale = folder / "unused.idx"
    stale.write_bytes(b"")
    os.utime(stale, (1, 1))  # opened long ago: forgotten
    open_dataset(grib).close()
    assert [p.suffix for p in folder.iterdir()] == [".idx"]
    built = []
    real = messages.FileIndex.from_fieldset.__func__
    monkeypatch.setattr(
        messages.FileIndex,
        "from_fieldset",
        classmethod(lambda cls, *a, **k: built.append(1) or real(cls, *a, **k)),
    )
    open_dataset(grib).close()
    assert not built  # read from the cache
    os.utime(grib, (time.time() + 10, time.time() + 10))  # the file changed
    open_dataset(grib).close()
    assert built and len(list(folder.iterdir())) == 2
    assert os.listdir(tmp_path) == ["forecast.grib2"]
