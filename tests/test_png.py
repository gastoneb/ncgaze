import pytest

from ncgaze.cli import main
from ncgaze.describe import find_variable
from ncgaze.selection import parse_assignments as pa
from ncgaze.view import PlotOptions
from ncgaze.zarrstore import open_dataset

from sample import make_sample

pytest.importorskip("matplotlib")

from ncgaze.figure import render

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return make_sample(str(tmp_path_factory.mktemp("png") / "sample.nc"))


@pytest.mark.parametrize(
    "variable, options, words",
    [
        ("tas", PlotOptions(isel=pa(["time=0"])), ["map of tas", "time = 2000-01-16"]),
        ("tas", PlotOptions(sel=pa(["lat=40", "lon=0"])), ["line of tas"]),  # time axis
        ("flow", PlotOptions(mode="line", isel=pa(["time=0"])), ["line of flow"]),  # station bars
        ("ua", PlotOptions(isel=pa(["time=0", "lon=0"])), ["map of ua"]),  # positive=down
        ("tas", PlotOptions(mode="hist"), ["hist of tas", "missing"]),
    ],
)
def test_render(sample, variable, options, words):
    with open_dataset(sample) as ds:
        png, caption = render(*find_variable(ds, None, variable), options)
    assert png.startswith(PNG) and len(png) > 5000
    assert all(w in caption for w in words), caption


def test_render_refuses_a_single_value(sample):
    from ncgaze import NcGazeError

    with open_dataset(sample) as ds, pytest.raises(NcGazeError, match="single value"):
        render(*find_variable(ds, None, "tas"), PlotOptions(isel=pa(["time=0,lat=0,lon=0"])))


def test_cli_png(sample, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")  # the saved path must not wrap, however long it is
    out = tmp_path / "map.png"
    assert main([sample, "tas", "--isel", "time=0", "-P", "--png", str(out)]) == 0
    assert out.read_bytes().startswith(PNG) and f"saved {out}" in capsys.readouterr().out
    assert main([sample, "--png", str(out)]) == 2
    assert main([sample, "tas", "--png", str(tmp_path / "map.jpg")]) == 2


def test_maps_have_coastlines(sample, monkeypatch):
    from ncgaze import figure

    drawn = []
    real = figure.coast_outline
    monkeypatch.setattr(figure, "coast_outline", lambda *a: drawn.append(real(*a)) or drawn[-1])
    with open_dataset(sample) as ds:
        group, var = find_variable(ds, None, "tas")
        with_coast, _ = render(group, var, PlotOptions(isel=pa(["time=0"])))
        without, _ = render(group, var, PlotOptions(isel=pa(["time=0"]), coast=False))
    assert len(drawn) == 1 and drawn[0] is not None and with_coast != without
