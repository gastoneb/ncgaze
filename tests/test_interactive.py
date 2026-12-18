"""Interactive maps: the key handling as a state machine, and one real session in a pty."""

import contextlib
import os
import sys
import time
from dataclasses import replace

import netCDF4
import pytest

from ncgaze.interactive import apply, carry_out, decode, initial, matches, render
from ncgaze.view import PlotOptions

from sample import make_points, make_sample


@pytest.fixture
def sample(tmp_path):
    return make_sample(str(tmp_path / "sample.nc"))


def keys(state, shape, *pressed):
    for k in pressed:
        state = apply(state, k, shape)
    return state


def test_pan_zoom_and_step(sample):
    with netCDF4.Dataset(sample) as ds:
        var = ds["tas"]  # time, lat, lon
        s, _ = initial(ds, var, PlotOptions())
        lat, full = s.kept[0], dict(s.window)
        zoomed = keys(s, var.shape, "+")
        assert all(b - a < full[i][1] - full[i][0] for i, (a, b) in zoomed.window.items())
        north = keys(zoomed, var.shape, "w")
        assert north.window[lat][0] > zoomed.window[lat][0]  # latitude ascends: up is +index
        assert keys(north, var.shape, "0").window == full
        assert keys(s, var.shape, "-").window == full  # cannot zoom out past the whole map
        assert keys(s, var.shape, "]", "]", "[").fixed[0] == 1
        assert keys(s, var.shape, "}", "}", "}").fixed[0] == var.shape[0] - 1  # clamped
        assert keys(s, var.shape, "+", "+", "+", "+", "+", "+", "+", "+").message
        assert keys(s, var.shape, "q") is None and keys(s, var.shape, "f").frozen is False
        shown, lines = render(ds, var, keys(s, var.shape, "]"), PlotOptions(), 80, 30, True)
        assert "time 2000-02-15 [2/6]" in lines[0].plain
        assert s.scale is None and shown.scale is not None  # frozen at the first frame


def test_mesh_maps_zoom_in_their_own_units(tmp_path):
    path = make_points(str(tmp_path / "nodes.nc"))
    with netCDF4.Dataset(path) as ds:
        var = ds["head"]
        s, _ = initial(ds, var, PlotOptions())
        x0, x1, *_ = s.bbox
        z = keys(s, var.shape, "+", "d")
        assert z.bbox[1] - z.bbox[0] == pytest.approx((x1 - x0) / 2) and z.bbox[0] > x0
        assert "map of" in render(ds, var, z, PlotOptions(), 80, 30, True)[1][3].plain


def test_go_to_switch_colours_and_save(sample, tmp_path, monkeypatch):
    with netCDF4.Dataset(sample) as ds:
        tas = ds["tas"]
        s, _ = initial(ds, tas, PlotOptions())
        s = keys(s, tas.shape, "]", "+", "w")  # February, zoomed in to the north
        go = PlotOptions()

        typed = keys(s, tas.shape, "g", *"2000-04-1q", "backspace", "4", "enter")
        assert typed.command == ("goto", "2000-04-14") and typed.prompt is None
        assert carry_out(typed, ds, tas, go)[0].fixed[0] == 3
        assert carry_out(keys(s, tas.shape, "g", "#", "6", "enter"), ds, tas, go)[0].fixed[0] == 5
        bad = carry_out(keys(s, tas.shape, "g", "#", "9", "enter"), ds, tas, go)[0]
        assert "#1 to #6" in bad.message and bad.fixed == s.fixed
        assert keys(s, tas.shape, "g", "x", "esc").fixed == s.fixed

        # Another variable on the same grid keeps the day and the part of the map.
        assert [v.name for v in matches(ds, tas, "a")] == ["tas", "ua", "anomaly"]
        listing = render(ds, tas, keys(s, tas.shape, "v", "u"), go, 80, 30, True)[1]
        assert "ua" in listing[2].plain and len(listing) == 3
        moved, ua = carry_out(keys(s, tas.shape, "v", "u", "a", "enter"), ds, tas, go)
        assert ua.name == "ua" and moved.fixed[0] == 1 and moved.fixed[1] == 0
        assert moved.window == {2: s.window[1], 3: s.window[2]} and moved.layer == 0
        assert carry_out(keys(s, tas.shape, "v", "3", "enter"), ds, tas, go)[1].name == "anomaly"

        assert keys(s, tas.shape, "c").cmap == "viridis"
        assert keys(s, tas.shape, *"ccccc").cmap == "auto"
        r = keys(replace(s, scale=(0, 1)), tas.shape, "r")
        assert r.robust and r.scale is None
        assert render(ds, tas, r, go, 80, 30, True)[0].scale != (0, 1)

        pytest.importorskip("matplotlib")
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
        saved = carry_out(keys(s, tas.shape, "p"), ds, tas, go)[0]
        assert saved.message.startswith("saved ") and saved.message.endswith(".png")
        assert len(list((tmp_path / "cache" / "ncgaze" / "plots").glob("*-tas.png"))) == 1


def test_key_decoding():
    codes = ("\x1b[A", "\x1bOD", "\x1b", "\t", "\r", "\x7f", "W", "+")
    assert [decode(c) for c in codes] == [
        "up",
        "left",
        "esc",
        "tab",
        "enter",
        "backspace",
        "W",
        "+",
    ]
    with pytest.raises(KeyboardInterrupt):
        decode("\x03")


@pytest.mark.skipif(sys.platform == "win32", reason="pseudo-terminals are POSIX")
def test_a_session_in_a_terminal(sample, tmp_path):
    import fcntl
    import pty
    import select
    import struct
    import termios

    pid, fd = pty.fork()
    if pid == 0:  # the child: ncgaze in a 100 x 30 terminal
        os.environ.update(TERM="xterm-256color", COLUMNS="100", LINES="30")
        os.environ["XDG_CACHE_HOME"] = str(tmp_path)
        os.execv(sys.executable, [sys.executable, "-m", "ncgaze", sample, "tas", "-i"])
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    out = b""

    def read_until(text: bytes, timeout: float = 20) -> None:
        nonlocal out
        end = time.monotonic() + timeout
        while text not in out and time.monotonic() < end:
            if select.select([fd], [], [], 0.1)[0]:
                try:
                    out += os.read(fd, 65536)
                except OSError:
                    break
        assert text in out, out[-2000:]

    read_until(b"[1/6]")
    os.write(fd, b"]")
    read_until(b"[2/6]")
    os.write(fd, b"+")
    read_until(b"zoom \xc3\x972")
    os.write(fd, b"\x1b[A")  # an arrow key
    os.write(fd, b"g#5\r")
    read_until(b"[5/6]")
    os.write(fd, b"v")
    read_until(b"show variable")
    os.write(fd, "é".encode())  # two bytes, one character
    read_until("é".encode())
    assert "\ufffd".encode() not in out
    os.write(fd, b"\x1b")
    os.write(fd, b"p")
    read_until(b"saved ")
    os.write(fd, b"q")
    # Keep reading while it exits: a frame is tens of kB, more than the pty buffer holds.
    end = time.monotonic() + 20
    status = None
    while status is None and time.monotonic() < end:
        if select.select([fd], [], [], 0.1)[0]:
            with contextlib.suppress(OSError):
                out += os.read(fd, 65536)
        done, code = os.waitpid(pid, os.WNOHANG)
        status = code if done else None
    os.close(fd)
    if status is None:
        os.kill(pid, 9)
    assert status is not None and os.waitstatus_to_exitcode(status) == 0
    # Every frame starts at the top left, inside a synchronized update: drawn from where the
    # previous frame left the cursor, it would scroll the whole terminal.
    frames = out.count(b"\x1b[?2026h\x1b[H")
    assert frames >= 3 and frames == out.count(b"\x1b[?2026l")
    assert len(list(tmp_path.glob("ncgaze/plots/*-tas.png"))) == 1


def test_needs_a_terminal(sample, capsys):
    from ncgaze.cli import main

    assert main([sample, "tas", "-i"]) == 2
    assert "needs a terminal" in capsys.readouterr().err
