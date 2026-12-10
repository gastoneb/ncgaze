"""Interactive maps: the key handling as a state machine, and one real session in a pty."""

import contextlib
import os
import sys
import time

import netCDF4
import pytest

from ncgaze.interactive import apply, decode, initial, render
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
        lines = render(ds, var, keys(s, var.shape, "]"), PlotOptions(), 80, 30, True)
        assert "time 2000-02-15 [2/6]" in lines[0].plain


def test_mesh_maps_zoom_in_their_own_units(tmp_path):
    path = make_points(str(tmp_path / "nodes.nc"))
    with netCDF4.Dataset(path) as ds:
        var = ds["head"]
        s, _ = initial(ds, var, PlotOptions())
        x0, x1, *_ = s.bbox
        z = keys(s, var.shape, "+", "d")
        assert z.bbox[1] - z.bbox[0] == pytest.approx((x1 - x0) / 2) and z.bbox[0] > x0
        assert "map of" in render(ds, var, z, PlotOptions(), 80, 30, True)[2].plain


def test_key_decoding():
    assert [decode(c) for c in ("\x1b[A", "\x1bOD", "\x1b", "\t", "W", "+")] == [
        "up",
        "left",
        "esc",
        "tab",
        "w",
        "+",
    ]
    with pytest.raises(KeyboardInterrupt):
        decode("\x03")


@pytest.mark.skipif(sys.platform == "win32", reason="pseudo-terminals are POSIX")
def test_a_session_in_a_terminal(sample):
    import fcntl
    import pty
    import select
    import struct
    import termios

    pid, fd = pty.fork()
    if pid == 0:  # the child: ncgaze in a 100 x 30 terminal
        os.environ.update(TERM="xterm-256color", COLUMNS="100", LINES="30")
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


def test_needs_a_terminal(sample, capsys):
    from ncgaze.cli import main

    assert main([sample, "tas", "-i"]) == 2
    assert "needs a terminal" in capsys.readouterr().err
