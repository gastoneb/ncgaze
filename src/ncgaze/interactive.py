"""Full-screen interactive maps: pan, zoom and step through layers with the keyboard.

The view is a plain State, changed by apply(state, key); render() draws a State with the same
code as the non-interactive plots. Each frame reads only the visible window, at the
resolution the terminal can show, so zooming in on a large file reads a small region at full
resolution and zooming out reads a thinned whole.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
from dataclasses import dataclass, field, replace

import numpy as np
from rich.console import Console, Group
from rich.control import Control
from rich.text import Text

from . import NcGazeError
from .coords import dim_labels, is_numeric
from .view import PlotOptions, map_flipped, plot_lines, prepare, scale, selection_text

HELP = [
    ("arrows, w a s d", "pan"),
    ("+ -", "zoom in, out"),
    ("[ ]", "previous, next layer (time, level, ...)"),
    ("{ }", "ten layers back, forward"),
    ("tab", "choose which dimension [ ] steps through"),
    ("f", "freeze or free the colour scale"),
    ("0", "back to the whole map"),
    ("?", "this help"),
    ("q, esc", "quit"),
]
MIN_CELLS = 4  # the smallest window, in grid cells along each axis
# Synchronized output (DEC mode 2026): the terminal shows a frame only once all of it has
# arrived, instead of drawing tens of kB of colour codes as they come. Terminals without it
# ignore the codes.
BEGIN_FRAME, END_FRAME = "\x1b[?2026h", "\x1b[?2026l"


# --- state ----------------------------------------------------------------------


@dataclass(frozen=True)
class State:
    kept: tuple[int, ...]  # the map's dimensions: (y, x), or (point dimension,)
    fixed: dict  # every other dimension -> its index
    window: dict = field(default_factory=dict)  # grid maps: dimension -> (start, stop)
    bounds: dict = field(default_factory=dict)  # the window when fully zoomed out
    up: int = 1  # +1 if a larger y index is further up the screen, else -1
    bbox: tuple | None = None  # maps of points: (x0, x1, y0, y1)
    bbox_full: tuple | None = None
    layers: tuple[int, ...] = ()  # fixed dimensions longer than 1, which [ ] can step
    layer: int | None = None  # the one [ ] steps now
    scale: tuple | None = None  # (vmin, vmax), frozen so layers compare like with like
    frozen: bool = True
    help: bool = False
    message: str = ""


def initial(group, var, opts: PlotOptions) -> tuple[State, object]:
    """The first State, from the command line's selection, and the plan of the first frame."""
    if not is_numeric(var):
        raise NcGazeError(f"{var.name!r} is not numeric; nothing to map")
    plan = prepare(group, var, replace(opts, mode="map"))
    kept = tuple(plan.kept)
    fixed = {i: ix for i, ix in enumerate(plan.used) if not isinstance(ix, slice)}
    layers = tuple(i for i in fixed if var.shape[i] > 1)
    state = State(kept=kept, fixed=fixed, layers=layers, layer=layers[0] if layers else None)
    if plan.points is not None:
        y, x = plan.points[3], plan.points[4]
        ok = np.isfinite(x) & np.isfinite(y)
        box = (float(x[ok].min()), float(x[ok].max()), float(y[ok].min()), float(y[ok].max()))
        state = replace(state, bbox=box, bbox_full=box)
    else:
        window = {}
        for i in kept:
            start, stop, _ = plan.used[i].indices(var.shape[i])
            window[i] = (start, max(stop, start + 1))
        up = 1 if map_flipped(group, var, plan) else -1
        state = replace(state, window=window, bounds=dict(window), up=up)
    lo, hi, _ = scale(plan.data, opts)
    return replace(state, scale=(lo, hi)), plan


def apply(state: State, key: str, shape: tuple) -> State | None:
    """The State after a key, or None to quit."""
    state = replace(state, message="")
    if state.help and key not in ("q", "esc"):
        return replace(state, help=False)
    if key in ("q", "esc"):
        return None
    moves = {"up": (1, 0), "w": (1, 0), "down": (-1, 0), "s": (-1, 0)}
    moves |= {"left": (0, -1), "a": (0, -1), "right": (0, 1), "d": (0, 1)}
    if key in moves:
        return _pan(state, *moves[key])
    if key in ("+", "="):
        return _zoom(state, 0.5)
    if key in ("-", "_"):
        return _zoom(state, 2.0)
    if key in "[]{}" and len(key) == 1:
        return _step(state, {"[": -1, "]": 1, "{": -10, "}": 10}[key], shape)
    if key == "tab":
        if len(state.layers) < 2:
            return replace(state, message="no other dimension to step through")
        i = state.layers.index(state.layer)
        return replace(state, layer=state.layers[(i + 1) % len(state.layers)])
    if key == "f":
        return replace(state, frozen=not state.frozen)
    if key == "0":
        return replace(state, window=dict(state.bounds), bbox=state.bbox_full)
    if key == "?":
        return replace(state, help=True)
    return state


def _pan(state: State, dy: int, dx: int) -> State:
    """Move a quarter of the window; dy=1 shows what is above, dx=1 what is to the right."""
    if state.bbox is not None:
        x0, x1, y0, y1 = state.bbox
        fx0, fx1, fy0, fy1 = state.bbox_full
        sx, sy = (x1 - x0) / 4 * dx, (y1 - y0) / 4 * dy
        sx = min(max(sx, fx0 - x0), fx1 - x1)
        sy = min(max(sy, fy0 - y0), fy1 - y1)
        return replace(state, bbox=(x0 + sx, x1 + sx, y0 + sy, y1 + sy))
    window = dict(state.window)
    for i, move in zip(state.kept, (dy * state.up, dx), strict=True):
        start, stop = window[i]
        lo, hi = state.bounds[i]
        shift = max(1, (stop - start) // 4) * move
        shift = min(max(shift, lo - start), hi - stop)
        window[i] = (start + shift, stop + shift)
    return replace(state, window=window)


def _zoom(state: State, factor: float) -> State:
    """Shrink (factor < 1) or grow the window about its centre, within the full map."""
    if state.bbox is not None:
        x0, x1, y0, y1 = state.bbox
        fx0, fx1, fy0, fy1 = state.bbox_full
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hx = min((x1 - x0) * factor, fx1 - fx0) / 2 or 1e-9
        hy = min((y1 - y0) * factor, fy1 - fy0) / 2 or 1e-9
        if factor < 1 and hx < (fx1 - fx0) / 2000:
            return replace(state, message="zoomed in as far as it goes")
        cx = min(max(cx, fx0 + hx), fx1 - hx)
        cy = min(max(cy, fy0 + hy), fy1 - hy)
        return replace(state, bbox=(cx - hx, cx + hx, cy - hy, cy + hy))
    window = dict(state.window)
    for i in state.kept:
        start, stop = window[i]
        lo, hi = state.bounds[i]
        size = min(hi - lo, max(min(MIN_CELLS, hi - lo), round((stop - start) * factor)))
        centre = (start + stop) / 2
        start = round(min(max(centre - size / 2, lo), hi - size))
        window[i] = (start, start + size)
    if window == state.window and factor < 1:
        return replace(state, message="zoomed in as far as it goes")
    return replace(state, window=window)


def _step(state: State, n: int, shape: tuple) -> State:
    if state.layer is None:
        return replace(state, message="nothing to step through: the map uses every dimension")
    fixed = dict(state.fixed)
    fixed[state.layer] = min(max(fixed[state.layer] + n, 0), shape[state.layer] - 1)
    return replace(state, fixed=fixed)


# --- drawing --------------------------------------------------------------------


def options(state: State, var, opts: PlotOptions, width: int, height: int) -> PlotOptions:
    """Plot options that draw this State: the window as an index selection, the other
    dimensions fixed, and a read limit of about the pixels on screen."""
    isel = {var.dimensions[i]: str(ix) for i, ix in state.fixed.items()}
    for i, (start, stop) in state.window.items():
        isel[var.dimensions[i]] = f"{start}:{stop}"
    vmin, vmax = (opts.vmin, opts.vmax)
    if state.frozen and state.scale is not None:
        vmin, vmax = state.scale
    return replace(
        opts,
        mode="map",
        isel=isel,
        sel={},
        vmin=vmin,
        vmax=vmax,
        width=width,
        height=height,
        # A grid map reads its window at screen resolution. A map of points zooms by region,
        # not by index, so it reads every point (up to the usual limit) and bins them.
        limit=None if state.bbox is not None else max(10_000, 8 * width * height),
        bbox=state.bbox,
    )


def render(group, var, state: State, opts: PlotOptions, width: int, height: int, ascii: bool):
    """The lines of one frame."""
    if state.help:
        lines = [Text("ncgaze interactive", style="bold"), Text()]
        for keys, what in HELP:
            lines.append(Text.assemble((f"  {keys:<18}", "bold"), what))
        lines += [Text(), Text("press any key to go back", style="dim")]
        return lines
    rows = max(5, height - 9)  # status, selection, title, axis, labels and colour bar
    o = options(state, var, opts, width, rows)
    plan = prepare(group, var, o)
    lines = [_status(group, var, state, width)]
    sel = selection_text(group, var, plan.used)
    if sel is not None:
        lines.append(sel)
    lines += plot_lines(group, var, o, plan, width, rows, ascii)
    return lines


def _status(group, var, state: State, width: int) -> Text:
    parts = [var.name]
    if state.layer is not None:
        dim = var.dimensions[state.layer]
        pos = state.fixed[state.layer]
        label = dim_labels(group, dim, [pos])[0][0]
        parts.append(f"{dim} {label} [{pos + 1}/{var.shape[state.layer]}]")
    parts.append(f"zoom ×{_zoom_level(state):g}")
    parts.append("scale frozen" if state.frozen else "scale free")
    text = Text(" " + "  ·  ".join(parts) + "   ? help  q quit", style="reverse")
    if state.message:
        text.append(f"  {state.message}", style="reverse yellow")
    text.pad_right(max(0, width - len(text)))
    return text


def _zoom_level(state: State) -> float:
    if state.bbox is not None:
        full = state.bbox_full[1] - state.bbox_full[0]
        return round(full / max(state.bbox[1] - state.bbox[0], 1e-12), 1)
    ratios = [
        (state.bounds[i][1] - state.bounds[i][0]) / (stop - start)
        for i, (start, stop) in state.window.items()
    ]
    return round(math.sqrt(math.prod(ratios)), 1) if ratios else 1


# --- the terminal -----------------------------------------------------------------


ESCAPES = {
    "\x1b[A": "up",
    "\x1b[B": "down",
    "\x1b[C": "right",
    "\x1b[D": "left",
    "\x1bOA": "up",
    "\x1bOB": "down",
    "\x1bOC": "right",
    "\x1bOD": "left",
}
WINDOWS_KEYS = {"H": "up", "P": "down", "M": "right", "K": "left"}


def decode(chars: str) -> str:
    """A key name from the characters one key press sent."""
    if chars in ESCAPES:
        return ESCAPES[chars]
    if chars == "\x1b":
        return "esc"
    if chars == "\t":
        return "tab"
    if chars in ("\x03",):
        raise KeyboardInterrupt
    return chars[:1].lower() if chars[:1].isalpha() else chars[:1]


@contextlib.contextmanager
def keyboard():
    """Yield read_key(timeout) -> key name or None, with the terminal in cbreak mode."""
    if sys.platform == "win32":
        import msvcrt
        import time

        def read_key(timeout: float):
            end = time.monotonic() + timeout
            while not msvcrt.kbhit():
                if time.monotonic() > end:
                    return None
                time.sleep(0.02)
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):  # arrows and other special keys come in two parts
                return WINDOWS_KEYS.get(msvcrt.getwch(), "")
            return decode(ch)

        yield read_key
        return

    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    tty.setcbreak(fd)

    def read_key(timeout: float):
        if not select.select([fd], [], [], timeout)[0]:
            return None
        chars = os.read(fd, 1).decode(errors="replace")
        if chars == "\x1b":  # an escape sequence follows quickly, a lone Esc does not
            while select.select([fd], [], [], 0.03)[0]:
                chars += os.read(fd, 1).decode(errors="replace")
                if len(chars) >= 3 and chars[-1].isalpha():
                    break
        return decode(chars)

    try:
        yield read_key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def _draw(console: Console, screen, lines) -> None:
    """Replace the screen with a frame, in one go.

    rich's screen.update() draws from wherever the cursor is, which after the first frame is
    the bottom line, so every redraw scrolled the whole terminal: go home first.
    """
    console.file.write(BEGIN_FRAME)
    console.control(Control.home())
    screen.update(Group(*lines))
    console.file.write(END_FRAME)
    console.file.flush()


def run(console: Console, group, var, opts: PlotOptions) -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise NcGazeError("--interactive needs a terminal for both input and output")
    state, _ = initial(group, var, opts)
    ascii = opts.ascii or console.color_system is None or console.no_color
    with keyboard() as read_key, console.screen(hide_cursor=True) as screen:
        shown, size = None, None
        while True:
            width, height = console.size
            if (state, (width, height)) != (shown, size):
                try:
                    lines = render(group, var, state, opts, width, height, ascii)
                except NcGazeError as e:  # a read refused (remote limit): stay where we were
                    if shown is None:
                        raise
                    state = replace(shown, message=str(e))
                    lines = render(group, var, state, opts, width, height, ascii)
                _draw(console, screen, lines)
                shown, size = state, (width, height)
            key = read_key(0.25)  # a timeout redraws after a resize
            # A held key repeats faster than frames draw: apply every key waiting, then draw
            # once, so the view keeps up with the keyboard instead of lagging behind it.
            while key is not None:
                new = apply(state, key, var.shape)
                if new is None:
                    return
                state = new
                key = read_key(0)
