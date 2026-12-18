"""Full-screen interactive maps: pan, zoom and step through layers with the keyboard.

The view is a plain State, changed by apply(state, key); render() draws a State with the same
code as the non-interactive plots. Each frame reads only the visible window, at the
resolution the terminal can show, so zooming in on a large file reads a small region at full
resolution and zooming out reads a thinned whole.
"""

from __future__ import annotations

import codecs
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
from .coords import attr, dim_labels, find_coord, is_numeric, label_variable
from .plot import CMAPS
from .selection import parse_sel
from .view import PlotOptions, map_flipped, plot_lines, prepare, scale, selection_text

HELP = [
    ("arrows, w a s d", "pan"),
    ("+ -", "zoom in, out"),
    ("[ ]", "previous, next layer (time, level, ...)"),
    ("{ }", "ten layers back, forward"),
    ("tab", "choose which dimension [ ] steps through"),
    ("g", "go to a value of that dimension: a date, a level, or #12 for the 12th"),
    ("v", "show another variable"),
    ("f", "freeze the colour scale at what is shown, or free it"),
    ("c", "next colour map"),
    ("r", "robust colour scale (2nd to 98th percentile), or full range"),
    ("o", "coastlines on or off"),
    ("p", "save what is shown as a PNG"),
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
    scale: tuple | None = None  # (vmin, vmax) when frozen; None: set from the next frame
    frozen: bool = True
    cmap: str = "auto"
    robust: bool = False
    coast: bool = True
    help: bool = False
    message: str = ""
    prompt: str | None = None  # "goto" or "var" while a value is typed
    typed: str = ""
    command: tuple | None = None  # ("goto", text), ("var", text) or ("png",), for carry_out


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
    return replace(state, cmap=opts.cmap, robust=opts.robust, coast=opts.coast), plan


def apply(state: State, key: str, shape: tuple) -> State | None:
    """The State after a key, or None to quit."""
    state = replace(state, message="", command=None)
    if state.prompt is not None:
        return _type(state, key)
    if state.help and key not in ("q", "esc"):
        return replace(state, help=False)
    key = key.lower() if len(key) == 1 else key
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
    if key == "f":  # freezing takes the scale of the next frame: what is on screen now
        return replace(state, frozen=not state.frozen, scale=None)
    if key == "r":
        return replace(state, robust=not state.robust, scale=None)
    if key == "o":
        return replace(state, coast=not state.coast)
    if key == "c":
        names = ["auto", *CMAPS]
        now = names.index(state.cmap) if state.cmap in names else 0
        return replace(state, cmap=names[(now + 1) % len(names)])
    if key == "g":
        if state.layer is None:
            return replace(state, message="nothing to go to: the map uses every dimension")
        return replace(state, prompt="goto", typed="")
    if key == "v":
        return replace(state, prompt="var", typed="")
    if key == "p":
        return replace(state, command=("png",), message="saving a PNG ...")
    if key == "0":
        return replace(state, window=dict(state.bounds), bbox=state.bbox_full)
    if key == "?":
        return replace(state, help=True)
    return state


def _type(state: State, key: str) -> State:
    """A key while a value is typed: Enter carries it out, Esc gives up."""
    if key == "enter":
        if not state.typed.strip():
            return replace(state, prompt=None)
        return replace(state, prompt=None, typed="", command=(state.prompt, state.typed.strip()))
    if key == "esc":
        return replace(state, prompt=None, typed="")
    if key == "backspace":
        return replace(state, typed=state.typed[:-1])
    if len(key) == 1 and key.isprintable():
        return replace(state, typed=state.typed + key)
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


# --- commands that need the file -------------------------------------------------


def carry_out(state: State, group, var, opts: PlotOptions):
    """Do the State's command. Returns (State, variable): "var" may change the variable."""
    command, state = state.command, replace(state, command=None)
    if command is None:
        return state, var
    try:
        if command[0] == "goto":
            return _goto(state, group, var, command[1]), var
        if command[0] == "var":
            return _switch(state, group, var, opts, command[1])
        if command[0] == "png":
            return replace(state, message=f"saved {_save_png(state, group, var, opts)}"), var
    except NcGazeError as e:
        return replace(state, message=str(e)), var
    raise ValueError(f"unknown command {command!r}")


def _goto(state: State, group, var, text: str) -> State:
    dim = var.dimensions[state.layer]
    n = var.shape[state.layer]
    if text.startswith("#"):
        try:
            ix = int(text[1:]) - 1
        except ValueError:
            raise NcGazeError(f"#{text[1:]} is not a whole number") from None
        if not 0 <= ix < n:
            raise NcGazeError(f"{dim} has {n} values: give #1 to #{n}")
    else:
        ix = parse_sel(dim, text, find_coord(group, dim), label_variable(group, dim))
        if isinstance(ix, slice):
            raise NcGazeError(f"give one value of {dim}, not a range")
    return replace(state, fixed={**state.fixed, state.layer: ix})


def candidates(group, var) -> list:
    """Variables of the group that may make a map: numeric, and neither a dimension's
    coordinate nor the cell bounds of one."""
    bounds = {str(attr(v, "bounds", "")) for v in group.variables.values()}
    return [
        v
        for name, v in group.variables.items()
        if is_numeric(v) and v.ndim >= 1 and tuple(v.dimensions) != (name,) and name not in bounds
    ]


def matches(group, var, typed: str) -> list:
    found = candidates(group, var)
    if typed.isdigit():
        return found[int(typed) - 1 : int(typed)] if int(typed) >= 1 else []
    exact = [v for v in found if v.name == typed]
    return exact or [v for v in found if typed.lower() in v.name.lower()]


def _switch(state: State, group, var, opts: PlotOptions, typed: str):
    found = matches(group, var, typed)
    if not found:
        raise NcGazeError(f"no variable matches {typed!r}")
    new = found[0]
    # Keep the place in the dimensions the two variables share: the same day, the same level.
    names = {var.dimensions[i]: ix for i, ix in state.fixed.items()}
    isel = {d: str(names[d]) for d in new.dimensions if d in names}
    fresh, _ = initial(group, new, replace(opts, isel=isel, sel={}, vmin=None, vmax=None))

    # ... and the same part of the map, when it is the same map: dimensions are matched by
    # name, as their positions can differ (tas is time, lat, lon; ua time, lev, lat, lon).
    def by_name(windows: dict, v) -> dict:
        return {v.dimensions[i]: w for i, w in windows.items()}

    if fresh.bbox is None and by_name(fresh.bounds, new) == by_name(state.bounds, var):
        window = by_name(state.window, var)
        fresh = replace(fresh, window={i: window[new.dimensions[i]] for i in fresh.kept})
    elif fresh.bbox is not None and fresh.bbox_full == state.bbox_full:
        fresh = replace(fresh, bbox=state.bbox)
    if state.layer is not None and var.dimensions[state.layer] in new.dimensions:
        layer = new.dimensions.index(var.dimensions[state.layer])
        fresh = replace(fresh, layer=layer if layer in fresh.layers else fresh.layer)
    look = dict(cmap=state.cmap, robust=state.robust, frozen=state.frozen, coast=state.coast)
    return replace(fresh, **look), new


def _save_png(state: State, group, var, opts: PlotOptions) -> str:
    from .figure import render as figure
    from .tools import _png_path

    o = replace(options(state, var, opts, 100, 40), limit=None)  # the window, at full detail
    path = _png_path(None, var.name)
    png, _ = figure(group, var, o)
    path.write_bytes(png)
    home = os.path.expanduser("~")
    return str(path).replace(home, "~", 1) if str(path).startswith(home) else str(path)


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
        cmap=state.cmap,
        robust=state.robust,
        coast=state.coast,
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
    """One frame: (the State, with its colour scale set if it was waiting for one, lines)."""
    if state.help:
        lines = [Text("ncgaze interactive", style="bold"), Text()]
        for keys, what in HELP:
            lines.append(Text.assemble((f"  {keys:<18}", "bold"), what))
        lines += [Text(), Text("press any key to go back", style="dim")]
        return state, lines
    if state.prompt == "var":
        return state, _variable_list(group, var, state, height)
    rows = max(5, height - 10)  # status, prompt, selection, title, axis, labels, colour bar
    o = options(state, var, opts, width, rows)
    plan = prepare(group, var, o)
    if state.frozen and state.scale is None:  # freeze the scale of this frame
        lo, hi, _ = scale(plan.data, replace(o, vmin=opts.vmin, vmax=opts.vmax))
        state = replace(state, scale=(lo, hi))
        o = replace(o, vmin=lo, vmax=hi)
    lines = [_status(group, var, state, width), _prompt(group, var, state)]
    sel = selection_text(group, var, plan.used)
    if sel is not None:  # always one row, or the map would jump as the text grows and shrinks
        sel.no_wrap, sel.overflow = True, "ellipsis"
        lines.append(sel)
    lines += plot_lines(group, var, o, plan, width, rows, ascii)
    return state, lines


def _prompt(group, var, state: State) -> Text:
    """The line under the status bar: what is typed, the last message, or the keys."""
    if state.prompt == "goto":
        dim = var.dimensions[state.layer]
        return Text.assemble(
            (f"go to {dim}: ", "bold"),
            state.typed,
            ("█", "blink"),
            ("   a value, or #N for the Nth; Enter, Esc", "dim"),
        )
    if state.message:
        return Text(state.message, style="yellow", no_wrap=True, overflow="ellipsis")
    keys = [("arrows", "pan"), ("+ -", "zoom")]
    if state.layer is not None:
        keys += [("[ ]", var.dimensions[state.layer]), ("g", "go to")]
    keys += [("v", "variable"), ("f", "scale"), ("c", "colours"), ("p", "PNG")]
    keys += [("?", "help"), ("q", "quit")]
    text = Text(no_wrap=True, overflow="ellipsis")
    for key, what in keys:
        text.append(f" {key} ", style="bold")
        text.append(f"{what}  ", style="dim")
    return text


def _variable_list(group, var, state: State, height: int) -> list:
    found = candidates(group, var)
    shown = matches(group, var, state.typed) if state.typed else found
    lines = [
        Text.assemble(
            ("show variable: ", "bold"),
            state.typed,
            ("█", "blink"),
            ("   type a name or number; Enter, Esc", "dim"),
        ),
        Text(),
    ]
    for v in shown[: max(1, height - 3)]:
        n = found.index(v) + 1
        name = str(attr(v, "long_name", "") or "")
        dims = f"({', '.join(v.dimensions)})"
        mark = "bold" if v.name == var.name else ""
        lines.append(
            Text.assemble(
                f"  {n:>3}  ", (f"{v.name:<16}", mark or "cyan"), f" {dims:<28} ", (name, "dim")
            )
        )
    if not shown:
        lines.append(Text("  no variable matches", style="yellow"))
    return lines


def _status(group, var, state: State, width: int) -> Text:
    parts = [var.name]
    if state.layer is not None:
        dim = var.dimensions[state.layer]
        pos = state.fixed[state.layer]
        label = dim_labels(group, dim, [pos])[0][0]
        parts.append(f"{dim} {label} [{pos + 1}/{var.shape[state.layer]}]")
    parts.append(f"zoom ×{_zoom_level(state):g}")
    parts.append(
        ("scale frozen" if state.frozen else "scale free") + (", robust" if state.robust else "")
    )
    if state.cmap != "auto":
        parts.append(f"{state.cmap} colours")
    text = Text(
        " " + "  ·  ".join(parts),
        style="reverse",
        no_wrap=True,
        overflow="ellipsis",
    )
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
    if chars.startswith("\x1b"):  # a key with no use here: Page Up, F1, ...
        return ""
    if chars == "\t":
        return "tab"
    if chars in ("\r", "\n"):
        return "enter"
    if chars in ("\x7f", "\x08"):
        return "backspace"
    if chars == "\x03":
        raise KeyboardInterrupt
    return chars[:1]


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

    held: list[str] = []  # a character read after Esc that turned out to be the next key

    utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def read_one(timeout: float) -> str | None:
        """One character: the bytes of a non-ASCII one (é in a station name) arrive together."""
        if held:
            return held.pop()
        while select.select([fd], [], [], timeout)[0]:
            char = utf8.decode(os.read(fd, 1))
            if char:
                return char
            timeout = 0.03  # the rest of the character follows at once
        return utf8.decode(b"", final=True) or None

    def read_key(timeout: float):
        chars = read_one(timeout)
        if chars is None:
            return None
        if chars == "\x1b":  # an arrow's sequence follows at once; a lone Esc does not
            nxt = read_one(0.03)
            if nxt not in ("[", "O"):
                if nxt is not None:
                    held.append(nxt)
                return "esc"
            chars += nxt
            while (c := read_one(0.03)) is not None:
                chars += c
                if c.isalpha() or c == "~":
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
                    state, lines = render(group, var, state, opts, width, height, ascii)
                except NcGazeError as e:  # a read refused (remote limit): stay where we were
                    if shown is None:
                        raise
                    state, lines = render(
                        group, var, replace(shown, message=str(e)), opts, width, height, ascii
                    )
                _draw(console, screen, lines)
                shown, size = state, (width, height)
                if state.command is not None:  # drawn first, so "saving ..." shows meanwhile
                    state, var = carry_out(state, group, var, opts)
                    continue
            key = read_key(0.25)  # a timeout redraws after a resize
            # A held key repeats faster than frames draw: apply every key waiting, then draw
            # once, so the view keeps up with the keyboard instead of lagging behind it.
            while key is not None:
                new = apply(state, key, var.shape)
                if new is None:
                    return
                state = new
                key = read_key(0)
