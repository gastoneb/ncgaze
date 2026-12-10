"""Terminal renderers: colour maps (half-block pixels), braille line plots and histograms.

Each function returns a list of rich Text lines. Rich takes care of downgrading
true colour to whatever the terminal supports.
"""

from __future__ import annotations

from itertools import groupby

import numpy as np
from rich.color import Color
from rich.style import Style
from rich.text import Text

from .coords import fmt_num

CMAPS = {
    "viridis": [
        "#440154",
        "#482878",
        "#3e4989",
        "#31688e",
        "#26828e",
        "#1f9e89",
        "#35b779",
        "#6ece58",
        "#b5de2b",
        "#fde725",
    ],
    "rdbu": [
        "#053061",
        "#2166ac",
        "#4393c3",
        "#92c5de",
        "#d1e5f0",
        "#f7f7f7",
        "#fddbc7",
        "#f4a582",
        "#d6604d",
        "#b2182b",
        "#67001f",
    ],
    "blues": ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
    "gray": ["#000000", "#ffffff"],
}
LEVELS = 256
RAMP = ".:-=+*#%@"  # ASCII shading, low -> high
EIGHTHS = " ▏▎▍▌▋▊▉█"
BRAILLE_BITS = ((0x01, 0x02, 0x04, 0x40), (0x08, 0x10, 0x20, 0x80))  # [subcol][subrow]
AXIS = "dim"
BEHIND = "dim cyan"  # ensemble members, behind their mean


def colormap(name: str, n: int = LEVELS) -> np.ndarray:
    anchors = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in CMAPS[name]], float)
    pos, x = np.linspace(0, 1, len(anchors)), np.linspace(0, 1, n)
    return np.stack([np.interp(x, pos, anchors[:, k]) for k in range(3)], 1).round().astype(int)


def quantize(a: np.ndarray, vmin: float, vmax: float, levels: int) -> np.ndarray:
    """Map values to 0..levels-1; missing values become -1."""
    out = np.full(a.shape, -1, dtype=int)
    ok = np.isfinite(a)
    if vmax > vmin:
        q = np.floor((a[ok] - vmin) / (vmax - vmin) * levels)
        out[ok] = np.clip(q, 0, levels - 1)
    else:
        out[ok] = levels // 2
    return out


def resample(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Nearest-neighbour resample of a 2-D array to (h, w)."""
    ys = np.minimum(((np.arange(h) + 0.5) * a.shape[0] / h).astype(int), a.shape[0] - 1)
    xs = np.minimum(((np.arange(w) + 0.5) * a.shape[1] / w).astype(int), a.shape[1] - 1)
    return a[np.ix_(ys, xs)]


def fit(ny: int, nx: int, max_w: int, max_h: int, pixel_aspect: float) -> tuple[int, int]:
    """Largest (w, h) in pixels that fits and keeps grid cells square.

    pixel_aspect is pixel height / pixel width on screen (1 for half-blocks, 2 for characters).
    Square cells would squash a very elongated array (6 times × 5400 mesh cells) into one
    line, so neither side gets less than a third of the room, or all its cells if fewer.
    """
    s = min(max_w / nx, max_h * pixel_aspect / ny)
    w = max(1, min(max_w, round(nx * s)), min(nx, max_w // 3))
    h = max(1, min(max_h, round(ny * s / pixel_aspect)), min(ny, max_h // 3))
    return w, h


def middle(labels: list[str]) -> str:
    """The label for the middle of an axis, or '' if no point sits close to it (with 2 points
    the second label would land mid-axis)."""
    n = len(labels)
    return labels[n // 2] if n % 2 or n > 20 else ""


def axis_labels(width: int, left: str, mid: str, right: str) -> str:
    """Place up to three labels along a line of `width` characters without overlap."""
    buf = [" "] * width

    def put(s: str, start: int) -> None:
        start = max(0, min(start, width - len(s)))
        buf[start : start + len(s)] = list(s[:width])

    put(left, 0)
    if len(left) + len(right) + 2 <= width:
        put(right, width - len(right))
        if mid and len(left) + len(mid) + len(right) + 4 <= width:
            put(mid, (width - len(mid)) // 2)
    return "".join(buf).rstrip()


def _gutter(labels: dict[int, str], nrows: int, lw: int, ascii: bool) -> list[Text]:
    """The y axis for each row. Only the axis is dim: as the style of the whole line, dim
    would also fade the data appended after it."""
    tick, bar = ("|", "|") if ascii else ("┤", "│")
    return [
        Text.assemble((f"{labels.get(r, ''):>{lw}} " + (tick if r in labels else bar), AXIS))
        for r in range(nrows)
    ]


def _draw(points: np.ndarray, X: int, Y: int) -> np.ndarray:
    """The dots of a line through (x, y) fractions on a Y x X grid, broken at NaN."""
    p = points * [X, Y]
    a, b = p[:-1], p[1:]
    ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b = a[ok], b[ok]
    n = np.ceil(np.abs(b - a).max(axis=1)).astype(int) + 1  # samples along each segment
    first = np.repeat(np.cumsum(n) - n, n)
    along = (np.arange(n.sum()) - first) / np.repeat(np.maximum(n - 1, 1), n)
    at = np.repeat(a, n, axis=0) + np.repeat(b - a, n, axis=0) * along[:, None]
    x, y = np.floor(at).astype(int).T
    dots = np.zeros((Y, X), dtype=bool)
    inside = (x >= 0) & (x < X) & (y >= 0) & (y < Y)
    dots[y[inside], x[inside]] = True
    return dots


def _ink(behind: list[np.ndarray]) -> Style:
    """A line over map colours (a character's two pixels, blended): white, or black on light."""
    if not behind:
        return Style(color="bright_black")
    rgb = np.mean(behind, axis=0)
    light = rgb @ [0.299, 0.587, 0.114] > 140
    return Style(
        color=Color.from_rgb(*((0, 0, 0) if light else (255, 255, 255))),
        bgcolor=Color.from_rgb(*map(int, rgb)),
    )


def heatmap(
    data: np.ndarray,
    *,
    vmin: float,
    vmax: float,
    cmap: str,
    max_width: int,
    max_rows: int,
    ascii: bool = False,
    ylabels: list[str] | None = None,
    xlabels: list[str] | None = None,
    units: str = "",
    exact: bool = False,
    outline: np.ndarray | None = None,
) -> list[Text]:
    """A colour map of a 2-D array (row 0 at the top).

    outline is a line to draw over it (a coast): (x, y) points as fractions of the width and
    height, NaN between lines. Plain ASCII has no room for it.

    With exact=True the array is drawn as is, one value per pixel (half a character cell, or
    a whole one with ascii), rather than resampled to fit.
    """
    ny, nx = data.shape
    ylabels = ylabels or [str(i) for i in range(ny)]
    xlabels = xlabels or [str(i) for i in range(nx)]
    ylab = {"top": ylabels[0], "mid": middle(ylabels), "bot": ylabels[-1]}
    lw = max(len(s) for s in ylab.values())
    max_w = max(8, max_width - lw - 2)

    if exact:
        h, w = ny + (0 if ascii else ny % 2), nx
        if h > ny:
            data = np.vstack([data, np.full((1, nx), np.nan)])
        nrows = h if ascii else h // 2
    elif ascii:
        w, h = fit(ny, nx, max_w, max_rows, 2.0)
        nrows = h
    else:
        w, h = fit(ny, nx, max_w, max_rows * 2, 1.0)
        h += h % 2
        nrows = h // 2
    img = quantize(data if exact else resample(data, h, w), vmin, vmax, LEVELS)

    lines = _gutter(
        {0: ylab["top"], nrows // 2: ylab["mid"], nrows - 1: ylab["bot"]}, nrows, lw, ascii
    )
    if ascii:
        ramp = np.array(list(RAMP))
        for r in range(nrows):
            row = img[r]
            lines[r].append("".join(" " if q < 0 else ramp[q * len(RAMP) // LEVELS] for q in row))
    else:
        lut = colormap(cmap)
        colors = [Color.from_rgb(*map(int, rgb)) for rgb in lut]
        cache: dict[tuple[int, int], Style] = {}
        inked: dict[tuple[int, int], Style] = {}
        ink = np.zeros((nrows, w), dtype=int)
        if outline is not None:
            ink = _braille(_draw(outline, w * 2, nrows * 4), nrows, w)
        for r in range(nrows):
            top, bot = img[2 * r], img[2 * r + 1]
            line = lines[r]
            for t, b, dots in zip(top.tolist(), bot.tolist(), ink[r].tolist(), strict=True):
                if dots:
                    style = inked.get((t, b))
                    if style is None:
                        style = inked[t, b] = _ink([lut[q] for q in (t, b) if q >= 0])
                    line.append(chr(0x2800 + dots), style)
                    continue
                if t < 0 and b < 0:
                    line.append(" ")
                    continue
                key = (t, b)
                style = cache.get(key)
                if style is None:
                    if b < 0:
                        style = Style(color=colors[t])
                    elif t < 0:
                        style = Style(color=colors[b])
                    else:
                        style = Style(color=colors[t], bgcolor=colors[b])
                    cache[key] = style
                line.append("▄" if t < 0 else "▀", style)

    pad = " " * (lw + 1)
    lines.append(Text(pad + ("+" if ascii else "└") + ("-" if ascii else "─") * w, style=AXIS))
    lines.append(
        Text(pad + " " + axis_labels(w, xlabels[0], middle(xlabels), xlabels[-1]), style=AXIS)
    )
    lines.append(Text())
    lines.extend(colorbar(vmin, vmax, cmap, w, lw + 2, ascii, units))
    return lines


def colorbar(
    vmin: float, vmax: float, cmap: str, width: int, indent: int, ascii: bool, units: str = ""
) -> list[Text]:
    bar = Text(" " * indent)
    if ascii:
        bar.append("".join(RAMP[min(len(RAMP) - 1, i * len(RAMP) // width)] for i in range(width)))
    else:
        lut = colormap(cmap)
        for i in range(width):
            r, g, b = lut[min(LEVELS - 1, i * LEVELS // width)]
            bar.append("█", Style(color=Color.from_rgb(int(r), int(g), int(b))))
    right = fmt_num(vmax, 4) + (f" {units}" if units else "")
    labels = axis_labels(width, fmt_num(vmin, 4), fmt_num((vmin + vmax) / 2, 4), right)
    return [bar, Text(" " * indent + labels, style=AXIS)]


def _trace(y: np.ndarray, X: int, Y: int, ymin: float, ymax: float) -> np.ndarray:
    """The dots of a series on a Y x X grid, row 0 at the top."""
    n = y.size
    if n >= X:  # several samples per dot column: draw the min-max envelope
        edges = np.arange(X) * n // X
        lo, hi = np.fmin.reduceat(y, edges), np.fmax.reduceat(y, edges)
    else:  # fewer samples than columns: interpolate between them
        vals = np.interp(np.linspace(0, n - 1, X), np.arange(n), y) if n > 1 else np.full(X, y[0])
        lo = hi = vals

    def to_row(v: float) -> int:
        return round((ymax - v) / (ymax - ymin) * (Y - 1))

    dots = np.zeros((Y, X), dtype=bool)
    prev = None
    for x in range(X):
        if not np.isfinite(lo[x]):
            prev = None
            continue
        top, bot = to_row(hi[x]), to_row(lo[x])
        dtop, dbot = top, bot
        if prev is not None:  # join to the previous column
            dtop, dbot = min(top, prev[1]), max(bot, prev[0])
        prev = (top, bot)
        dots[dtop : dbot + 1, x] = True
    return dots


def _thicken(dots: np.ndarray) -> np.ndarray:
    """Draw with a 2x2-dot brush: each dot also fills the next row and column."""
    out = dots
    for _ in range(2):
        wide = out.copy()
        wide[1:] |= out[:-1]
        wide[-2] |= out[-1]  # the last row thickens inwards
        out = wide.T
    return out


def _braille(dots: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Each character's braille bits, from the dots (4 rows x 2 columns a character)."""
    grid = np.zeros((rows, cols), dtype=int)
    for r, x in np.argwhere(dots):
        grid[r // 4, x // 2] |= BRAILLE_BITS[x % 2][r % 4]
    return grid


def lineplot(
    y: np.ndarray,
    *,
    max_width: int,
    max_rows: int,
    ascii: bool = False,
    xlabels: list[str] | None = None,
    style: str = "bold",
    behind: np.ndarray | None = None,
) -> list[Text]:
    """A line plot of a 1-D series against its index (labelled with xlabels).

    The line is drawn two braille dots thick, in the terminal's own text colour, so it stands
    out on light and dark backgrounds alike: one-dot braille lines are faint. `behind` holds
    more series, one per row, drawn thin and in colour behind it (ensemble members).
    """
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    others = np.empty((0, n)) if behind is None else np.asarray(behind, dtype=float)
    values = np.concatenate([y, others.ravel()])
    values = values[np.isfinite(values)]
    if not values.size:
        return [Text("(all values are missing)", style="yellow")]
    ymin, ymax = float(values.min()), float(values.max())
    if ymax == ymin:
        pad = abs(ymin) * 0.05 or 1.0
        ymin, ymax = ymin - pad, ymax + pad
    rows = max(3, max_rows)
    rows -= 1 - rows % 2  # odd, so the middle label sits exactly on the midpoint
    ylab = {
        0: fmt_num(ymax, 5),
        rows // 2: fmt_num((ymin + ymax) / 2, 5),
        rows - 1: fmt_num(ymin, 5),
    }
    lw = max(len(s) for s in ylab.values())
    cols = max(10, max_width - lw - 2)
    X, Y = (cols, rows) if ascii else (cols * 2, rows * 4)

    front = _trace(y, X, Y, ymin, ymax)
    back = np.zeros((Y, X), dtype=bool)
    for other in others:
        back |= _trace(other, X, Y, ymin, ymax)
    if not ascii:
        front, back = _braille(_thicken(front), rows, cols), _braille(back, rows, cols)

    lines = _gutter(ylab, rows, lw, ascii)
    for r in range(rows):
        cells = []  # (character, style): one colour a character, so y hides what is behind it
        for f, b in zip(front[r], back[r], strict=True):
            if f:
                cells.append(("*" if ascii else chr(0x2800 + f), style))
            elif b:
                cells.append(("." if ascii else chr(0x2800 + b), BEHIND))
            else:
                cells.append((" ", ""))
        for look, run in groupby(cells, key=lambda cell: cell[1]):
            lines[r].append("".join(char for char, _ in run), style=look)
    xlabels = xlabels or [str(i) for i in range(n)]
    pad = " " * (lw + 1)
    lines.append(Text(pad + ("+" if ascii else "└") + ("-" if ascii else "─") * cols, style=AXIS))
    lines.append(
        Text(pad + " " + axis_labels(cols, xlabels[0], middle(xlabels), xlabels[-1]), style=AXIS)
    )
    return lines


def histogram(
    values: np.ndarray, *, bins: int, max_width: int, ascii: bool = False, color: str = "cyan"
) -> list[Text]:
    ok = values[np.isfinite(values)]
    if not ok.size:
        return [Text("(all values are missing)", style="yellow")]
    counts, edges = np.histogram(ok, bins=bins)
    lefts = [fmt_num(e, 4) for e in edges[:-1]]
    rights = [fmt_num(e, 4) for e in edges[1:]]
    lw, rw = max(map(len, lefts)), max(map(len, rights))
    cw = len(str(counts.max()))
    barw = max(10, max_width - lw - rw - cw - 7)
    cmax = counts.max() or 1
    lines = []
    for left, right, c in zip(lefts, rights, counts, strict=True):
        frac = c / cmax * barw
        if ascii:
            bar = "#" * round(frac)
        else:
            full, rem = int(frac), int((frac - int(frac)) * 8)
            bar = "█" * full + (EIGHTHS[rem] if rem else "")
        line = Text(f"{left:>{lw}} – {right:<{rw}} ", style=AXIS)
        line.append(f"{bar:<{barw}}", style=color)
        line.append(f" {c:>{cw}}")
        lines.append(line)
    return lines
