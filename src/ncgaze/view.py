"""Choose what to draw for a variable (map, line, histogram or value) and draw it."""

from __future__ import annotations

from dataclasses import dataclass, field

import netCDF4
import numpy as np
from rich.console import Console
from rich.text import Text

from . import NcGazeError
from .coords import (
    attr,
    dim_labels,
    find_coord,
    fmt_num,
    geo_coords,
    geo_kind,
    is_numeric,
    label_variable,
    ordinal,
    point_coords,
)
from .plot import heatmap, histogram, lineplot
from .selection import build_index, read, read_subset, slice_len

LIMITS = {"map": 4_000_000, "line": 2_000_000, "hist": 10_000_000, "value": 1}
# A dimension with at least this many points placed by 1-D x/y or latitude/longitude
# coordinates (mesh nodes or cells) is drawn as a map of those points. Fewer, such as a set of
# stations, stay a line or a map against the other dimensions unless asked for with --plot map.
MESH_POINTS = 1000


@dataclass
class PlotOptions:
    mode: str = "auto"  # auto | map | line | hist | none
    isel: dict = field(default_factory=dict)
    sel: dict = field(default_factory=dict)
    cmap: str = "auto"
    vmin: float | None = None
    vmax: float | None = None
    robust: bool = False
    ascii: bool = False
    width: int | None = None
    height: int | None = None
    bins: int = 20
    limit: int | None = None  # values read at most (default: LIMITS for the plot type)
    bbox: tuple | None = None  # maps of points: (x0, x1, y0, y1) to draw, in their units


@dataclass
class Plan:
    """What to draw, after selection: shared by the terminal and PNG renderers."""

    mode: str  # value | line | hist | map
    data: np.ndarray  # the values read (NaN where missing)
    used: list  # the index actually read, one entry per dimension
    kept: list[int]  # dimensions left free (the plot's axes)
    auto: list[str]  # dimensions fixed automatically
    stride: int  # >1 when the read was thinned to fit the size limit
    units: str
    geo: list = field(default_factory=list)  # maps: [(2-D lat/lon variable, values as data)]
    points: tuple | None = None  # maps of points: (y var, x var, geographic, y values, x values)


def prepare(group, var, o: PlotOptions) -> Plan:
    shape, dims = var.shape, var.dimensions
    index = build_index(var, group, o.isel, o.sel)
    for i, ix in enumerate(index):  # length-1 dimensions are fixed, not plotted
        if isinstance(ix, slice) and slice_len(ix, shape[i]) == 1:
            index[i] = ix.indices(shape[i])[0]
    kept = [i for i, ix in enumerate(index) if isinstance(ix, slice)]

    points = _point_dim(group, var, kept, o.mode) if o.mode in ("auto", "map") else None
    mode = o.mode
    if mode == "auto":
        mode = "value" if not kept else "map" if points or len(kept) > 1 else "line"
    auto: list[str] = []
    if mode == "map" and points:
        for i in kept:  # fix the other dims (time, level) at their first index
            if i != points[0]:
                index[i] = index[i].indices(shape[i])[0]
                auto.append(dims[i])
        kept = [points[0]]
    elif mode == "map":
        if len(kept) < 2:
            names = ", ".join(dims[i] for i in kept) or "none"
            raise NcGazeError(
                f"a map needs two dimensions longer than 1, or one with x/y or latitude/"
                f"longitude coordinates, but the selection leaves {len(kept)} ({names}); "
                f"try --plot line or --plot hist"
            )
        for i in kept[:-2]:  # fix leading dims (time, level) at their first index
            index[i] = index[i].indices(shape[i])[0]
            auto.append(dims[i])
        kept = kept[-2:]
    elif mode == "line":
        if not kept:
            raise NcGazeError("nothing to plot: every dimension is fixed by the selection")
        for i in kept[1:]:  # keep the leading dim (usually time); fix the rest at their middle
            r = range(*index[i].indices(shape[i]))
            index[i] = r[len(r) // 2]
            auto.append(dims[i])
        kept = kept[:1]
    elif mode == "value" and kept:
        raise NcGazeError("internal: value mode with free dimensions")

    try:
        data, used, stride = read_subset(var, index, o.limit or LIMITS[mode])
    except (RuntimeError, OSError, ValueError) as e:
        raise NcGazeError(f"could not read {var.name!r}: {e}") from None
    plan = Plan(mode, data, used, kept, auto, stride, str(attr(var, "units", "") or ""))
    if mode == "map" and points:
        yc, xc, geographic = points[1]
        y, x = (_degrees(c, read(c, [used[points[0]]])) for c in (yc, xc))
        plan.points = (yc, xc, geographic, y, x)
    elif mode == "map":
        plan.geo = _map_geo(group, var, plan)
    return plan


def _point_dim(group, var, kept: list[int], mode: str):
    """(dimension index, (y, x, geographic)) for a kept dimension to draw as a map of points."""
    for i in kept:
        coords = point_coords(group, var.dimensions[i])
        wanted = var.shape[i] >= MESH_POINTS or (mode == "map" and len(kept) == 1)
        if coords and wanted:
            return i, coords
    return None


def _degrees(var, values: np.ndarray) -> np.ndarray:
    """Latitude or longitude in degrees (MPAS and ICON store radians)."""
    units = str(attr(var, "units", "") or "").lower()
    return np.degrees(values) if units.startswith("rad") else values


def points_raster(plan: Plan, max_w: int, max_h: int, pixel_aspect: float, bbox=None):
    """Bin a map of points into a grid at screen resolution, each cell the mean of its points.

    max_h counts pixel rows; pixel_aspect is pixel height / width (1 for half-blocks, 2 for
    characters). x and y keep equal scale, with longitude shrunk by cos(latitude). bbox,
    (x0, x1, y0, y1), limits the map to a region (interactive zoom). Returns (grid with row 0
    at the top, y at each row's centre, x at each column's centre).
    """
    _, _, geographic, y, x = plan.points
    v = plan.data.ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return np.full((1, 1), np.nan), np.array([np.nan]), np.array([np.nan])
    x0, x1, y0, y1 = bbox or (x[ok].min(), x[ok].max(), y[ok].min(), y[ok].max())
    ok &= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    dx, dy = float(x1 - x0), float(y1 - y0)
    ex = dx * np.cos(np.deg2rad((y0 + y1) / 2)) if geographic else dx
    ex, dy = ex or dy or 1.0, dy or ex or 1.0
    s = min(max_w / ex, max_h * pixel_aspect / dy)
    w = int(max(1, min(max_w, round(ex * s))))
    h = int(max(1, min(max_h, round(dy * s / pixel_aspect))))
    col = np.clip(((x - x0) / (dx or 1) * w).astype(int), 0, w - 1)
    row = np.clip(((y1 - y) / (dy or 1) * h).astype(int), 0, h - 1)  # north up
    use = ok & np.isfinite(v)
    cell = row[use] * w + col[use]
    counts = np.bincount(cell, minlength=w * h)
    sums = np.bincount(cell, weights=v[use], minlength=w * h)
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(counts > 0, sums / counts, np.nan).reshape(h, w)
    ycen = y1 - (np.arange(h) + 0.5) * (dy or 1) / h
    xcen = x0 + (np.arange(w) + 0.5) * (dx or 1) / w
    return grid, ycen, xcen


def point_axis_title(plan: Plan) -> str:
    yc, xc, *_ = plan.points

    def one(axis: str, c) -> str:
        units = "degrees" if plan.points[2] else str(attr(c, "units", "") or "")
        return f"{axis}: {c.name}" + (f" [{units}]" if units else "")

    return f"{one('y', yc)}  {one('x', xc)}"


def _map_geo(group, var, plan: Plan) -> list:
    """2-D latitude/longitude (curvilinear grids) over the map's region, laid out as the data."""
    yi, xi = plan.kept
    ydim, xdim = var.dimensions[yi], var.dimensions[xi]
    out = []
    for c in geo_coords(group):
        if c.ndim == 2 and set(c.dimensions) == {ydim, xdim}:
            values = read(c, [plan.used[yi if d == ydim else xi] for d in c.dimensions])
            out.append((c, values if c.dimensions[0] == ydim else values.T))
    return out


def geo_note(plan: Plan) -> str:
    """'2-D coordinates: lat_rho 27.45 … 30.86 degree_north, lon_rho …' for a map."""
    parts = []
    for c, values in plan.geo:
        if np.isfinite(values).any():
            lo, hi = fmt_num(np.nanmin(values), 4), fmt_num(np.nanmax(values), 4)
            units = str(attr(c, "units", "") or "")
            parts.append(f"{c.name} {lo} … {hi}" + (f" {units}" if units else ""))
    return "2-D coordinates: " + ", ".join(parts) if parts else ""


def map_axes(group, var, plan: Plan):
    """Labels for a map's axes, and the data flipped so row 0 is drawn at the top.

    Returns (data, (ylabels, yunits, ynumeric), (xlabels, xunits, xnumeric)); the y entries
    follow the flipped data. The larger y value goes on top, unless the axis is positive=down.
    """
    shape, dims = var.shape, var.dimensions
    yi, xi = plan.kept
    ylab, yunits, ynum = dim_labels(group, dims[yi], np.arange(shape[yi])[plan.used[yi]])
    xaxis = dim_labels(group, dims[xi], np.arange(shape[xi])[plan.used[xi]])
    data = plan.data
    if map_flipped(group, var, plan, ynum):
        data, ylab = data[::-1], ylab[::-1]
        ynum = ynum[::-1] if ynum is not None else None
    return data, (ylab, yunits, ynum), xaxis


def map_flipped(group, var, plan: Plan, ynum=None) -> bool:
    """Whether a map is drawn with its last row on top, that is, whether a larger index along
    the y dimension is further up the screen."""
    yi = plan.kept[0]
    dim = var.dimensions[yi]
    if ynum is None:
        ynum = dim_labels(group, dim, np.arange(var.shape[yi])[plan.used[yi]])[2]
    ycoord = find_coord(group, dim)
    top_large = (
        str(attr(ycoord, "positive", "up")).lower() != "down" if ycoord is not None else True
    )
    if ynum is not None and len(ynum) > 1:
        return bool((ynum[-1] > ynum[0]) == top_large)
    # A plain index: north up if a 2-D latitude says where north is, else index up.
    lat = next((v for c, v in plan.geo if geo_kind(c) == "lat"), None)
    flip = ycoord is None and label_variable(group, dim) is None  # names stay in order
    if lat is not None and np.isfinite(lat[0]).any() and np.isfinite(lat[-1]).any():
        flip = np.nanmean(lat[-1]) > np.nanmean(lat[0])
    return bool(flip)


def show(console: Console, group, var, o: PlotOptions) -> None:
    if o.mode == "none":
        return
    if not is_numeric(var):
        preview(console, var)
        return
    plan = prepare(group, var, o)
    line = selection_text(group, var, plan.used)
    if line is not None:
        console.print(line)
        if plan.auto:
            console.print(
                Text(
                    f"           {', '.join(plan.auto)} chosen automatically; "
                    f"change with --isel DIM=INDEX or --sel DIM=VALUE",
                    style="dim",
                )
            )
    width = o.width or console.width
    height = o.height or max(8, console.height - 7)
    ascii = o.ascii or console.color_system is None or console.no_color
    _print(console, plot_lines(group, var, o, plan, width, height, ascii))


def plot_lines(group, var, o: PlotOptions, plan: Plan, width, height, ascii) -> list[Text]:
    """The title and the plot of a prepared selection, as lines of text."""
    mode, data, used, kept, stride, units = (
        plan.mode,
        plan.data,
        plan.used,
        plan.kept,
        plan.stride,
        plan.units,
    )
    shape, dims = var.shape, var.dimensions
    if not data.size:
        return [Text("(nothing to plot: the selection has no values)", style="yellow")]

    if mode == "value":
        return [
            Text.assemble(
                ("value  ", "dim"), (fmt_num(data.item(), 8), "bold"), f" {units}" if units else ""
            )
        ]

    title = Text(var.name, style="bold cyan")
    if units:
        title.append(f" [{units}]", style="green")
    if stride > 1:
        title.append(f"  every {ordinal(stride)} point along each axis", style="yellow")

    if mode == "hist":
        valid = int(np.isfinite(data).sum())
        title.append(f"  histogram of {valid:,} values", style="dim")
        return [title, *histogram(data.ravel(), bins=o.bins, max_width=width, ascii=ascii)]

    if mode == "line":
        i = kept[0]
        positions = np.arange(shape[i])[used[i]]
        labels, xunits, _ = dim_labels(group, dims[i], positions)
        title.append(f"  along {dims[i]}" + (f" [{xunits}]" if xunits else ""), style="dim")
        plot = lineplot(
            data, max_width=width, max_rows=min(height, 25), ascii=ascii, xlabels=labels
        )
        return [title, *plot]

    if plan.points is not None:
        return _points_lines(var, plan, o, title, width, height, ascii)

    # map
    yi, xi = kept
    data, (ylab, yunits, _), (xlab, xunits, _) = map_axes(group, var, plan)
    vmin, vmax, cmap = scale(data, o)
    title.append(
        f"  y: {dims[yi]}"
        + (f" [{yunits}]" if yunits else "")
        + f"  x: {dims[xi]}"
        + (f" [{xunits}]" if xunits else ""),
        style="dim",
    )
    note = geo_note(plan)
    if note:
        title.append(f"  {note}", style="dim")
    if not np.isfinite(data).any():
        return [title, Text("(all values in this slice are missing)", style="yellow")]
    plot = heatmap(
        data,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        max_width=width,
        max_rows=height,
        ascii=ascii,
        ylabels=ylab,
        xlabels=xlab,
        units=units,
    )
    return [title, *plot]


def _points_lines(var, plan: Plan, o: PlotOptions, title, width, height, ascii) -> list[Text]:
    dim = var.dimensions[plan.kept[0]]
    shown = np.isfinite(plan.data.ravel())
    if o.bbox is not None:  # zoomed in: count the points in view
        x0, x1, y0, y1 = o.bbox
        y, x = plan.points[3], plan.points[4]
        shown &= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    n = int(shown.sum())
    title.append(f"  map of {n:,} points along {dim}  {point_axis_title(plan)}", style="dim")
    if not n:
        return [title, Text("(all values in this slice are missing)", style="yellow")]
    max_px, aspect = (height, 2.0) if ascii else (height * 2, 1.0)
    lw = 0
    for _ in range(2):  # the label width decides the room for the map, which sets the labels
        grid, ycen, xcen = points_raster(plan, max(8, width - lw - 2), max_px, aspect, bbox=o.bbox)
        ylab = [fmt_num(v, 4) for v in ycen]
        new = max(len(ylab[0]), len(ylab[-1]), len(ylab[len(ylab) // 2]))
        if new <= lw:
            break
        lw = new
    vmin, vmax, cmap = scale(grid, o)
    lines = heatmap(
        grid,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        max_width=width,
        max_rows=height,
        ascii=ascii,
        ylabels=ylab,
        xlabels=[fmt_num(v, 4) for v in xcen],
        units=plan.units,
        exact=True,
    )
    return [title, *lines, Text("each cell shows the mean of the points in it", style="dim")]


def _print(console: Console, lines: list[Text]) -> None:
    for line in lines:
        console.print(line, no_wrap=True, overflow="crop")


def scale(data: np.ndarray, o: PlotOptions) -> tuple[float, float, str]:
    finite = data[np.isfinite(data)]
    if not finite.size:
        return 0.0, 1.0, "viridis" if o.cmap == "auto" else o.cmap
    if o.robust:
        lo, hi = (float(x) for x in np.percentile(finite, [2, 98]))
    else:
        lo, hi = float(finite.min()), float(finite.max())
    user_range = o.vmin is not None or o.vmax is not None
    lo = o.vmin if o.vmin is not None else lo
    hi = o.vmax if o.vmax is not None else hi
    cmap = o.cmap
    if cmap == "auto":
        cmap = "viridis"
        # Values on both sides of zero, in comparable amounts: a diverging map centred on 0.
        if lo < 0 < hi and min(-lo, hi) / max(-lo, hi) > 0.2:
            cmap = "rdbu"
            if not user_range:
                m = max(-lo, hi)
                lo, hi = -m, m
    return lo, hi, cmap


def selection_text(group, var, index: list) -> Text | None:
    """'selection  time = 2023-01-15 [14] · lat = 20.5 … 74.5 degrees_north [110:165]'."""
    fixed = [
        (d, ix) for d, ix in zip(var.dimensions, index, strict=True) if not isinstance(ix, slice)
    ]
    ranged = [
        (d, ix, n)
        for d, ix, n in zip(var.dimensions, index, var.shape, strict=True)
        if isinstance(ix, slice) and slice_len(ix, n) < n
    ]
    if not fixed and not ranged:
        return None
    line = Text("selection  ", style="dim")
    for k, (d, ix) in enumerate(fixed):
        labels, units, _ = dim_labels(group, d, [ix])
        if k:
            line.append(" · ")
        line.append(d, style="yellow")
        line.append(f" = {labels[0]}" + (f" {units}" if units else ""))
        line.append(f" [{ix}]", style="dim")
    for k, (d, ix, n) in enumerate(ranged):
        start, stop, step = ix.indices(n)
        r = range(start, stop, step)
        labels, units, _ = dim_labels(group, d, [r[0], r[-1]])
        if fixed or k:
            line.append(" · ")
        line.append(d, style="yellow")
        line.append(f" = {labels[0]} … {labels[1]}" + (f" {units}" if units else ""))
        line.append(f" [{start}:{r[-1] + 1}" + (f":{step}" if step > 1 else "") + "]", style="dim")
    return line


def preview(console: Console, var, count: int = 10) -> None:
    """Show the first few values of a non-numeric (string/char) variable."""
    values = np.atleast_1d(var[...]) if var.ndim == 0 else var[: min(count, var.shape[0])]
    if isinstance(values, np.ndarray) and values.dtype.kind == "S" and values.ndim >= 2:
        values = netCDF4.chartostring(values)
    console.print(Text("first values", style="bold"))
    for i, v in enumerate(np.atleast_1d(values)):
        if isinstance(v, bytes):
            v = v.decode(errors="replace")
        console.print(
            Text(f"  [{i}] ", style="dim") + Text(repr(v) if isinstance(v, str) else str(v))
        )
    if var.ndim and var.shape[0] > count:
        console.print(Text(f"  … {var.shape[0] - count} more", style="dim"))
