"""Choose what to draw for a variable (map, line, histogram or value) and draw it."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import netCDF4
import numpy as np
from rich.console import Console
from rich.text import Text

from . import NcGazeError
from .coast import coastline, coastline_curvilinear, coastline_projected
from .coords import (
    attr,
    dim_labels,
    find_coord,
    fmt_num,
    geo_coords,
    geo_kind,
    is_ensemble,
    is_numeric,
    is_time,
    label_variable,
    ordinal,
    point_coords,
)
from .plot import BEHIND, heatmap, histogram, lineplot
from .projection import project, resolve
from .selection import build_index, read, read_subset, slice_len

LIMITS = {
    "map": 4_000_000,
    "line": 2_000_000,
    "spaghetti": 4_000_000,
    "hist": 10_000_000,
    "value": 1,
}
# A dimension with at least this many points placed by 1-D x/y or latitude/longitude
# coordinates (mesh nodes or cells) is drawn as a map of those points. Fewer, such as a set of
# stations, stay a line or a map against the other dimensions unless asked for with --plot map.
MESH_POINTS = 1000


@dataclass
class PlotOptions:
    mode: str = "auto"  # auto | map | line | spaghetti | hist | none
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
    coast: bool = True  # draw coastlines over terminal maps


@dataclass
class Plan:
    """What to draw, after selection: shared by the terminal and PNG renderers."""

    mode: str  # value | line | spaghetti | hist | map
    data: np.ndarray  # the values read (NaN where missing); spaghetti: one row per line
    used: list  # the index actually read, one entry per dimension
    kept: list[int]  # dimensions left free (the plot's axes); spaghetti: [lines, x]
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
        if mode == "map" and not points and _is_ensemble_series(group, var, kept):
            mode = "spaghetti"
    elif mode == "line" and len(kept) > 1 and _member_dim(group, var, kept) is not None:
        mode = "spaghetti"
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
    elif mode == "spaghetti":
        kept = _spaghetti_dims(group, var, kept)
        for i, ix in enumerate(index):  # fix the rest at their middle, as for a line
            if isinstance(ix, slice) and i not in kept:
                r = range(*ix.indices(shape[i]))
                index[i] = r[len(r) // 2]
                auto.append(dims[i])
    elif mode == "value" and kept:
        raise NcGazeError("internal: value mode with free dimensions")

    limit, thinned = o.limit or LIMITS[mode], 1
    if mode == "spaghetti":  # thin a long read along x only: read_subset would drop members
        lines, x = kept
        count = slice_len(index[lines], shape[lines])
        start, stop, step = index[x].indices(shape[x])
        thinned = max(1, math.ceil(count * slice_len(index[x], shape[x]) / limit))
        index[x] = slice(start, stop, step * thinned)
        limit = max(limit, count * slice_len(index[x], shape[x]))
    try:
        data, used, stride = read_subset(var, index, limit)
    except (RuntimeError, OSError, ValueError) as e:
        raise NcGazeError(f"could not read {var.name!r}: {e}") from None
    if mode == "spaghetti":
        stride = thinned
        if kept[0] > kept[1]:
            data = data.T
    plan = Plan(mode, data, used, kept, auto, stride, str(attr(var, "units", "") or ""))
    if mode == "map" and points:
        yc, xc, geographic = points[1]
        y, x = (_degrees(c, read(c, [used[points[0]]])) for c in (yc, xc))
        plan.points = (yc, xc, geographic, y, x)
    elif mode == "map":
        plan.geo = _map_geo(group, var, plan)
    return plan


def _member_dim(group, var, kept: list[int]) -> int | None:
    return next((i for i in kept if is_ensemble(group, var.dimensions[i])), None)


def _is_ensemble_series(group, var, kept: list[int]) -> bool:
    """Ensemble members by one other dimension, and not one of names (members by station)."""
    if len(kept) != 2 or (member := _member_dim(group, var, kept)) is None:
        return False
    other = var.dimensions[kept[0] if kept[1] == member else kept[1]]
    return find_coord(group, other) is not None or label_variable(group, other) is None


def _spaghetti_dims(group, var, kept: list[int]) -> list[int]:
    """[the dimension with one line per index, the x axis] of a spaghetti plot: ensemble
    members, or any second dimension when asked for, against time if there is one."""
    dims = var.dimensions
    names = ", ".join(dims[i] for i in kept) or "none"
    if len(kept) < 2:
        raise NcGazeError(
            f"a spaghetti plot needs two dimensions longer than 1 (the lines and the x axis), "
            f"but the selection leaves {len(kept)} ({names})"
        )
    lines = _member_dim(group, var, kept)
    if lines is None and len(kept) > 2:
        raise NcGazeError(
            f"no ensemble dimension among {names}; for a spaghetti plot of another dimension, "
            f"select until two are left"
        )

    def along_time(i: int) -> bool:
        c = find_coord(group, dims[i])
        return c is not None and is_time(c)

    rest = [i for i in kept if i != lines]
    x = next((i for i in rest if along_time(i)), rest[0])
    return [next(i for i in kept if i != x) if lines is None else lines, x]


def spaghetti(group, var, plan: Plan) -> tuple[np.ndarray, np.ndarray, str, str]:
    """(lines without the all-missing ones, their mean, what the lines are, a note on gaps)."""
    data = plan.data[np.isfinite(plan.data).any(axis=1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the mean where every line is missing
        mean = np.nanmean(data, axis=0) if len(data) else np.full(plan.data.shape[1], np.nan)
    dim = var.dimensions[plan.kept[0]]
    n, total = len(data), len(plan.data)
    count = f"{n} of {total}" if n < total else f"{n}"  # the others are missing throughout
    what = f"{count} members" if is_ensemble(group, dim) else f"{count} lines ({dim})"
    per_point = np.isfinite(data).sum(axis=0)
    gaps = n and (per_point[per_point > 0] < n).any()
    return data, mean, what, "of those with values, where some are missing" if gaps else ""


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


def show(console: Console, group, var, o: PlotOptions, plan: Plan | None = None) -> Plan | None:
    """Print the plot. Returns its Plan, to draw the same data as a PNG without reading it again."""
    if o.mode == "none":
        return None
    if not is_numeric(var):
        preview(console, var)
        return None
    plan = plan or prepare(group, var, o)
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
    return plan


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
        along = dims[kept[1]] if mode == "spaghetti" else "each axis"
        title.append(f"  every {ordinal(stride)} point along {along}", style="yellow")

    if mode == "hist":
        valid = int(np.isfinite(data).sum())
        title.append(f"  histogram of {valid:,} values", style="dim")
        return [title, *histogram(data.ravel(), bins=o.bins, max_width=width, ascii=ascii)]

    if mode in ("line", "spaghetti"):
        i = kept[-1]
        positions = np.arange(shape[i])[used[i]]
        labels, xunits, _ = dim_labels(group, dims[i], positions)
        along = f"along {dims[i]}" + (f" [{xunits}]" if xunits else "")
        size = dict(max_width=width, max_rows=min(height, 25), ascii=ascii, xlabels=labels)
        if mode == "line":
            title.append(f"  {along}", style="dim")
            return [title, *lineplot(data, **size)]
        members, mean, what, gaps = spaghetti(group, var, plan)
        title.append(f"  {what} {along}", style="dim")
        if len(members) < 2:
            return [title, *lineplot(mean, **size)]
        key = Text.assemble(
            ("* " if ascii else "━━ ", "bold"),
            f"mean {gaps}".rstrip(),
            ("   . " if ascii else "   ── ", BEHIND),
            what,
        )
        return [title, *lineplot(mean, behind=members, **size), key]

    if plan.points is not None:
        return _points_lines(var, plan, o, title, width, height, ascii)

    # map
    yi, xi = kept
    data, (ylab, yunits, ynum), (xlab, xunits, xnum) = map_axes(group, var, plan)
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
        outline=_coast(group, var, plan, xnum, ynum) if o.coast else None,
    )
    return [title, *plot]


def _coast(group, var, plan: Plan, xnum, ynum) -> np.ndarray | None:
    """The coastline over a map: of latitude by longitude, of a grid mapping's x and y (a
    projection or a rotated pole), or of a curvilinear grid's cells with 2-D latitude and
    longitude. xnum and ynum are the axes' values as drawn, ynum from the top."""
    yi, xi = plan.kept
    axes = [_coast_axis(group, var.dimensions[i], v) for i, v in ((xi, xnum), (yi, ynum))]
    if all(axes):
        (_, xkind, xs), (_, ykind, ys) = axes
        if {xkind, ykind} == {"lat", "lon"}:
            return coastline(xs, ys, x_is_lon=xkind == "lon")
        mapping = grid_mapping(group, var)
        mapping = resolve(mapping) if mapping is not None else None
        forward = project(mapping) if mapping is not None else None
        if forward is not None:
            placed = _coast_mapped(mapping, forward, axes)
            if placed is not None:
                return placed
    geo = {_true_geo(c): (c, v) for c, v in plan.geo}
    if "lat" not in geo or "lon" not in geo:
        return None
    lat, lon = (_degrees(*geo[k]) for k in ("lat", "lon"))
    if map_flipped(group, var, plan):
        lat, lon = lat[::-1], lon[::-1]
    return coastline_curvilinear(lat, lon)


_LENGTH_UNITS = {"m": 1.0, "metre": 1.0, "meter": 1.0, "km": 1000.0, "kilometre": 1000.0}
_LENGTH_UNITS |= {"metres": 1.0, "meters": 1.0, "kilometres": 1000.0, "kilometers": 1000.0}
_LENGTH_UNITS["kilometer"] = 1000.0
_ANGLE_UNITS = {"rad", "radian", "radians"}


def _coast_axis(group, dim: str, values):
    """(coordinate, kind, values) of a map axis with a monotonic coordinate, else None. The
    kind is lat or lon, rlat or rlon (a rotated pole), x or y (a projection), or None."""
    c = find_coord(group, dim)
    if c is None or values is None or len(values) < 2 or not np.isfinite(values).all():
        return None
    step = np.diff(values)
    if not ((step > 0).all() or (step < 0).all()):
        return None
    name = str(attr(c, "standard_name", "") or "").lower()
    units = str(attr(c, "units", "") or "").lower()
    if name in ("grid_longitude", "grid_latitude"):
        kind = "rlon" if name == "grid_longitude" else "rlat"
    elif name.startswith(("projection_x_", "projection_y_")):
        kind = name[11]
    elif units.startswith("degree") and geo_kind(c):
        kind = geo_kind(c)
    else:
        kind = {"X": "x", "Y": "y"}.get(str(attr(c, "axis", "") or "").upper())
    return c, kind, values


def grid_mapping(group, var):
    """The variable named by var's grid_mapping attribute (its first, in CF's extended form)."""
    names = str(attr(var, "grid_mapping", "") or "").split()
    if not names:
        return None
    name = names[0].rstrip(":")
    g = group
    while g is not None:
        if name in g.variables:
            return g.variables[name]
        g = g.parent
    return None


def _coast_mapped(mapping, forward, axes) -> np.ndarray | None:
    (xc, xkind, xs), (yc, ykind, ys) = axes
    name = mapping["grid_mapping_name"]
    units = [str(attr(c, "units", "") or "").lower() for c in (xc, yc)]
    if name == "rotated_latitude_longitude":
        if not all(u.startswith("degree") for u in units):
            return None
        if {xkind, ykind} == {"x", "y"}:  # rlon and rlat by their axis attribute only
            xkind, ykind = ("rlon", "rlat") if xkind == "x" else ("rlat", "rlon")
        if {xkind, ykind} != {"rlat", "rlon"}:
            return None
        return coastline(xs, ys, x_is_lon=xkind == "rlon", forward=forward)
    if units[0] != units[1]:
        return None
    if name == "geostationary":  # angles in radians, or CF's metres: the angle times the height
        height = float(mapping["perspective_point_height"])
        scan = forward
        forward = lambda lon, lat: tuple(v * height for v in scan(lon, lat))  # noqa: E731
    if units[0] in _ANGLE_UNITS and name == "geostationary":
        metres = height
    elif units[0] in _LENGTH_UNITS:
        metres = _LENGTH_UNITS[units[0]]
    else:
        return None
    if xkind is None and ykind is None:  # no standard_name or axis: x along, y up, as in CF
        xkind, ykind = "x", "y"
    if {xkind, ykind} != {"x", "y"}:
        return None
    if metres != 1:
        in_metres = forward
        forward = lambda lon, lat: tuple(v / metres for v in in_metres(lon, lat))  # noqa: E731
    if xkind == "x":
        return coastline_projected(xs, ys, forward, metres)
    swapped = coastline_projected(ys, xs, lambda lon, lat: forward(lon, lat)[::-1], metres)
    return None if swapped is None else swapped[:, ::-1]


def _true_geo(c) -> str | None:
    """lat or lon for true latitude and longitude, not a rotated pole's."""
    if str(attr(c, "standard_name", "") or "").lower().startswith("grid_"):
        return None
    return geo_kind(c)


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
