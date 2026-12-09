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
)
from .plot import heatmap, histogram, lineplot
from .selection import build_index, read, read_subset, slice_len

LIMITS = {"map": 4_000_000, "line": 2_000_000, "hist": 10_000_000, "value": 1}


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


def prepare(group, var, o: PlotOptions) -> Plan:
    shape, dims = var.shape, var.dimensions
    index = build_index(var, group, o.isel, o.sel)
    for i, ix in enumerate(index):  # length-1 dimensions are fixed, not plotted
        if isinstance(ix, slice) and slice_len(ix, shape[i]) == 1:
            index[i] = ix.indices(shape[i])[0]
    kept = [i for i, ix in enumerate(index) if isinstance(ix, slice)]

    mode = o.mode
    if mode == "auto":
        mode = "value" if not kept else "line" if len(kept) == 1 else "map"
    auto: list[str] = []
    if mode == "map":
        if len(kept) < 2:
            names = ", ".join(dims[i] for i in kept) or "none"
            mesh = [c.name for c in geo_coords(group) if kept and c.dimensions == (names,)]
            hint = (
                f"; {names} has latitude/longitude in {', '.join(mesh)}: it is a mesh or a "
                f"set of points, which ncgaze does not draw as a map"
                if mesh
                else ""
            )
            raise NcGazeError(
                f"a map needs two dimensions longer than 1, but the selection "
                f"leaves {len(kept)} ({names}){hint}; try --plot line or --plot hist"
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
        data, used, stride = read_subset(var, index, LIMITS[mode])
    except (RuntimeError, OSError, ValueError) as e:
        raise NcGazeError(f"could not read {var.name!r}: {e}") from None
    plan = Plan(mode, data, used, kept, auto, stride, str(attr(var, "units", "") or ""))
    if mode == "map":
        plan.geo = _map_geo(group, var, plan)
    return plan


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
    ycoord = find_coord(group, dims[yi])
    top_large = (
        str(attr(ycoord, "positive", "up")).lower() != "down" if ycoord is not None else True
    )
    data = plan.data
    if ynum is not None and len(ynum) > 1:
        flip = (ynum[-1] > ynum[0]) == top_large
    else:  # a plain index: north up if a 2-D latitude says where north is, else index up
        lat = next((v for c, v in plan.geo if geo_kind(c) == "lat"), None)
        flip = ycoord is None and label_variable(group, dims[yi]) is None  # names stay in order
        if lat is not None and np.isfinite(lat[0]).any() and np.isfinite(lat[-1]).any():
            flip = np.nanmean(lat[-1]) > np.nanmean(lat[0])
    if flip:
        data, ylab = data[::-1], ylab[::-1]
        ynum = ynum[::-1] if ynum is not None else None
    return data, (ylab, yunits, ynum), xaxis


def show(console: Console, group, var, o: PlotOptions) -> None:
    if o.mode == "none":
        return
    if not is_numeric(var):
        preview(console, var)
        return
    plan = prepare(group, var, o)
    mode, data, used, kept, stride, units = (
        plan.mode,
        plan.data,
        plan.used,
        plan.kept,
        plan.stride,
        plan.units,
    )
    shape, dims = var.shape, var.dimensions
    line = selection_text(group, var, used)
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

    if mode == "value":
        console.print(
            Text.assemble(
                ("value  ", "dim"), (fmt_num(data.item(), 8), "bold"), f" {units}" if units else ""
            )
        )
        return

    title = Text(var.name, style="bold cyan")
    if units:
        title.append(f" [{units}]", style="green")
    if stride > 1:
        title.append(f"  every {ordinal(stride)} point along each axis", style="yellow")

    if mode == "hist":
        valid = int(np.isfinite(data).sum())
        title.append(f"  histogram of {valid:,} values", style="dim")
        console.print(title)
        _print(console, histogram(data.ravel(), bins=o.bins, max_width=width, ascii=ascii))
        return

    if mode == "line":
        i = kept[0]
        positions = np.arange(shape[i])[used[i]]
        labels, xunits, _ = dim_labels(group, dims[i], positions)
        title.append(f"  along {dims[i]}" + (f" [{xunits}]" if xunits else ""), style="dim")
        console.print(title)
        _print(
            console,
            lineplot(data, max_width=width, max_rows=min(height, 25), ascii=ascii, xlabels=labels),
        )
        return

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
    console.print(title)
    if not np.isfinite(data).any():
        console.print(Text("(all values in this slice are missing)", style="yellow"))
        return
    _print(
        console,
        heatmap(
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
        ),
    )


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
