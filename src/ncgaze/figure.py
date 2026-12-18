"""PNG figures with matplotlib (the optional png extra).

The same selection and choices as the terminal plots (view.prepare): plot type by the number
of free dimensions, north up, positive=down axes drawn downward, and the same colour scale.
"""

from __future__ import annotations

import io
import os
import re
from datetime import datetime
from pathlib import Path

import cftime
import numpy as np

from . import NcGazeError
from .coords import (
    as_float,
    attr,
    calendar,
    dim_labels,
    find_coord,
    fmt_num,
    is_numeric,
    is_time,
    ordinal,
)
from .view import (
    Plan,
    PlotOptions,
    coast_outline,
    geo_note,
    map_axes,
    prepare,
    scale,
    selection_text,
    spaghetti,
)

MPL_CMAPS = {"viridis": "viridis", "rdbu": "RdBu_r", "blues": "Blues", "gray": "gray"}
MISSING = "#d0d0d0"


def _matplotlib():
    try:
        from matplotlib.figure import Figure
    except ImportError:
        raise NcGazeError(
            "PNG plots need the png extra: pip install 'ncgaze[png]', "
            "or run: uvx --from 'ncgaze[png]' ncgaze ..."
        ) from None
    return Figure


def render(group, var, o: PlotOptions, plan: Plan | None = None) -> tuple[bytes, str]:
    """Draw the selection (or a Plan of it, already read) as a PNG.

    Returns (png bytes, one-line caption)."""
    Figure = _matplotlib()
    if not is_numeric(var):
        raise NcGazeError(f"{var.name!r} is not numeric; nothing to plot")
    plan = plan or prepare(group, var, o)
    if plan.mode == "value":
        raise NcGazeError("the selection is a single value; nothing to plot")
    if not plan.data.size:
        raise NcGazeError("the selection has no values; nothing to plot")

    name = str(attr(var, "long_name", "") or var.name)
    quantity = name + (f" [{plan.units}]" if plan.units else "")
    sel = selection_text(group, var, plan.used)
    subtitle = sel.plain.removeprefix("selection").strip() if sel is not None else ""
    subtitle = re.sub(r" \[[^\]]*\]", "", subtitle)  # index ranges are noise in a figure
    if plan.stride > 1:
        subtitle += f"{' · ' if subtitle else ''}every {ordinal(plan.stride)} point"
    if geo_note(plan):  # a curvilinear grid drawn in index space: say where it is
        subtitle += f"{' · ' if subtitle else ''}{geo_note(plan)}"

    fig = Figure(figsize=(_width(plan), 5.2), dpi=100, layout="constrained")
    ax = fig.subplots()
    finite = plan.data[np.isfinite(plan.data)]
    if plan.mode == "hist":
        ax.hist(finite, bins=o.bins, color="#3e7cb1", edgecolor="white", linewidth=0.5)
        ax.set_xlabel(quantity)
        ax.set_ylabel("count")
    elif plan.mode == "line":
        _line(ax, group, var, plan, quantity)
    elif plan.mode == "spaghetti":
        _spaghetti(ax, group, var, plan, quantity)
    elif plan.points is not None:
        _points(fig, ax, plan, o, quantity)
    else:
        _map(fig, ax, group, var, plan, o, quantity)

    fig.suptitle(
        f"{var.name}: {name}" if name != var.name else var.name,
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=9, color="#555555")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    lo, hi = (fmt_num(finite.min()), fmt_num(finite.max())) if finite.size else ("–", "–")
    caption = (
        f"{plan.mode} of {var.name}"
        + (f" ({subtitle})" if subtitle else "")
        + f"; values {lo} to {hi}"
        + (f" {plan.units}" if plan.units else "")
        + (f"; {plan.data.size - finite.size:,} missing" if finite.size < plan.data.size else "")
    )
    return buf.getvalue(), caption


def _width(plan) -> float:
    """Figure width in inches: 10, or narrower for a map of points taller than it is wide."""
    if plan.points is None:
        return 10.0
    _, _, geographic, y, x = plan.points
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return 10.0
    dx, dy = np.ptp(x[ok]), np.ptp(y[ok])
    if geographic:
        dx *= np.cos(np.deg2rad(np.mean(y[ok])))
    return _fit_width(dx, dy)


def _fit_width(dx: float, dy: float) -> float:
    """Figure width in inches for a map dx wide and dy tall: 10, or narrower when it is tall."""
    if not dy:
        return 10.0
    return float(np.clip(4.2 * dx / dy + 2.5, 6, 10))  # map ~4.2 in tall, plus labels and bar


def _ticks(values, labels: list[str], numeric: bool) -> tuple[list[float], list[str]]:
    """Tick positions (in index units) and labels for an axis drawn by index.

    Numeric, monotonic coordinates get round values (-120, -90, ...) placed by interpolation;
    dates, names and irregular axes get about six evenly spaced labels.
    """
    n = len(labels)
    v = np.asarray(values, dtype=float) if values is not None else None
    if numeric and v is not None and n > 1 and np.all(np.isfinite(v)):
        step = np.diff(v)
        if np.all(step > 0) or np.all(step < 0):
            from matplotlib.ticker import MaxNLocator

            lo, hi = float(v.min()), float(v.max())
            ticks = [
                t
                for t in MaxNLocator(nbins=6, steps=[1, 2, 2.5, 3, 5, 10]).tick_values(lo, hi)
                if lo - 1e-9 <= t <= hi + 1e-9
            ]
            order = np.argsort(v)
            return (
                [float(np.interp(t, v[order], np.arange(n)[order])) for t in ticks],
                [fmt_num(t) for t in ticks],
            )
    picks = sorted(set(np.linspace(0, n - 1, min(n, 6)).round().astype(int).tolist()))
    return [float(i) for i in picks], [labels[i] for i in picks]


def _axis_info(group, var, dim_index: int, used):
    dim = var.dimensions[dim_index]
    labels, units, numeric = dim_labels(
        group, dim, np.arange(var.shape[dim_index])[used[dim_index]]
    )
    coord = find_coord(group, dim)
    plain_numbers = numeric is not None and not (coord is not None and is_time(coord))
    return labels, units, numeric, plain_numbers, dim + (f" [{units}]" if units else "")


_REAL_CALENDARS = {"standard", "gregorian", "proleptic_gregorian"}


def _dates(group, var, dim_index: int, used):
    """Python datetimes along a CF time axis with a real-world calendar, else None."""
    coord = find_coord(group, var.dimensions[dim_index])
    if coord is None or not is_time(coord) or calendar(coord) not in _REAL_CALENDARS:
        return None
    values = as_float(coord[:])[np.arange(var.shape[dim_index])[used[dim_index]]]
    if not np.all(np.isfinite(values)):
        return None
    try:
        return cftime.num2date(
            values,
            attr(coord, "units"),
            calendar=calendar(coord),
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=True,
        )
    except Exception:
        return None


def _draw_lines(ax, group, var, plan, draw) -> None:
    """draw(x) the series against their dimension's dates, numbers or positions."""
    labels, _, numeric, plain_numbers, title = _axis_info(group, var, plan.kept[-1], plan.used)
    dates = _dates(group, var, plan.kept[-1], plan.used)
    if dates is not None:
        from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

        draw(dates)
        locator = AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    elif plain_numbers:
        draw(numeric)
    else:
        draw(np.arange(len(labels)))
        ax.set_xticks(*_ticks(None, labels, False))
    ax.set_xlabel(title)


def _line(ax, group, var, plan, quantity: str) -> None:
    labels, _, numeric, _, title = _axis_info(group, var, plan.kept[0], plan.used)
    n = len(labels)
    style = dict(color="#1f6fb2", linewidth=2.2, marker="o" if n <= 40 else None, markersize=5)
    if numeric is None and n <= 60:  # named categories such as stations: bars
        ax.bar(np.arange(n), plan.data, color="#3e7cb1")
        ax.set_xticks(
            np.arange(n),
            labels,
            rotation=0 if max(map(len, labels)) <= 12 else 30,
            ha="center" if max(map(len, labels)) <= 12 else "right",
        )
        ax.set_xlabel(title)
    else:
        _draw_lines(ax, group, var, plan, lambda x: ax.plot(x, plan.data, **style))
    ax.set_ylabel(quantity)
    ax.grid(alpha=0.3)
    ax.margins(x=0.01)


def _spaghetti(ax, group, var, plan, quantity: str) -> None:
    """Every ensemble member as a thin grey line, and their mean as a thick one."""
    members, mean, what, gaps = spaghetti(group, var, plan)
    alpha = float(np.clip(12 / max(1, len(members)), 0.25, 0.9))  # fainter when there are more

    def draw(x) -> None:
        for k, member in enumerate(members):
            ax.plot(x, member, color="#7d8894", lw=0.9, alpha=alpha, label=None if k else what)
        if len(members) > 1:
            ax.plot(x, mean, color="#1f6fb2", lw=2.6, label=f"mean {gaps}".rstrip())

    _draw_lines(ax, group, var, plan, draw)
    if len(members):
        key = ax.legend(loc="best", frameon=False, fontsize=9)
        for handle in key.get_lines():
            handle.set_alpha(1)
    ax.set_ylabel(quantity)
    ax.grid(alpha=0.3)
    ax.margins(x=0.01)


def _map(fig, ax, group, var, plan, o: PlotOptions, quantity: str) -> None:
    import matplotlib as mpl

    data, (ylab, yunits, ynum), (xlab, xunits, xnum) = map_axes(group, var, plan)
    vmin, vmax, cmap = scale(data, o)
    yplain = _axis_info(group, var, plan.kept[0], plan.used)[3]
    xplain, xtitle = (lambda a: (a[3], a[4]))(_axis_info(group, var, plan.kept[1], plan.used))
    ytitle = _axis_info(group, var, plan.kept[0], plan.used)[4]

    colours = mpl.colormaps[MPL_CMAPS.get(cmap, cmap)].with_extremes(bad=MISSING)
    ny, nx = data.shape
    image = ax.imshow(
        np.ma.masked_invalid(data),
        cmap=colours,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        origin="upper",
        aspect="auto",
    )
    ax.set_yticks(*_ticks(ynum, ylab, yplain))
    ax.set_xticks(*_ticks(xnum, xlab, xplain))
    lengths = ("m", "km", "metres", "meters", "kilometres", "kilometers")
    degrees = "degree" in yunits.lower() and "degree" in xunits.lower()
    metres = yunits.lower() == xunits.lower() and yunits.lower() in lengths  # a projection's x, y
    if (degrees or metres) and ny > 1 and nx > 1:
        dy = abs(float(ynum[-1] - ynum[0])) / (ny - 1)
        dx = abs(float(xnum[-1] - xnum[0])) / (nx - 1)
        if dx > 0 and dy > 0:
            ax.set_aspect(dy / dx)  # a degree (or metre) as tall as it is wide
            fig.set_figwidth(_fit_width(nx * dx, ny * dy))
    ax.set_xlabel(xtitle)
    ax.set_ylabel(ytitle)
    outline = coast_outline(group, var, plan, xnum, ynum) if o.coast else None
    if outline is not None:  # fractions of the map from its top left; cells centred on indices
        ax.plot(outline[:, 0] * nx - 0.5, outline[:, 1] * ny - 0.5, color="#222222", lw=0.6)
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim(ny - 0.5, -0.5)
    bar = fig.colorbar(image, ax=ax, shrink=0.85, pad=0.02)
    bar.set_label(quantity)


def _points(fig, ax, plan, o: PlotOptions, quantity: str) -> None:
    """A map of points (mesh nodes or cells, stations) at their x/y or longitude/latitude."""
    import matplotlib as mpl

    yc, xc, geographic, y, x = plan.points
    v = plan.data.ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    have = ok & np.isfinite(v)
    vmin, vmax, cmap = scale(v[have], o)
    size = float(np.clip(30_000 / max(1, ok.sum()), 0.3, 30))  # smaller dots for more points
    if (ok & ~have).any():
        ax.scatter(x[ok & ~have], y[ok & ~have], s=size, c=MISSING, linewidths=0, rasterized=True)
    image = ax.scatter(
        x[have],
        y[have],
        c=v[have],
        s=size,
        cmap=mpl.colormaps[MPL_CMAPS.get(cmap, cmap)],
        vmin=vmin,
        vmax=vmax,
        linewidths=0,
        rasterized=True,
    )
    if o.bbox is not None:  # zoomed in (interactive maps): only that region
        ax.set_xlim(o.bbox[0], o.bbox[1])
        ax.set_ylim(o.bbox[2], o.bbox[3])
    if geographic and ok.any():  # a degree of latitude as tall as a degree of longitude is wide
        ax.set_aspect(1 / max(0.05, np.cos(np.deg2rad(np.nanmean(y[ok])))))
    else:
        ax.set_aspect("equal")

    def title(c) -> str:
        units = "degrees" if geographic else str(attr(c, "units", "") or "")
        return f"{c.name} [{units}]" if units else c.name

    ax.set_xlabel(title(xc))
    ax.set_ylabel(title(yc))
    ax.ticklabel_format(useOffset=False, style="plain")
    bar = fig.colorbar(image, ax=ax, shrink=0.85, pad=0.02)
    bar.set_label(quantity)


def plot_dir() -> Path:
    """Where PNGs go when no file is named: the cache, not the folder with the data."""
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ncgaze" / "plots"


def png_path(output: str | None, variable: str, overwrite: bool = False) -> Path:
    """A checked path to save a PNG at: `output`, or a new file in plot_dir()."""
    if output:
        path = Path(os.path.expanduser(output)).resolve()
        if path.suffix.lower() != ".png":
            raise NcGazeError("output must be a .png path")
        if not path.parent.is_dir():
            raise NcGazeError(f"folder does not exist: {path.parent}")
        if path.exists() and not overwrite:
            raise NcGazeError(exists_message(path))
        return path
    folder = plot_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M%S}-{variable.strip('/').replace('/', '_')}"
    path, n = folder / f"{stem}.png", 1
    while path.exists():
        n += 1
        path = folder / f"{stem}-{n}.png"
    return path


def exists_message(path: Path) -> str:
    return (
        f"{path} already exists and was left unchanged. Choose another output path, omit "
        f"output to save a new file in {plot_dir()}, or pass overwrite=true if the user "
        f"asked to replace this file."
    )
