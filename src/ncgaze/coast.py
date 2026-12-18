"""Coastlines, to tell where a map is: Natural Earth's, at 1:110m and 1:50m (public domain).

data/coast.npz holds each as int16 hundredths of a degree, (longitude, latitude).

A map's axes are latitude and longitude, the x and y of a grid mapping (a projection, or a
rotated pole), or plain indices with 2-D latitude and longitude for each cell (curvilinear
grids). The coast is placed by the axes' values in the first two cases, and by finding each
point of it among the cells in the last.
"""

from __future__ import annotations

from functools import cache
from importlib.resources import files

import numpy as np

# In degrees along a map's longer side. A wide map gets the coarse coastline, as islands and
# fjords would run together. A small one gets none: the 1:50m line is only good to about 10 km.
WIDE, SMALL = 60, 10
BREAK = -32768  # between lines, in the file
DEGREE = 111_195.0  # metres along a great circle
JUMP = 0.5  # a step between coast points longer than this part of the map is a seam, not coast


@cache
def _load(name: str) -> np.ndarray:
    with (files(__package__) / "data" / "coast.npz").open("rb") as f, np.load(f) as npz:
        a = npz[name]
    return np.where(a == BREAK, np.nan, a / 100.0)


def _coast(extent: float) -> np.ndarray | None:
    """The coast for a map `extent` degrees across, or None if it is too small for one."""
    if not extent >= SMALL:  # NaN too
        return None
    return _load("coast_110m" if extent > WIDE else "coast_50m")


def coastline(xs, ys, x_is_lon: bool = True, forward=None) -> np.ndarray | None:
    """The coast as points on a map, NaN between lines, or None for too small a map.

    xs and ys are the degrees at the centre of each column and, from the top, each row. The
    result is (x, y) as fractions of the map's width and height from its top left corner.
    forward, from projection.project, turns longitude and latitude into the degrees of a
    rotated pole first.
    """
    lons, lats = (xs, ys) if x_is_lon else (ys, xs)
    coast = _coast(max(abs(lons[-1] - lons[0]), abs(lats[-1] - lats[0])))
    if coast is None:
        return None
    if forward is not None:
        coast = np.stack(forward(coast[:, 0], coast[:, 1]), axis=1)
    lo, hi = min(lons[0], lons[-1]), max(lons[0], lons[-1])
    turns = [t for t in (-360, 0, 360) if t - 180 <= hi and t + 180 >= lo]
    gap = np.full((1, 2), np.nan)
    both = np.vstack([p for t in turns for p in (coast + np.array([t, 0]), gap)])
    lon, lat = _fraction(both[:, 0], lons), _fraction(both[:, 1], lats)
    points = np.stack([lon, lat] if x_is_lon else [lat, lon], axis=1)
    return points if forward is None else _seams(points)


def coastline_projected(xs, ys, forward, metres: float = 1.0) -> np.ndarray | None:
    """The coast on a map whose axes are a projection's x and y, as for coastline.

    forward is from projection.project; metres is the length of one unit of the axes, to
    tell how large the map is.
    """
    extent = max(abs(xs[-1] - xs[0]), abs(ys[-1] - ys[0])) * metres / DEGREE
    coast = _coast(extent)
    if coast is None:
        return None
    x, y = forward(coast[:, 0], coast[:, 1])
    return _seams(np.stack([_fraction(x, xs), _fraction(y, ys)], axis=1))


def coastline_curvilinear(lat: np.ndarray, lon: np.ndarray) -> np.ndarray | None:
    """The coast on a map of a grid's cells, given their 2-D latitude and longitude in degrees
    (row 0 drawn at the top), as for coastline.

    Each point of the coast is found among the cells: first the nearest of a few hundred,
    then by Gauss-Newton steps on the cells' positions, interpolated bilinearly as points on
    the unit sphere (so the poles and the date line need no special care). Points that land
    outside the grid, or between cells that are far apart (a seam), are left out.
    """
    ny, nx = lat.shape
    grid = _xyz(lon, lat)
    ok = np.isfinite(grid).all(axis=-1)
    if ny < 2 or nx < 2 or ok.sum() < 4:
        return None
    nodes = grid[ok]
    centre = nodes.mean(axis=0)
    centre /= np.linalg.norm(centre)
    reach = np.degrees(np.arccos(np.clip(nodes @ centre, -1, 1)).max())
    rows, cols = grid[ny // 2], grid[:, nx // 2]
    extent = max(_length(rows), _length(cols))
    coast = _coast(extent)
    if coast is None:
        return None
    points = _xyz(coast[:, 0], coast[:, 1])
    cell = extent / max(ny, nx)
    near = np.flatnonzero(points @ centre >= np.cos(np.radians(min(180, reach + 2 * cell))))
    out = np.full((len(points), 2), np.nan)
    if near.size:
        r, c = _locate(grid, ok, points[near])
        inside = (r >= -0.5) & (r <= ny - 0.5) & (c >= -0.5) & (c <= nx - 0.5)
        out[near[inside]] = np.stack([(c[inside] + 0.5) / nx, (r[inside] + 0.5) / ny], axis=1)
    return _seams(out)


def _xyz(lon, lat) -> np.ndarray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def _length(points: np.ndarray) -> float:
    """Degrees along a line of points on the unit sphere, skipping missing ones."""
    p = points[np.isfinite(points).all(axis=-1)]
    dots = np.clip((p[1:] * p[:-1]).sum(axis=-1), -1, 1)
    return float(np.degrees(np.arccos(dots)).sum())


def _locate(grid: np.ndarray, ok: np.ndarray, p: np.ndarray, steps: int = 12):
    """Fractional (row, column) of unit vectors p among a grid of them, NaN where not found."""
    ny, nx, _ = grid.shape
    every = max(1, int(np.ceil(np.sqrt(ny * nx / 400))))
    rr, cc = np.mgrid[0:ny:every, 0:nx:every]
    keep = ok[rr, cc]
    rr, cc = rr[keep], cc[keep]
    coarse = grid[rr, cc]
    best = np.empty(len(p), dtype=int)
    for i in range(0, len(p), 8192):  # nearest coarse node, a block of points at a time
        best[i : i + 8192] = np.argmax(p[i : i + 8192] @ coarse.T, axis=1)
    r, c = rr[best].astype(float), cc[best].astype(float)
    filled = np.where(ok[..., None], grid, 0.0)
    for _ in range(steps):
        at, dr, dc = _bilinear(filled, r, c)
        res = p - at
        a11, a12, a22 = (dr * dr).sum(1), (dr * dc).sum(1), (dc * dc).sum(1)
        b1, b2 = (dr * res).sum(1), (dc * res).sum(1)
        with np.errstate(all="ignore"):
            det = a11 * a22 - a12 * a12
            step_r = (a22 * b1 - a12 * b2) / det
            step_c = (a11 * b2 - a12 * b1) / det
        limit = 2.0 * every
        r = np.clip(r + np.clip(np.nan_to_num(step_r), -limit, limit), -1, ny)
        c = np.clip(c + np.clip(np.nan_to_num(step_c), -limit, limit), -1, nx)
    at, dr, dc = _bilinear(filled, r, c)
    at /= np.linalg.norm(at, axis=1, keepdims=True)
    size = np.maximum(np.linalg.norm(dr, axis=1), np.linalg.norm(dc, axis=1))
    # Found: within about a cell of where it should be, among cells that all have positions.
    i, j = np.clip(np.floor(r), 0, ny - 2).astype(int), np.clip(np.floor(c), 0, nx - 2).astype(int)
    whole = ok[i, j] & ok[i + 1, j] & ok[i, j + 1] & ok[i + 1, j + 1]
    found = whole & (np.linalg.norm(p - at, axis=1) < size)
    return np.where(found, r, np.nan), np.where(found, c, np.nan)


def _bilinear(grid: np.ndarray, r: np.ndarray, c: np.ndarray):
    """The grid at fractional (row, column), and its derivatives along rows and columns;
    beyond the edges, the edge cells carried on."""
    ny, nx, _ = grid.shape
    i = np.clip(np.floor(r), 0, ny - 2).astype(int)
    j = np.clip(np.floor(c), 0, nx - 2).astype(int)
    u, v = (r - i)[:, None], (c - j)[:, None]
    g00, g01, g10, g11 = grid[i, j], grid[i, j + 1], grid[i + 1, j], grid[i + 1, j + 1]
    at = g00 * (1 - u) * (1 - v) + g01 * (1 - u) * v + g10 * u * (1 - v) + g11 * u * v
    dr = (g10 - g00) * (1 - v) + (g11 - g01) * v
    dc = (g01 - g00) * (1 - u) + (g11 - g10) * u
    return at, dr, dc


def _seams(points: np.ndarray) -> np.ndarray:
    """Break the line where it jumps across the map: a cut in a projection, or a grid's seam."""
    step = np.hypot(*np.diff(points, axis=0).T)
    jumps = np.flatnonzero(step > JUMP) + 1
    return np.insert(points, jumps, np.nan, axis=0) if jumps.size else points


def _fraction(values: np.ndarray, centres) -> np.ndarray:
    """Where values lie along an axis of cell centres: 0 at its start, 1 at its end."""
    c = np.asarray(centres, dtype=float)
    n = len(c)
    edges = np.r_[c[0] - (c[1] - c[0]) / 2, (c[1:] + c[:-1]) / 2, c[-1] + (c[-1] - c[-2]) / 2]
    at = np.linspace(0, 1, n + 1)
    if edges[0] > edges[-1]:
        edges, at = edges[::-1], at[::-1]
    return np.interp(values, edges, at, left=np.nan, right=np.nan)
