"""Coastlines, to tell where a map is: Natural Earth's, at 1:110m and 1:50m (public domain).

data/coast.npz holds each as int16 hundredths of a degree, (longitude, latitude).
"""

from __future__ import annotations

from functools import cache
from importlib.resources import files

import numpy as np

# In degrees along a map's longer side. A wide map gets the coarse coastline, as islands and
# fjords would run together. A small one gets none: the 1:50m line is only good to about 10 km.
WIDE, SMALL = 60, 10
BREAK = -32768  # between lines, in the file


@cache
def _load(name: str) -> np.ndarray:
    with (files(__package__) / "data" / "coast.npz").open("rb") as f, np.load(f) as npz:
        a = npz[name]
    return np.where(a == BREAK, np.nan, a / 100.0)


def coastline(xs, ys, x_is_lon: bool = True) -> np.ndarray | None:
    """The coast as points on a map, NaN between lines, or None for too small a map.

    xs and ys are the degrees at the centre of each column and, from the top, each row. The
    result is (x, y) as fractions of the map's width and height from its top left corner.
    """
    lons, lats = (xs, ys) if x_is_lon else (ys, xs)
    extent = max(abs(lons[-1] - lons[0]), abs(lats[-1] - lats[0]))
    if extent < SMALL:
        return None
    coast = _load("coast_110m" if extent > WIDE else "coast_50m")
    lo, hi = min(lons[0], lons[-1]), max(lons[0], lons[-1])
    turns = [t for t in (-360, 0, 360) if t - 180 <= hi and t + 180 >= lo]
    gap = np.full((1, 2), np.nan)
    both = np.vstack([p for t in turns for p in (coast + np.array([t, 0]), gap)])
    lon, lat = _fraction(both[:, 0], lons), _fraction(both[:, 1], lats)
    return np.stack([lon, lat] if x_is_lon else [lat, lon], axis=1)


def _fraction(values: np.ndarray, centres) -> np.ndarray:
    """Where values lie along an axis of cell centres: 0 at its start, 1 at its end."""
    c = np.asarray(centres, dtype=float)
    n = len(c)
    edges = np.r_[c[0] - (c[1] - c[0]) / 2, (c[1:] + c[:-1]) / 2, c[-1] + (c[-1] - c[-2]) / 2]
    at = np.linspace(0, 1, n + 1)
    if edges[0] > edges[-1]:
        edges, at = edges[::-1], at[::-1]
    return np.interp(values, edges, at, left=np.nan, right=np.nan)
