"""Attribute access, CF time decoding, coordinate lookup and number formatting."""

from __future__ import annotations

import re
from datetime import timedelta

import cftime
import numpy as np

from . import NcGazeError


def attr(obj, name, default=None):
    """Return a netCDF attribute, or `default` if it is absent."""
    if name in obj.ncattrs():
        return obj.getncattr(name)
    return default


def py(value):
    """Convert numpy/bytes attribute values to plain Python (for display and JSON)."""
    if isinstance(value, np.ndarray):
        return [py(v) for v in value.tolist()] if value.ndim else py(value.item())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def json_safe(obj):
    """Replace NaN and infinities (e.g. a _FillValue of NaN) with None: strict JSON has no NaN."""
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def is_numeric(var) -> bool:
    dt = var.dtype
    return isinstance(dt, np.dtype) and dt.kind in "biuf"


def as_float(a) -> np.ndarray:
    """Float64 array with masked/fill values replaced by NaN."""
    if np.ma.isMaskedArray(a):
        return np.ma.filled(a.astype(np.float64), np.nan)
    return np.asarray(a, dtype=np.float64)


def fmt_num(x, digits: int = 6) -> str:
    if x is None:
        return "–"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if not np.isfinite(x):
        return str(x)
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    if 1 <= abs(x) < 1e15:  # keep every integer digit: -1314500.5 not -1.3145e+06
        digits = max(digits, len(str(int(abs(x)))))
    return f"{x:.{digits}g}"


def human_size(nbytes: float | None) -> str:
    """Bytes in decimal units, as disks and downloads count them: 1.5 GB is 1.5e9 bytes."""
    if nbytes is None:
        return "–"
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if nbytes >= scale:
            return f"{nbytes / scale:,.1f} {unit}"
    return f"{int(nbytes)} bytes"


# --- CF time -----------------------------------------------------------------


def is_time(var) -> bool:
    units = attr(var, "units")
    return isinstance(units, str) and " since " in units.lower()


def calendar(var) -> str:
    # An empty calendar attribute (seen in UGRID test files) means the default.
    return str(attr(var, "calendar", "") or "standard").strip().lower() or "standard"


def _format_dates(dates) -> list[str]:
    if all(d.hour == 0 and d.minute == 0 and d.second == 0 for d in dates):
        fmt = "%Y-%m-%d"
    elif all(d.second == 0 for d in dates):
        fmt = "%Y-%m-%d %H:%M"
    else:
        fmt = "%Y-%m-%d %H:%M:%S"
    return [d.strftime(fmt) for d in dates]


def decode_time(var, values) -> list[str | None]:
    """Decode raw CF time values to date strings (None where missing)."""
    vals = as_float(values).ravel()
    out: list[str | None] = [None] * len(vals)
    ok = np.isfinite(vals)
    if not ok.any():
        return out
    try:
        dates = np.atleast_1d(cftime.num2date(vals[ok], attr(var, "units"), calendar=calendar(var)))
    except Exception:  # undecodable units/calendar: fall back to raw numbers
        return [fmt_num(v) if np.isfinite(v) else None for v in vals]
    for i, s in zip(np.flatnonzero(ok), _format_dates(dates), strict=True):
        out[i] = s
    return out


# A time of day only follows a day: in '2001-07 12:00' the 12 would take the day's place.
_DATE = re.compile(
    r"^\s*(\d{1,4})-(\d{1,2})(?:-(\d{1,2})"
    r"(?:[T ](\d{1,2})(?::(\d{1,2})(?::(\d{1,2})(?:\.\d*)?)?)?)?)?\s*Z?\s*$"
)


# A bare four-digit year on a time axis is a year, not a raw time value: '2014' means
# 2014-01-01, and ending a range it covers the whole year. Write '2014.0' for the raw number.
_YEAR = re.compile(r"^\s*(\d{4})\s*$")


def parse_time(text: str, var, end: bool = False) -> float:
    """Convert 'YYYY[-MM[-DD[THH[:MM[:SS]]]]]' (or a raw number) to the variable's time units.

    With end=True a date names the whole period it spells out, and the start of the next
    period is returned: the end of a range '2001-01..2001-12' is 2002-01-01 (exclusive), so
    mid-month or 6-hourly steps in December are included. Raw numbers are returned as is.
    """
    year = _YEAR.match(text)
    if year:
        y = int(year[1]) + (1 if end else 0)
        try:
            dt = cftime.datetime(y, 1, 1, calendar=calendar(var))
            return float(cftime.date2num(dt, attr(var, "units"), calendar=calendar(var)))
        except ValueError as e:
            raise NcGazeError(f"invalid date {text!r}: {e}") from None
    m = _DATE.match(text)
    if not m:
        try:
            return float(text)
        except ValueError:
            raise NcGazeError(
                f"cannot read {text!r} as a date; use YYYY, YYYY-MM or YYYY-MM-DD[THH:MM[:SS]]"
            ) from None
    given = [int(g) for g in m.groups() if g is not None]
    y, mo, d, h, mi, s = given + [1, 0, 0, 0][len(given) - 2 :]
    try:
        dt = cftime.datetime(y, mo, d, h, mi, s, calendar=calendar(var))
        if end and len(given) == 2:
            dt = cftime.datetime(y + mo // 12, mo % 12 + 1, 1, calendar=calendar(var))
        elif end:
            unit = ("days", "hours", "minutes", "seconds")[len(given) - 3]
            dt += timedelta(**{unit: 1})
        return float(cftime.date2num(dt, attr(var, "units"), calendar=calendar(var)))
    except ValueError as e:
        raise NcGazeError(f"invalid date {text!r}: {e}") from None


def is_date(text: str) -> bool:
    return _DATE.match(text) is not None or _YEAR.match(text) is not None


_SECONDS_PER = {
    "days": 86400,
    "day": 86400,
    "d": 86400,
    "hours": 3600,
    "hour": 3600,
    "hrs": 3600,
    "hr": 3600,
    "h": 3600,
    "minutes": 60,
    "minute": 60,
    "mins": 60,
    "min": 60,
    "seconds": 1,
    "second": 1,
    "secs": 1,
    "sec": 1,
    "s": 1,
    "milliseconds": 1e-3,
    "millisecond": 1e-3,
    "ms": 1e-3,
}


def _human_duration(seconds: float) -> str:
    for name, size in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        n = seconds / size
        if n >= 1 and abs(n - round(n)) < 1e-6 * max(1.0, n):
            n = round(n)
            return f"{n} {name}{'s' if n != 1 else ''}"
    return f"{seconds:g} seconds"


def describe_step(d: np.ndarray, var) -> str:
    """Describe the spacing of a coordinate given its (finite) differences."""
    regular = np.allclose(d, d[0], rtol=1e-3, atol=0)
    if is_time(var):
        unit = str(attr(var, "units")).lower().split(" since ")[0].strip()
        scale = _SECONDS_PER.get(unit)
        if scale is not None:
            secs = np.abs(d) * scale
            if regular:
                return _human_duration(float(secs[0]))
            days_lo, days_hi = secs.min() / 86400, secs.max() / 86400
            for name, lo, hi in (("monthly", 28, 31), ("seasonal", 89, 92), ("yearly", 365, 366)):
                if lo <= days_lo and days_hi <= hi:
                    return name
            shortest, longest = (
                _human_duration(float(secs.min())),
                _human_duration(float(secs.max())),
            )
            return f"irregular ({shortest} – {longest})"
    if regular:
        return f"Δ {fmt_num(d[0])}"
    lo, hi = sorted((fmt_num(abs(d).min()), fmt_num(abs(d).max())), key=float)
    return f"irregular, |Δ| {lo}–{hi}"


# --- coordinate lookup -------------------------------------------------------


def lookup(group, name: str):
    """The variable called `name` in this group or the nearest parent that has one, or None."""
    while group is not None and name not in group.variables:
        group = group.parent
    return None if group is None else group.variables[name]


def find_coord(group, dim: str):
    """The coordinate variable for `dim`, searching this group then its parents."""
    g = group
    while g is not None:
        v = g.variables.get(dim)
        if v is not None and v.ndim == 1 and v.dimensions[0] == dim:
            return v
        g = g.parent
    return None


LAT_UNITS = {"degrees_north", "degree_north", "degrees_n", "degree_n", "degreesn", "degreen"}
LON_UNITS = {"degrees_east", "degree_east", "degrees_e", "degree_e", "degreese", "degreee"}


def geo_kind(var) -> str | None:
    """'lat' or 'lon' for a latitude or longitude variable (by standard_name or units)."""
    name = str(attr(var, "standard_name", "") or "").lower()
    units = str(attr(var, "units", "") or "").lower()
    if name in ("latitude", "grid_latitude") or units in LAT_UNITS:
        return "lat"
    if name in ("longitude", "grid_longitude") or units in LON_UNITS:
        return "lon"
    return None


def geo_coords(group) -> list:
    """Latitude/longitude variables that are not dimension coordinates, latitude first.

    These are the 2-D coordinates of curvilinear grids (ROMS lat_rho, rasm yc) and the
    1-D cell or node coordinates of meshes and station lists. Parent groups are searched too.
    """
    found: dict = {}
    g = group
    while g is not None:
        for name, v in g.variables.items():
            if name in found or not v.ndim or v.dimensions == (name,) or not is_numeric(v):
                continue
            if geo_kind(v):
                found[name] = v
        g = g.parent
    return sorted(found.values(), key=lambda v: geo_kind(v) != "lat")


def label_variable(group, dim: str):
    """A 1-D string variable along `dim` (e.g. station_name), searching up through parents."""
    g = group
    while g is not None:
        for v in g.variables.values():
            if v.ndim == 1 and v.dimensions == (dim,) and v.dtype is str:
                return v
        g = g.parent
    return None


_ENSEMBLE_NAMES = {
    *("ens", "ensemble", "ensembles", "ensemble_id", "ensemble_member", "ens_member"),
    *("member", "members", "member_id", "realization", "realisation", "realizations"),
    "number",  # ECMWF's name, which cfgrib uses too
}


def is_ensemble(group, dim: str) -> bool:
    """Whether a dimension counts ensemble members: by its name, or by a variable along it
    with CF's standard_name "realization"."""
    if dim.lower() in _ENSEMBLE_NAMES:
        return True
    g = group
    while g is not None:
        for v in g.variables.values():
            if v.dimensions == (dim,) and attr(v, "standard_name") == "realization":
                return True
        g = g.parent
    return False


def dim_labels(group, dim: str, positions) -> tuple[list[str], str, np.ndarray | None]:
    """Labels, units and numeric values for positions along a dimension.

    Falls back to string labels (e.g. station names), then to the positions themselves.
    """
    positions = np.atleast_1d(np.asarray(positions, dtype=int))
    c = find_coord(group, dim)
    if c is None or not is_numeric(c):
        names = label_variable(group, dim)
        if names is not None:
            values = names[:]
            return [str(values[int(p)]) for p in positions], "", None
        return [str(int(p)) for p in positions], "", None
    vals = _values_at(c, positions)
    if is_time(c):
        return [s or "missing" for s in decode_time(c, vals)], "", vals
    return [fmt_num(v) for v in vals], str(attr(c, "units", "") or ""), vals


def _values_at(c, positions: np.ndarray) -> np.ndarray:
    """c's values at positions, reading only the part of it they span (or each one alone, if
    there are few): a coordinate in thousands of chunks is a file or request per chunk."""
    if not positions.size:
        return np.array([], dtype=float)
    positions = positions % c.shape[0]
    if positions.size <= 4:
        return np.array([as_float(c[int(p)]).item() for p in positions])
    lo, hi = int(positions.min()), int(positions.max())
    return as_float(c[lo : hi + 1])[positions - lo]


def ordinal(n: int) -> str:
    """1st, 2nd, 3rd, 4th, 11th, 12th, 13th, 21st, 31st, ..."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def chunks_touched(shape, chunks, key: tuple) -> int:
    """How many storage chunks a read of `key` (ints and slices, one per dimension) needs."""
    if chunks is None or chunks == "contiguous":
        chunks = list(shape)
    touched = 1
    for k, n, c in zip(key, shape, chunks, strict=True):
        if isinstance(k, slice):
            idx = range(*k.indices(n))
            if not idx:
                return 0
            lo, hi = min(idx[0], idx[-1]), max(idx[0], idx[-1])
            touched *= min(len(idx), hi // c - lo // c + 1)
        elif isinstance(k, (list, np.ndarray)):
            touched *= len(np.unique(np.asarray(k) % n // c))
    return touched


_PROJECTED = {"projection_x_coordinate": "x", "projection_y_coordinate": "y"}


def point_coords(group, dim: str):
    """The 1-D coordinates that place each point along `dim` on a map, as (y, x, geographic):
    latitude and longitude, or projected y and x. They make a mesh's nodes or a set of
    stations mappable. None unless both are found; parent groups are searched too."""
    found: dict = {}
    g = group
    while g is not None:
        for name, v in g.variables.items():
            if name == dim or tuple(v.dimensions) != (dim,) or not is_numeric(v):
                continue
            kind = geo_kind(v) or _PROJECTED.get(str(attr(v, "standard_name", "") or "").lower())
            kind = kind or {"X": "x", "Y": "y"}.get(str(attr(v, "axis", "") or "").upper())
            if kind:
                found.setdefault(kind, v)
        g = g.parent
    if "lat" in found and "lon" in found:
        return found["lat"], found["lon"], True
    if "y" in found and "x" in found:
        return found["y"], found["x"], False
    return None
