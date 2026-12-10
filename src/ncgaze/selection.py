"""Turn --isel / --sel arguments into netCDF index tuples, and read bounded subsets."""

from __future__ import annotations

import math
import time

import netCDF4
import numpy as np

from . import NcGazeError
from .coords import (
    as_float,
    attr,
    chunks_touched,
    decode_time,
    find_coord,
    fmt_num,
    geo_kind,
    is_date,
    is_numeric,
    is_time,
    label_variable,
    parse_time,
)
from .zarrstore import is_url


def parse_assignments(items: list[str] | None) -> dict[str, str]:
    """['time=0,lev=2', 'lat=10'] -> {'time': '0', 'lev': '2', 'lat': '10'}"""
    out: dict[str, str] = {}
    for item in items or []:
        for part in item.split(","):
            if not part.strip():
                continue
            if "=" not in part:
                raise NcGazeError(f"bad selection {part!r}; expected DIM=VALUE")
            key, _, value = part.partition("=")
            out[key.strip()] = value.strip()
    return out


def _int(text: str, dim: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise NcGazeError(
            f"--isel {dim}: {text!r} is not an integer index (use --sel for coordinate values)"
        ) from None


def parse_isel(dim: str, spec: str, size: int) -> int | slice:
    """Index ('5', '-1') or slice ('10:20', '::4') along a dimension of length `size`."""
    if ":" in spec:
        parts = spec.split(":")
        if len(parts) > 3:
            raise NcGazeError(f"--isel {dim}={spec}: bad slice")
        sl = slice(*[_int(p, dim) if p.strip() else None for p in parts])
        if sl.step is not None and sl.step <= 0:
            raise NcGazeError(f"--isel {dim}={spec}: step must be positive")
        start, stop, step = sl.indices(size)
        if not len(range(start, stop, step)):
            raise NcGazeError(f"--isel {dim}={spec}: empty selection (length {size})")
        return slice(start, stop, step)
    i = _int(spec, dim)
    if not -size <= i < size:
        raise NcGazeError(f"--isel {dim}={i}: out of range (length {size})")
    return i % size


def parse_label(dim: str, spec: str, labels_var) -> int:
    """Pick a position along `dim` by its string label: exact match, else unique substring."""
    labels = [str(x) for x in labels_var[:]]
    want = spec.strip().casefold()
    exact = [i for i, s in enumerate(labels) if s.casefold() == want]
    hits = exact or [i for i, s in enumerate(labels) if want in s.casefold()]
    if len(hits) == 1:
        return hits[0]
    shown = ", ".join(labels[:10]) + (" …" if len(labels) > 10 else "")
    problem = "matches several" if hits else "matches none"
    raise NcGazeError(f"--sel {dim}={spec}: {problem} of the {labels_var.name} labels ({shown})")


def parse_sel(dim: str, spec: str, coord, labels=None) -> int | slice:
    """Nearest coordinate value ('45.5', '2001-03-01'), inclusive range ('40..50'),
    or, for a dimension labelled by strings, a label ('Cedar Creek')."""
    if (coord is None or not is_numeric(coord)) and labels is not None:
        return parse_label(dim, spec, labels)
    if coord is None or not is_numeric(coord):
        raise NcGazeError(
            f"dimension {dim!r} has no numeric coordinate variable; use --isel {dim}=INDEX"
        )
    vals = as_float(coord[:])
    if not np.isfinite(vals).any():
        raise NcGazeError(f"coordinate {dim!r} has no valid values")
    time = is_time(coord)

    def conv(text: str, end: bool = False) -> float:
        if time:
            return parse_time(text, coord, end)
        try:
            return float(text)
        except ValueError:
            raise NcGazeError(f"--sel {dim}: {text!r} is not a number") from None

    sep = ".." if ".." in spec else (":" if not time and ":" in spec else None)
    if sep:
        a, _, b = spec.partition(sep)
        lo = conv(a) if a.strip() else -math.inf
        hi = conv(b, end=True) if b.strip() else math.inf
        if time and is_date(b):  # a date ending a range covers its whole period (see parse_time)
            hit = np.flatnonzero((vals >= lo) & (vals < hi))
        else:
            lo, hi = min(lo, hi), max(lo, hi)
            hit = np.flatnonzero((vals >= lo) & (vals <= hi))
            if _wraps(coord):
                hit = _longitudes(dim, spec, vals, lo, hi, hit)
        if not hit.size:
            ends = np.array([np.nanmin(vals), np.nanmax(vals)])
            first, last = decode_time(coord, ends) if time else [fmt_num(v) for v in ends]
            raise NcGazeError(
                f"--sel {dim}={spec}: no values in range (coordinate spans {first} … {last})"
            )
        return slice(int(hit[0]), int(hit[-1]) + 1, 1)
    away = np.abs(vals - conv(spec))
    if _wraps(coord):  # -114 is 246: files run from -180 to 180 or from 0 to 360
        away = np.abs((vals - conv(spec) + 180) % 360 - 180)
    return int(np.nanargmin(away))


def _wraps(coord) -> bool:
    units = str(attr(coord, "units", "") or "").lower()
    return geo_kind(coord) == "lon" and units.startswith("degree")


def _longitudes(dim: str, spec: str, vals, lo: float, hi: float, hit):
    """The positions of a longitude range given in either convention (-180 to 180, 0 to 360)."""
    if hi - lo >= 360:
        return np.flatnonzero(np.isfinite(vals))
    for turn in (-360, 360):
        more = np.flatnonzero((vals >= lo + turn) & (vals <= hi + turn))
        if not hit.size:
            hit = more
        # A point shared by both ends of the globe is no reason to complain.
        elif len(set(np.round(vals[more] % 360, 6)) - set(np.round(vals[hit] % 360, 6))) > 1:
            edge = fmt_num(vals[0]), fmt_num(vals[-1])
            raise NcGazeError(
                f"--sel {dim}={spec} crosses the edge of the file's longitudes "
                f"({edge[0]} … {edge[1]}); select one side of it at a time"
            )
    return hit


def build_index(var, group, isel: dict[str, str], sel: dict[str, str]) -> list:
    dims = list(var.dimensions)
    index: list = [slice(0, n, 1) for n in var.shape]
    for flag, mapping in (("isel", isel), ("sel", sel)):
        for dim, spec in mapping.items():
            if dim not in dims:
                aux = group.variables.get(dim)
                hint = (  # e.g. --sel lat_rho=29 on a curvilinear grid
                    f"; {dim} is a coordinate along {', '.join(aux.dimensions)}, "
                    f"select by index along those"
                    if aux is not None and aux.ndim and set(aux.dimensions) <= set(dims)
                    else ""
                )
                raise NcGazeError(
                    f"--{flag}: {var.name!r} has no dimension {dim!r} "
                    f"(its dimensions: {', '.join(dims) or 'none'}){hint}"
                )
            i = dims.index(dim)
            if flag == "isel":
                index[i] = parse_isel(dim, spec, var.shape[i])
            else:
                index[i] = parse_sel(dim, spec, find_coord(group, dim), label_variable(group, dim))
    return index


def slice_len(ix: slice, size: int) -> int:
    return len(range(*ix.indices(size)))


# A read whose chunks add up to more than this (uncompressed), and to many times the data
# selected, gets a note first: a snapshot of a file chunked for time series reads all of it.
SLOW_READ_BYTES = 1_000_000_000
LISTENERS: list = []  # callables given each note; the CLI prints it, the MCP tools return it


def human_size(nbytes: float) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if nbytes >= scale:
            return f"{nbytes / scale:,.1f} {unit}"
    return f"{int(nbytes)} bytes"


def read_note(var, index: list) -> str | None:
    """Why a read will be slow, if its chunks hold far more than the selection, else None."""
    try:
        chunks = var.chunking()
    except (AttributeError, RuntimeError):
        return None
    if chunks in (None, "contiguous") or dap_slab(var):  # contiguous files read just the part
        return None
    itemsize = getattr(var.dtype, "itemsize", 8)
    touched = chunks_touched(var.shape, chunks, tuple(index))
    nbytes = touched * math.prod(chunks) * itemsize
    wanted = itemsize * math.prod(
        slice_len(ix, n) for ix, n in zip(index, var.shape, strict=True) if isinstance(ix, slice)
    )
    if nbytes < SLOW_READ_BYTES or nbytes < 10 * wanted:
        return None
    layout = " × ".join(f"{c} {d}" for c, d in zip(chunks, var.dimensions, strict=True))
    return (
        f"this reads {touched:,} chunks ({human_size(nbytes)} uncompressed) to get "
        f"{human_size(wanted)} of {var.name}, which is stored in chunks of {layout}; "
        "it may take a while"
    )


def announce(var, index: list) -> None:
    if LISTENERS:
        note = read_note(var, index)
        if note:
            for listener in LISTENERS:
                listener(note)


def read_subset(var, index: list, limit: int) -> tuple[np.ndarray, list, int]:
    """Read var[index] as floats, striding every kept dimension if it exceeds `limit` elements.

    Returns the data, the index actually used, and the stride applied (1 = full resolution).
    """
    index = list(index)
    kept = [i for i, ix in enumerate(index) if isinstance(ix, slice)]
    total = math.prod(slice_len(index[i], var.shape[i]) for i in kept)
    stride = 1
    if kept and total > limit:
        stride = math.ceil((total / limit) ** (1 / len(kept)))
        for i in kept:
            start, stop, step = index[i].indices(var.shape[i])
            index[i] = slice(start, stop, step * stride)
    announce(var, index)
    return read(var, index), index, stride


SLAB = 1 << 22  # elements read at once when thinning a strided selection
# Some OPeNDAP servers (NOAA PSL) cut off large responses, and libnetcdf then fills the rest
# with zeros without raising. Requests of a few MB stay well under where that starts (~10 MB).
DAP_REQUEST_BYTES = 4_000_000


def dap_slab(var) -> int | None:
    """Elements one OPeNDAP request may carry for `var`, or None for files and Zarr stores."""
    if not isinstance(var, netCDF4.Variable):
        return None
    try:
        remote = is_url(var.group().filepath())
    except ValueError:  # an in-memory dataset has no path
        return None
    return max(1, DAP_REQUEST_BYTES // getattr(var.dtype, "itemsize", 8)) if remote else None


def dap_get(var, key):
    """var[key], retrying an OPeNDAP request the server refused after a run of others.

    NOAA PSL answers "NetCDF: Access failure" now and then partway through a long series of
    requests; the same request succeeds moments later.
    """
    for wait in (1, 3, None):
        try:
            return var[key]
        except RuntimeError:
            if wait is None or not dap_slab(var):
                raise
            time.sleep(wait)


def read(var, index: list, slab: int = SLAB) -> np.ndarray:
    """var[index] as floats (NaN where missing).

    netCDF's own strided reads fetch element by element and can take minutes on a large
    chunked file. Read unstrided slabs of at most ~`slab` elements instead and thin them
    in memory, splitting the selection along its outermost strided dimension. OPeNDAP reads
    are split into small requests even when unstrided (see DAP_REQUEST_BYTES).
    """
    if not index:
        return as_float(var[...])
    if not isinstance(var, netCDF4.Variable):
        # Zarr reads strided selections chunk by chunk, and a single read keeps a remote
        # store's download limit applied to the whole selection rather than to each slab.
        return as_float(var[tuple(index)])
    dap = dap_slab(var)
    if dap:
        slab = min(slab, dap)
    steps = [ix.step if isinstance(ix, slice) else 1 for ix in index]
    whole = [slice(ix.start, ix.stop) if isinstance(ix, slice) else ix for ix in index]
    sizes = [
        slice_len(w, n) if isinstance(w, slice) else 1
        for w, n in zip(whole, var.shape, strict=True)
    ]
    strided = any(s not in (None, 1) for s in steps)
    if not strided and (not dap or math.prod(sizes) <= slab):
        return as_float(dap_get(var, tuple(index)))
    if math.prod(sizes) <= slab:
        thin = tuple(slice(None, None, ix.step) for ix in index if isinstance(ix, slice))
        return as_float(dap_get(var, tuple(whole)))[thin].copy()  # copy: don't keep the slab alive
    k = next((i for i, s in enumerate(steps) if s not in (None, 1)), None)
    if k is None:  # an unstrided OPeNDAP read: split along the outermost dimension that can
        k = next(i for i, ix in enumerate(index) if isinstance(ix, slice) and sizes[i] > 1)
    axis = sum(isinstance(ix, slice) for ix in index[:k])  # where dimension k lands
    start, stop, step = index[k].indices(var.shape[k])
    rest = math.prod(sizes) // sizes[k]
    if rest * step <= slab:  # several positions along k fit in one slab
        run = slab // rest // step * step
        parts = [
            read(var, [*index[:k], slice(a, min(a + run, stop), step), *index[k + 1 :]], slab)
            for a in range(start, stop, run)
        ]
        return np.concatenate(parts, axis=axis)
    parts = [read(var, [*index[:k], p, *index[k + 1 :]], slab) for p in range(start, stop, step)]
    return np.stack(parts, axis=axis)
