"""Collect a structured description of a netCDF file (used for both text and JSON output)."""

from __future__ import annotations

import difflib
import math
import os
import time

import numpy as np

from . import NcGazeError
from .coords import (
    as_float,
    attr,
    calendar,
    decode_time,
    describe_step,
    find_coord,
    geo_coords,
    is_numeric,
    is_time,
    label_variable,
    py,
)
from .stats import compute_stats
from .zarrstore import ZarrVariable


def walk(group):
    yield group
    for sub in group.groups.values():
        yield from walk(sub)


def var_path(var) -> str:
    gp = var.group().path
    return f"/{var.name}" if gp == "/" else f"{gp}/{var.name}"


def get_group(ds, path: str | None):
    if not path or path.strip("/") == "":
        return ds
    g = ds
    for part in path.strip("/").split("/"):
        if part not in g.groups:
            avail = ", ".join(sub.path for sub in walk(ds) if sub is not ds) or "none"
            raise NcGazeError(f"no group {path!r} (groups: {avail})")
        g = g.groups[part]
    return g


def find_variable(ds, group_path: str | None, name: str):
    """Locate a variable by name or path; search all groups if the name is unambiguous."""
    stripped = name.strip("/")
    if "/" in stripped:
        gpath, _, vname = stripped.rpartition("/")
        g = get_group(ds, gpath)
        if vname in g.variables:
            return g, g.variables[vname]
    else:
        vname = stripped
        g = get_group(ds, group_path)
        if vname in g.variables:
            return g, g.variables[vname]
        matches = [(gg, gg.variables[vname]) for gg in walk(ds) if vname in gg.variables]
        if len(matches) == 1:
            return matches[0]
        if matches:
            paths = ", ".join(var_path(v) for _, v in matches)
            raise NcGazeError(f"{name!r} is ambiguous: {paths}")
    candidates = {
        p for gg in walk(ds) for v in gg.variables.values() for p in (v.name, var_path(v))
    }
    close = difflib.get_close_matches(vname, candidates, n=3, cutoff=0.5)
    hint = f"; did you mean {', '.join(close)}?" if close else ""
    raise NcGazeError(f"no variable {name!r}{hint}")


def attributes(obj) -> dict:
    return {k: py(obj.getncattr(k)) for k in obj.ncattrs()}


def _referenced(group) -> set[str]:
    """Names referenced from CF attributes (coordinates, bounds, grid_mapping, ...) and UGRID
    mesh attributes (mesh, node_coordinates, face_node_connectivity, ...)."""
    names: set[str] = set()
    for v in group.variables.values():
        keys = ["coordinates", "bounds", "climatology", "grid_mapping", "cell_measures"]
        keys += ["formula_terms", "mesh"]
        if attr(v, "cf_role") == "mesh_topology":
            names.add(v.name)
            keys += [k for k in v.ncattrs() if k.endswith(("_coordinates", "_connectivity"))]
        for key in keys:
            value = attr(v, key)
            if not isinstance(value, str):
                continue
            tokens = value.split()
            if key == "grid_mapping" and ":" in value:  # "crs: lat lon" extended form
                names.update(t[:-1] for t in tokens if t.endswith(":"))
            elif key == "formula_terms":  # "s: s_rho C: Cs_r eta: zeta depth: h"
                # Coefficients and parameters are auxiliary; fields such as ROMS's free
                # surface zeta or a hybrid level's surface pressure are data in their own right.
                for t in tokens:
                    term = group.variables.get(t)
                    if not t.endswith(":") and (term is None or term.ndim <= 1):
                        names.add(t)
            elif key == "cell_measures":  # "area: cell_area"
                names.update(t for t in tokens if not t.endswith(":"))
            else:
                names.update(tokens)
    return names


def classify(group) -> dict[str, str]:
    """Map variable name -> 'coord' | 'aux' | 'data'."""
    refs = _referenced(group)
    kinds = {}
    for name, v in group.variables.items():
        if v.ndim == 1 and v.dimensions[0] == name:
            kinds[name] = "coord"
        elif name in refs:
            kinds[name] = "aux"
        else:
            kinds[name] = "data"
    return kinds


def dtype_name(var) -> str:
    dt = var.dtype
    if dt is str:
        return "string"
    name = dt.name if isinstance(dt, np.dtype) else str(dt)
    if isinstance(dt, np.dtype) and dt.names:  # an HDF5 or NetCDF-4 compound type
        fields = ", ".join(f"{n} {dt.fields[n][0].name}" for n in dt.names)
        return f"compound ({fields})"
    if isinstance(dt, np.dtype) and dt.kind == "S" and dt.itemsize == 1:
        name = "char"
    if "scale_factor" in var.ncattrs() or "add_offset" in var.ncattrs():
        name += " (packed)"
    return name


def storage(var) -> dict:
    out: dict = {}
    try:
        ch = var.chunking()
        out["chunking"] = ch if isinstance(ch, str) else [int(c) for c in ch]
    except Exception:
        pass
    try:
        filters = var.filters() or {}
    except Exception:
        filters = {}
    active = {k: py(v) for k, v in filters.items() if v}
    if active:
        out["filters"] = active
    return out


# Beyond this many chunks, a coordinate is summarized from its ends (1-D) or its range is
# left out (2-D): each chunk is a file or a request. MUR SST's time axis is 6443 values in
# 1289 chunks; a store written a time step at a time can have one chunk per value.
REMOTE_COORD_CHUNKS, LOCAL_COORD_CHUNKS = 64, 256


def _many_chunks(var) -> bool:
    """Whether reading a Zarr coordinate in full would read too many chunks (see above)."""
    if not isinstance(var, ZarrVariable):  # netCDF reads many small chunks from one file
        return False
    chunks = var.chunking()
    if chunks == "contiguous":
        return False
    count = math.prod(math.ceil(n / c) for n, c in zip(var.shape, chunks, strict=True))
    remote = getattr(var.group(), "read_limit", None) is not None
    return count > (REMOTE_COORD_CHUNKS if remote else LOCAL_COORD_CHUNKS)


def coord_summary(var) -> dict:
    n = int(var.shape[0])
    out: dict = {"n": n, "units": str(attr(var, "units", "") or "")}
    if n == 0:
        return out
    full = n <= 5_000_000 and not _many_chunks(var)
    vals = (
        as_float(var[:]) if full else np.concatenate([as_float(var[0:2]), as_float(var[n - 1 : n])])
    )
    if is_time(var):
        out["first"], out["last"] = decode_time(var, np.array([vals[0], vals[-1]]))
        out["calendar"] = calendar(var)
    else:
        out["first"], out["last"] = py(vals[0]), py(vals[-1])
    if n > 1:
        d = np.diff(vals if full else vals[:2])
        d = d[np.isfinite(d)]
        if d.size:
            out["step"] = describe_step(d, var) + ("" if full else " (from first step)")
            if full:
                out["order"] = (
                    "ascending" if (d > 0).all() else "descending" if (d < 0).all() else "unordered"
                )
    return out


def geo_summary(var) -> list[dict]:
    """The variable's latitude/longitude coordinates that are not 1-D dimension coordinates
    (2-D curvilinear, mesh or station coordinates), with their ranges."""
    out = []
    for c in geo_coords(var.group()):
        if not set(c.dimensions) <= set(var.dimensions):
            continue
        entry = {"name": c.name, "dimensions": list(c.dimensions)}
        entry["units"] = str(attr(c, "units", "") or "")
        n = int(np.prod(c.shape, dtype=np.int64))
        small = n <= 5_000_000 and not _many_chunks(c)
        values = as_float(c[...]) if small else np.array([])  # skip huge or scattered ones
        if np.isfinite(values).any():
            entry["min"], entry["max"] = float(np.nanmin(values)), float(np.nanmax(values))
        out.append(entry)
    return out


def describe_variable(var, kind: str, stats: bool = False, coords: bool = False) -> dict:
    shape = [int(s) for s in var.shape]
    d = {
        "name": var.name,
        "path": var_path(var),
        "kind": kind,
        "dimensions": list(var.dimensions),
        "shape": shape,
        "dtype": dtype_name(var),
        "attributes": attributes(var),
        "storage": storage(var),
    }
    if isinstance(var.dtype, np.dtype):
        d["size_bytes"] = int(np.prod(shape, dtype=np.int64)) * var.dtype.itemsize
    if kind == "coord" and is_numeric(var):
        d["coordinate"] = coord_summary(var)
    if coords and kind != "coord":
        geo = geo_summary(var)
        if geo:
            d["geo_coordinates"] = geo
    if stats and is_numeric(var):
        try:
            d["stats"] = compute_stats(var)
        except Exception as e:  # e.g. a compression filter plugin is missing
            d["stats"] = {"error": str(e)}
    return d


def _dimension(group, name: str, dim) -> dict:
    out = {"name": name, "size": len(dim), "unlimited": dim.isunlimited()}
    if find_coord(group, name) is None:
        geo = [c for c in geo_coords(group) if name in c.dimensions]
        if geo:  # 2-D (curvilinear) or mesh/station latitude and longitude along this dimension
            out["geo"] = {"variables": [c.name for c in geo], "ndim": max(c.ndim for c in geo)}
        labels = label_variable(group, name)
        if labels is not None:  # e.g. station_name along station
            out["labels"] = {
                "variable": labels.name,
                "first": [str(v) for v in labels[: min(len(dim), 5)]],
            }
    return out


def describe_group(group, stats: bool = False) -> dict:
    kinds = classify(group)
    return {
        "path": group.path,
        "dimensions": [_dimension(group, name, dim) for name, dim in group.dimensions.items()],
        "attributes": attributes(group),
        "variables": [
            describe_variable(v, kinds[name], stats and kinds[name] != "coord")
            for name, v in group.variables.items()
        ],
        "groups": [describe_group(g, stats) for g in group.groups.values()],
    }


SIZE_SECONDS = 0.5  # adding up a Zarr store's files stops here: some have millions


def _size(path: str) -> tuple[int | None, bool]:
    """(bytes on disk, whether that is all of them)."""
    if os.path.isfile(path):
        return os.path.getsize(path), True
    if not os.path.isdir(path):
        return None, True
    total, stop, todo = 0, time.monotonic() + SIZE_SECONDS, [path]
    seen = 0
    while todo:
        try:
            with os.scandir(todo.pop()) as entries:
                for e in entries:
                    seen += 1
                    if seen % 1000 == 0 and time.monotonic() >= stop:
                        return total, False
                    if e.is_dir(follow_symlinks=False):
                        todo.append(e.path)
                    elif e.is_file():
                        total += e.stat().st_size
        except OSError:
            continue
    return total, True


def describe_file(path: str, ds, group, stats: bool = False) -> dict:
    fmt, disk = getattr(ds, "data_model", None), getattr(ds, "disk_format", None)
    if fmt == "NETCDF4" and plain_hdf5(ds):
        fmt, disk = "HDF5", None
    size, whole = _size(path)
    out = {
        "file": path if "://" in path else os.path.abspath(path),
        "size_bytes": size,
        "format": fmt,
        "disk_format": disk,
        "root": describe_group(group, stats),
    }
    if not whole:
        out["size_partial"] = True  # size_bytes is what was counted in SIZE_SECONDS
    return out


def plain_hdf5(ds) -> bool:
    """Whether an HDF5 file was written by something other than the NetCDF library (h5py,
    instrument software): its datasets have no dimension scales, so libnetcdf numbers them
    phony_dim_0, phony_dim_1, ..."""
    return any(d.startswith("phony_dim_") for g in walk(ds) for d in g.dimensions)
