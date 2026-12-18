"""The tools a model calls to inspect a dataset. Every number an answer uses should come from one.

All tools are bounded (they refuse selections too large to read or return) and only read the
data; `plot` also writes the PNG it returns. `Toolbox.call` never raises: failures come back as
an error result the model can read and act on. `ncgaze mcp` serves these tools over MCP.
"""

from __future__ import annotations

import inspect
import io
import json
import math
import os
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
from rich.console import Console

from . import NcGazeError
from .coords import (
    as_float,
    attr,
    dim_labels,
    find_coord,
    fmt_num,
    geo_coords,
    is_numeric,
    json_safe,
)
from .describe import classify, coord_summary, describe_file, describe_variable, find_variable
from .selection import LISTENERS, announce, build_index, parse_assignments, read, slice_len
from .view import PlotOptions, prepare, show

MAX_READ = 50_000_000  # values a tool may read for one exact computation
MAX_POINTS = 500  # values a tool may return to the model
MAX_RESULT_CHARS = 12_000
MAX_OVERVIEW_CHARS = 8_000

SEL_HELP = (
    "Select by coordinate value, comma-separated DIM=VALUE pairs. A single value picks "
    "the nearest point ('lat=45.5', 'time=2001-07-01'); 'a..b' picks an inclusive range "
    "('lat=40..60, time=2001-01..2001-06'; a partial end date covers its whole year, month "
    "or day, so 'time=2001..2003' is three full years). "
    "Dimensions labelled by names (e.g. stations) accept a name: 'station=Cedar Creek'. "
    "Omit to use the whole variable."
)
ISEL_HELP = (
    "Select by integer index, comma-separated DIM=INDEX pairs: 'time=0', 'time=-1' "
    "(last), 'lev=2:5' (slice). Needed for dimensions without a coordinate variable."
)


def _num(x):
    """Round to 6 significant digits for compact, readable JSON; NaN/inf become None."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.6g}")


def _aux_value(value) -> str:
    """An auxiliary coordinate value as text: a station name, or a rounded number."""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.ndarray) and value.dtype.kind == "S":
        return b"".join(value.tolist()).decode(errors="replace").strip()
    if isinstance(value, np.ndarray) and value.dtype.kind not in "biufcm":
        # Strings in Zarr: zarr-python 3 returns a 0-d array of StringDType, object or <U.
        return "".join(str(x) for x in value.ravel().tolist()).strip()
    if np.ma.is_masked(value):
        return "missing"
    if isinstance(value, (float, np.floating, np.ndarray)):
        return fmt_num(float(value))
    return str(value)


def _assignments(spec) -> dict[str, str]:
    """A tool's sel or isel: 'time=0,lat=10', or the object {"time": 0, "lat": 10}, which
    some clients send although the schema asks for a string."""
    if isinstance(spec, dict):
        return {str(k).strip(): str(v).strip() for k, v in spec.items()}
    return parse_assignments([str(spec)] if spec else [])


def _tool(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": properties, "required": required or []},
    }


VARIABLE = {
    "type": "string",
    "description": "Variable name or group path, e.g. 'tas' or 'forecast/q'.",
}
SEL = {"type": "string", "description": SEL_HELP}
ISEL = {"type": "string", "description": ISEL_HELP}
WEIGHTS = {
    "type": "string",
    "enum": ["auto", "area", "none"],
    "description": "Weights for mean and std. auto (default): cell areas if the variable's "
    "CF cell_measures names an area variable in the file, else cos(latitude) when averaging "
    "over a latitude dimension, else none. area: like auto, but an error if neither applies. "
    "none: plain averages over grid points.",
}

TOOLS = [
    _tool(
        "overview",
        "Structure of a file: format, global attributes, dimensions with coordinate ranges "
        "and spacing, and every variable with its dimensions, shape, units and description.",
        {},
    ),
    _tool(
        "describe_variable",
        "Attributes, dimensions, coordinate ranges and auxiliary coordinates of one variable.",
        {"variable": VARIABLE},
        ["variable"],
    ),
    _tool(
        "stats",
        "Exact count, missing, min, max, mean, std and median over a selection of a variable, "
        "plus the coordinates where the min and max occur. Mean and std are area-weighted "
        "by default: by cell areas, or by cos(latitude) on latitude-longitude grids (see "
        "weights); min, max and median are not. The result's 'weighting' field says which "
        "weights were used.",
        {"variable": VARIABLE, "sel": SEL, "isel": ISEL, "weights": WEIGHTS},
        ["variable"],
    ),
    _tool(
        "reduce",
        "Aggregate a selection over some dimensions and return the values along the remaining "
        "ones (at most 500), with the min and max of the result. E.g. a domain-mean time "
        "series: over=['lat','lon']; a time-mean map of a small region: over=['time']. "
        "mean and std are area-weighted when 'over' includes latitude or the dimensions of "
        "the variable's cell areas (see weights); sum, min, max, median and count never are. "
        "The result's 'weighting' field says which weights were used.",
        {
            "variable": VARIABLE,
            "over": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Dimensions to aggregate over.",
            },
            "how": {
                "type": "string",
                "enum": ["mean", "sum", "min", "max", "std", "median", "count"],
                "description": "Aggregation (default mean). 'count' counts valid values.",
            },
            "sel": SEL,
            "isel": ISEL,
            "weights": WEIGHTS,
        },
        ["variable", "over"],
    ),
    _tool(
        "top_values",
        "The n largest (or smallest) values in a selection, each with its coordinates.",
        {
            "variable": VARIABLE,
            "n": {"type": "integer", "description": "How many values (default 5, max 50)."},
            "largest": {
                "type": "boolean",
                "description": "True for largest (default), false for smallest.",
            },
            "sel": SEL,
            "isel": ISEL,
        },
        ["variable"],
    ),
    _tool(
        "plot",
        "Plot a selection: a colour map for 2-D data or for an unstructured mesh, a line plot "
        "for 1-D (bars for named "
        "categories such as stations), or a histogram. Returns a PNG image you can look at, "
        "saved to a file whose path is given, plus an ASCII version for text-only displays. "
        "Tell the user where the PNG is; show the ASCII plot in a code block if they cannot "
        "see images.",
        {
            "variable": VARIABLE,
            "kind": {
                "type": "string",
                "enum": ["auto", "map", "line", "spaghetti", "hist"],
                "description": (
                    "Plot type (default auto: line for 1-D, map for 2-D, a map of points "
                    "for mesh nodes or cells with x/y or latitude/longitude coordinates, and "
                    "spaghetti, one line per member and their mean, for ensemble members by "
                    "one other dimension)."
                ),
            },
            "sel": SEL,
            "isel": ISEL,
            "cmap": {
                "type": "string",
                "enum": ["auto", "viridis", "rdbu", "blues", "gray"],
                "description": "Colour map for maps (default auto: rdbu for data centred "
                "on zero, else viridis).",
            },
            "robust": {
                "type": "boolean",
                "description": "Scale colours to the 2nd-98th percentile, ignoring outliers.",
            },
            "output": {
                "type": "string",
                "description": "Where to save the PNG (must end in .png; an existing file is "
                "refused unless overwrite is true). Default: a new file in "
                "~/.cache/ncgaze/plots/.",
            },
            "overwrite": {
                "type": "boolean",
                "description": "Replace the output file if it already exists (default false). "
                "Only set this when the user asked to replace that file.",
            },
            "ascii": {"type": "boolean", "description": "Include the ASCII plot (default true)."},
        },
        ["variable"],
    ),
]
NAMES = [t["name"] for t in TOOLS]


class Result(NamedTuple):
    text: str  # JSON for data tools; a caption and file path for plot
    is_error: bool = False
    image: bytes | None = None  # PNG


def plot_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ncgaze" / "plots"


def _png_path(output: str | None, variable: str, overwrite: bool = False) -> Path:
    if output:
        path = Path(os.path.expanduser(output)).resolve()
        if path.suffix.lower() != ".png":
            raise NcGazeError("output must be a .png path")
        if not path.parent.is_dir():
            raise NcGazeError(f"folder does not exist: {path.parent}")
        if path.exists() and not overwrite:
            raise NcGazeError(_exists_message(path))
        return path
    folder = plot_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M%S}-{variable.strip('/').replace('/', '_')}"
    path, n = folder / f"{stem}.png", 1
    while path.exists():
        n += 1
        path = folder / f"{stem}-{n}.png"
    return path


def _exists_message(path: Path) -> str:
    return (
        f"{path} already exists and was left unchanged. Choose another output path, omit "
        f"output to save a new file in {plot_dir()}, or pass overwrite=true if the user "
        f"asked to replace this file."
    )


LATITUDE_UNITS = {"degrees_north", "degree_north", "degrees_n", "degree_n", "degreesn", "degreen"}


def _is_latitude(c) -> bool:
    units = str(attr(c, "units", "") or "").strip().lower()
    return is_numeric(c) and (attr(c, "standard_name") == "latitude" or units in LATITUDE_UNITS)


def _find_in_parents(group, name: str):
    while group is not None and name not in group.variables:
        group = group.parent
    return None if group is None else group.variables[name]


def _weighted_mean_std(data: np.ndarray, w: np.ndarray, axis):
    """Weighted mean and (population) std over `axis`, giving missing values zero weight."""
    w = np.broadcast_to(w, data.shape)
    ok = np.isfinite(data) & np.isfinite(w)
    w = np.where(ok, w, 0.0)
    x = np.where(ok, data, 0.0)
    total = w.sum(axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):  # no valid values: NaN, reported as null
        mean = (w * x).sum(axis=axis, keepdims=True) / total
        var = (w * (x - mean) ** 2).sum(axis=axis, keepdims=True) / total
    return mean.squeeze(axis), np.sqrt(var).squeeze(axis)


def ascii_plot(group, var, opts: PlotOptions, plan=None) -> str:
    out = io.StringIO()
    console = Console(file=out, width=100, height=40, color_system=None, highlight=False)
    show(console, group, var, PlotOptions(**{**opts.__dict__, "ascii": True}), plan)
    return out.getvalue().rstrip()


class Toolbox:
    """The tools, bound to one open dataset (netCDF4.Dataset or a Zarr store)."""

    def __init__(self, ds, path: str):
        self.ds = ds
        self.path = path

    def call(self, name: str, arguments: dict | None) -> Result:
        fn = getattr(self, f"tool_{name}", None) if name in NAMES else None
        if fn is None:
            return Result(f"unknown tool {name!r}; available: {', '.join(NAMES)}", True)
        try:  # only a call that does not fit the tool is bad arguments, not a TypeError inside
            inspect.signature(fn).bind(**(arguments or {}))
        except TypeError as e:
            return Result(f"bad arguments for {name}: {e}", True)
        notes: list[str] = []
        LISTENERS.append(notes.append)
        try:
            result = fn(**(arguments or {}))
        except NcGazeError as e:
            return Result(str(e), True)
        except Exception as e:  # report and keep going; the model sees the failure
            return Result(f"{type(e).__name__}: {e}", True)
        finally:
            LISTENERS.remove(notes.append)
        if isinstance(result, Result):
            if notes:  # why the call was slow, and how the file is laid out
                result = result._replace(text=result.text + "\nnote: " + notes[0])
            return result
        if notes and isinstance(result, dict):
            result["note"] = notes[0]
        text = json.dumps(json_safe(result), allow_nan=False)
        if len(text) > MAX_RESULT_CHARS:
            return Result(
                f"result too large ({len(text):,} characters); narrow the selection", True
            )
        return Result(text)

    def tool_overview(self) -> dict:
        """Compact description of the whole file, shortened in steps if it gets too long:
        without attributes, then with briefer variables, then listing only the first ones."""
        info = describe_file(self.path, self.ds, self.ds, stats=False)

        def variable(v: dict, brief: bool) -> dict:
            keys = ("units", "long_name") if brief else ("units", "long_name", "standard_name")
            out = {"path": v["path"], "dims": v["dimensions"]}
            if not brief:
                out.update(kind=v["kind"], shape=v["shape"], dtype=v["dtype"])
            return out | {k: v["attributes"][k] for k in keys if k in v["attributes"]}

        def group(g: dict, level: int) -> dict:
            by_name = {v["name"]: v for v in g["variables"]}
            out = {
                "path": g["path"],
                "dimensions": [
                    {
                        "name": d["name"],
                        "size": d["size"],
                        **({"unlimited": True} if d["unlimited"] else {}),
                        **(
                            {"coordinate": by_name[d["name"]]["coordinate"]}
                            if "coordinate" in by_name.get(d["name"], {})
                            else {}
                        ),
                        **({"lat_lon_variables": d["geo"]["variables"]} if "geo" in d else {}),
                    }
                    for d in g["dimensions"]
                ],
                "variables": [variable(v, False) for v in g["variables"]],
                "groups": [group(sub, level) for sub in g["groups"]],
            }
            if level >= 2:  # data variables briefly, the others by name only
                data = [v for v in g["variables"] if v["kind"] == "data"]
                out["variables"] = [variable(v, True) for v in data]
                out["other_variables"] = [v["path"] for v in g["variables"] if v["kind"] != "data"]
            if level >= 3 and len(out["variables"]) > 30:
                out["variables_omitted"] = len(out["variables"]) - 30
                out["variables"] = out["variables"][:30]
                out["other_variables"] = out["other_variables"][:30]
            if level == 0 and g["attributes"]:
                out["attributes"] = {
                    k: str(val)[:200] for k, val in list(g["attributes"].items())[:20]
                }
            return out

        compact = {"file": info["file"], "format": info["format"]}
        for level in range(4):
            compact["root"] = group(info["root"], level)
            if len(json.dumps(compact)) <= MAX_OVERVIEW_CHARS:
                break
        if level >= 2:
            compact["note"] = "shortened; use describe_variable for any variable's details"
        return compact

    # --- helpers --------------------------------------------------------------------

    def _variable(self, variable: str):
        group, var = find_variable(self.ds, None, str(variable))
        if not is_numeric(var):
            raise NcGazeError(
                f"{var.name!r} is not numeric ({var.dtype}); use describe_variable to see it"
            )
        return group, var

    def _select(self, group, var, sel, isel):
        index = build_index(
            var,
            group,
            _assignments(isel),
            _assignments(sel),
        )
        kept = [i for i, ix in enumerate(index) if isinstance(ix, slice)]
        n = math.prod(slice_len(index[i], var.shape[i]) for i in kept)
        if n > MAX_READ:
            raise NcGazeError(
                f"selection has {n:,} values, more than the {MAX_READ:,} a tool "
                f"may read; narrow it with sel/isel"
            )
        announce(var, index)
        data = read(var, index)
        positions = {i: np.arange(var.shape[i])[index[i]] for i in kept}
        return index, kept, data, positions

    def _aux(self, group, var) -> dict:
        """Auxiliary coordinates to report with a location: 1-D ones named in the variable's
        `coordinates` attribute or giving latitude/longitude, keyed by their dimension, and
        2-D latitude/longitude (curvilinear grids), keyed by their dimensions as a tuple."""
        out: dict = {}
        found = []
        for name in str(attr(var, "coordinates", "") or "").split():
            g = group
            while g is not None and name not in g.variables:
                g = g.parent
            if g is not None:
                found.append(g.variables[name])
        for c in geo_coords(group):
            if all(c is not f for f in found):
                found.append(c)
        for aux in found:
            if aux.ndim == 1 and aux.dimensions[0] in var.dimensions:
                out.setdefault(aux.dimensions[0], []).append(aux)
            elif aux.ndim > 1 and set(aux.dimensions) <= set(var.dimensions):
                out.setdefault(tuple(aux.dimensions), []).append(aux)
        return out

    def _label(self, group, dim: str, pos: int, aux: dict) -> str:
        if find_coord(group, dim) is None:
            text = f"index {pos}"
        else:
            labels, units, _ = dim_labels(group, dim, [pos])
            text = labels[0] + (f" {units}" if units else "") + f" (index {pos})"
        for a in aux.get(dim, []):
            value = a[pos]
            text += f", {a.name}={_aux_value(value)}"
        return text

    def _describe_selection(self, group, var, index, aux) -> dict:
        out = {}
        for i, (dim, ix) in enumerate(zip(var.dimensions, index, strict=True)):
            n = var.shape[i]
            if not isinstance(ix, slice):
                out[dim] = self._label(group, dim, ix, aux)
                continue
            r = range(*ix.indices(n))
            if len(r) == n:
                out[dim] = f"all {n}"
            else:
                first = self._label(group, dim, r[0], {})
                last = self._label(group, dim, r[-1], {})
                out[dim] = f"{len(r)} values: {first} … {last}"
        return out

    def _location(self, group, var, kept, positions, data_shape, flat_index, aux) -> dict:
        unravel = np.unravel_index(flat_index, data_shape)
        at = {var.dimensions[i]: int(positions[i][u]) for i, u in zip(kept, unravel, strict=True)}
        out = {dim: self._label(group, dim, pos, aux) for dim, pos in at.items()}
        for dims, coords in aux.items():  # 2-D coordinates, e.g. lat_rho and lon_rho
            if isinstance(dims, tuple) and all(d in at for d in dims):
                for c in coords:
                    out[c.name] = _aux_value(c[tuple(at[d] for d in dims)])
        return out

    def _weights(self, group, var, index, kept, positions, over, mode):
        """Weights for averaging the selected data over the dimensions `over`, and a label.

        The weights broadcast against the selected data. Weights that do not vary along any
        dimension in `over` would not change the result, so they are not used or reported.
        """
        if mode not in WEIGHTS["enum"]:
            raise NcGazeError(f"weights must be one of {', '.join(WEIGHTS['enum'])}")
        if mode == "none":
            return None, "none"
        kept_dims = [var.dimensions[i] for i in kept]
        # CF cell areas: the exact answer, and right on any grid, including curvilinear ones.
        m = re.search(r"\barea:\s*(\S+)", str(attr(var, "cell_measures", "") or ""))
        area = _find_in_parents(group, m[1]) if m else None
        if (
            area is not None
            and is_numeric(area)
            and set(area.dimensions) <= set(var.dimensions)
            and set(area.dimensions) & set(over)
        ):
            sub = tuple(index[var.dimensions.index(d)] for d in area.dimensions)
            a = as_float(area[sub])
            a_dims = [
                d for d, ix in zip(area.dimensions, sub, strict=True) if isinstance(ix, slice)
            ]
            a = a.transpose(sorted(range(a.ndim), key=lambda k: kept_dims.index(a_dims[k])))
            shape = [len(positions[i]) if var.dimensions[i] in a_dims else 1 for i in kept]
            return a.reshape(shape), f"cell area ({area.name})"
        # On a regular latitude-longitude grid a cell's area is proportional to cos(latitude).
        aux = self._aux(group, var)
        for axis, i in enumerate(kept):
            dim = var.dimensions[i]
            if dim not in over:
                continue
            for c in (find_coord(group, dim), *aux.get(dim, [])):
                if c is not None and _is_latitude(c):
                    lat = as_float(c[:])[positions[i]]
                    w = np.clip(np.cos(np.deg2rad(lat)), 0, None)  # cos(±90°) may be -6e-17
                    shape = [-1 if j == axis else 1 for j in range(len(kept))]
                    return w.reshape(shape), "cos(latitude)"
        if mode == "area":
            raise NcGazeError(
                f"no area weights for {var.name} over {', '.join(over) or 'no dimensions'}: "
                f"it has no cell_measures area variable in this file, and none of these "
                f"dimensions has a latitude coordinate. Use weights='none' for plain averages."
            )
        return None, "none"

    # --- tools ----------------------------------------------------------------------

    def tool_describe_variable(self, variable: str) -> dict:
        group, var = find_variable(self.ds, None, str(variable))
        info = describe_variable(var, classify(group)[var.name], stats=False, coords=True)
        info.pop("storage", None)
        coords = {}
        for dim in var.dimensions:
            c = find_coord(group, dim)
            coords[dim] = (
                coord_summary(c) if c is not None and is_numeric(c) else "no coordinate variable"
            )
        info["coordinates"] = coords
        aux = {d: [a.name for a in v] for d, v in self._aux(group, var).items() if d in coords}
        if aux:  # 1-D; 2-D ones are in geo_coordinates, with their ranges
            info["auxiliary_coordinates"] = aux
        return info

    def tool_stats(
        self,
        variable: str,
        sel: str | None = None,
        isel: str | None = None,
        weights: str = "auto",
    ) -> dict:
        group, var = self._variable(variable)
        index, kept, data, positions = self._select(group, var, sel, isel)
        all_dims = [var.dimensions[i] for i in kept]
        w, weighting = self._weights(group, var, index, kept, positions, all_dims, weights)
        aux = self._aux(group, var)
        flat = data.ravel()
        ok = np.isfinite(flat)
        out = {
            "variable": var.name,
            "units": str(attr(var, "units", "") or ""),
            "selection": self._describe_selection(group, var, index, aux),
            "weighting": weighting,
            "count": int(flat.size),
            "valid": int(ok.sum()),
            "missing": int(flat.size - ok.sum()),
            "missing_percent": _num(100 * (1 - ok.mean())) if flat.size else None,
        }
        if ok.any():
            valid = flat[ok]
            mean, std = (
                (valid.mean(), valid.std()) if w is None else _weighted_mean_std(data, w, None)
            )
            out.update(
                min=_num(valid.min()),
                max=_num(valid.max()),
                mean=_num(mean),
                std=_num(std),
                median=_num(np.median(valid)),
            )
            if data.ndim:
                out["min_at"] = self._location(
                    group, var, kept, positions, data.shape, int(np.nanargmin(data)), aux
                )
                out["max_at"] = self._location(
                    group, var, kept, positions, data.shape, int(np.nanargmax(data)), aux
                )
        return out

    def tool_reduce(
        self,
        variable: str,
        over,
        how: str = "mean",
        sel: str | None = None,
        isel: str | None = None,
        weights: str = "auto",
    ) -> dict:
        funcs = {
            "mean": np.nanmean,
            "sum": np.nansum,
            "min": np.nanmin,
            "max": np.nanmax,
            "std": np.nanstd,
            "median": np.nanmedian,
            "count": lambda a, axis: np.isfinite(a).sum(axis=axis),
        }
        if how not in funcs:
            raise NcGazeError(f"how must be one of {', '.join(funcs)}")
        if weights not in WEIGHTS["enum"]:
            raise NcGazeError(f"weights must be one of {', '.join(WEIGHTS['enum'])}")
        if isinstance(over, str):
            over = [d.strip() for d in over.split(",") if d.strip()]
        group, var = self._variable(variable)
        index, kept, data, positions = self._select(group, var, sel, isel)
        kept_dims = [var.dimensions[i] for i in kept]
        bad = [d for d in over if d not in kept_dims]
        if bad:
            raise NcGazeError(
                f"cannot reduce over {', '.join(bad)}: free dimensions after the "
                f"selection are {', '.join(kept_dims) or 'none'}"
            )
        axes = tuple(kept_dims.index(d) for d in over)
        # Only averages are weighted: a sum stays a sum (an area integral is another quantity).
        w, weighting = (
            self._weights(group, var, index, kept, positions, over, weights)
            if how in ("mean", "std")
            else (None, "none")
        )
        if w is not None:
            result = _weighted_mean_std(data, w, axes)[how == "std"]
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
                result = np.asarray(funcs[how](data, axis=axes), dtype=float)
        remaining = [i for i in kept if var.dimensions[i] not in over]
        if result.size > MAX_POINTS:
            raise NcGazeError(
                f"result would have {result.size:,} values (limit {MAX_POINTS}); "
                f"select a smaller range or reduce over more dimensions"
            )
        aux = self._aux(group, var)
        out = {
            "variable": var.name,
            "units": str(attr(var, "units", "") or ""),
            "how": how,
            "over": over,
            "weighting": weighting,
            "selection": self._describe_selection(group, var, index, aux),
            "dims": [var.dimensions[i] for i in remaining],
        }
        if not remaining:
            out["value"] = _num(result)
            return out
        out["coords"] = {
            var.dimensions[i]: [
                self._label(group, var.dimensions[i], int(p), aux) for p in positions[i]
            ]
            for i in remaining
        }
        out["values"] = np.vectorize(_num, otypes=[object])(result).tolist()
        if np.isfinite(result).any():
            for key, fn in (("min", np.nanargmin), ("max", np.nanargmax)):
                flat_index = int(fn(result))
                out[key] = {
                    "value": _num(result.ravel()[flat_index]),
                    "at": self._location(
                        group, var, remaining, positions, result.shape, flat_index, aux
                    ),
                }
        return out

    def tool_top_values(
        self,
        variable: str,
        n: int = 5,
        largest: bool = True,
        sel: str | None = None,
        isel: str | None = None,
    ) -> dict:
        n = max(1, min(int(n), 50))
        group, var = self._variable(variable)
        index, kept, data, positions = self._select(group, var, sel, isel)
        aux = self._aux(group, var)
        flat = data.ravel()
        valid = np.flatnonzero(np.isfinite(flat))
        order = valid[np.argsort(flat[valid], kind="stable")]
        picks = order[::-1][:n] if largest else order[:n]
        return {
            "variable": var.name,
            "units": str(attr(var, "units", "") or ""),
            "selection": self._describe_selection(group, var, index, aux),
            "largest" if largest else "smallest": [
                {
                    "value": _num(flat[i]),
                    "at": self._location(group, var, kept, positions, data.shape, int(i), aux),
                }
                for i in picks
            ],
        }

    def tool_plot(
        self,
        variable: str,
        kind: str = "auto",
        sel: str | None = None,
        isel: str | None = None,
        cmap: str = "auto",
        robust: bool = False,
        output: str | None = None,
        ascii: bool = True,
        overwrite: bool = False,
    ) -> Result:
        from .figure import render

        group, var = self._variable(variable)
        # A model could name a user's file by mistake: only an explicit JSON true replaces it.
        overwrite = overwrite is True
        path = _png_path(output, variable, overwrite)  # before rendering, to fail fast
        opts = PlotOptions(
            mode=kind,
            cmap=cmap,
            robust=bool(robust),
            sel=_assignments(sel),
            isel=_assignments(isel),
        )
        plan = prepare(group, var, opts) if is_numeric(var) else None
        png, caption = render(group, var, opts, plan)
        try:  # exclusive create: a file that appeared while rendering is not replaced either
            with open(path, "wb" if overwrite else "xb") as f:
                f.write(png)
        except FileExistsError:
            raise NcGazeError(_exists_message(path)) from None
        text = f"{caption}\nPNG saved to {path}"
        if ascii:
            text += "\n\n" + ascii_plot(group, var, opts, plan)
        return Result(text, False, png)
