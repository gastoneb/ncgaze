"""Read GRIB files (editions 1 and 2) through cfgrib and ecCodes, as netCDF4-like objects.

cfgrib maps the messages of a GRIB file onto the NetCDF data model with CF conventions:
dimensions such as time, step, level, latitude and longitude, decoded coordinates and
attributes. Its low-level API needs no xarray. A file whose messages do not form one
hypercube (surface fields next to pressure levels, accumulations next to instantaneous
values) is split as cfgrib suggests, and each part becomes a group, as in a NetCDF-4 file.

cfgrib would write an index file (.idx) next to the GRIB file; ncgaze never writes into
data folders, so the index is kept in ncgaze's cache instead (see INDEX_DAYS).
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import os
import time

import numpy as np

from . import NcGazeError, cache_dir
from .zarrstore import ZarrDimension

EXTENSIONS = (".grib", ".grb", ".grib1", ".grib2", ".grb1", ".grb2", ".gb2", ".gr2")
# Indexing reads every message's header: about a second per thousand messages, a minute or
# more for a month of ERA5 levels. The index is kept between runs, and dropped after this
# many days unused.
INDEX_DAYS = 30


def is_grib(path: str) -> bool:
    """A local file named like GRIB, or one that starts with the GRIB magic bytes."""
    if "://" in path or not os.path.isfile(path):
        return False
    if path.lower().endswith(EXTENSIONS):
        return True
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GRIB"
    except OSError:
        return False


def open_grib(path: str) -> GribDataset:
    try:
        from cfgrib import dataset as cfdataset
        from cfgrib import messages
    except ImportError as e:  # the binary ecCodes library missing or unloadable
        raise NcGazeError(f"reading GRIB needs ecCodes, which could not be loaded: {e}") from None
    logging.getLogger("cfgrib").setLevel(logging.ERROR)  # one warning per odd message is noise
    stream = messages.FileStream(path, errors="warn")
    try:
        index = cfdataset.open_fileindex(stream, indexpath=_index_path(path))
    except Exception as e:
        raise NcGazeError(f"cannot read {path} as GRIB: {type(e).__name__}: {e}") from None
    parts = _build(cfdataset, index, {})
    if not parts:
        raise NcGazeError(f"no readable GRIB messages in {path}")
    return GribDataset(path, parts)


def _index_path(path: str) -> str:
    """Where cfgrib keeps the file's index ({short_hash} is cfgrib's, for the keys indexed), or
    "" to keep none. The name has the file's path, size and time in it: cfgrib would only
    ever ignore an index older than its file, not replace it."""
    folder = cache_dir("grib")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        info = os.stat(path)
    except OSError:
        return ""
    if not os.access(folder, os.W_OK):
        return ""
    key = f"{os.path.abspath(path)}\0{info.st_size}\0{info.st_mtime_ns}"
    stem = hashlib.sha256(key.encode()).hexdigest()[:20]
    now, old = time.time(), time.time() - INDEX_DAYS * 86400
    for entry in os.scandir(folder):  # forget the indexes of files not opened for a while
        with contextlib.suppress(OSError):
            if entry.name.startswith(stem):
                os.utime(entry.path, (now, now))  # still newer than the file, for cfgrib
            elif entry.stat().st_mtime < old:
                os.remove(entry.path)
    return str(folder / f"{stem}.{{short_hash}}.idx")


# Where to split a part that will not form one dataset, when cfgrib gives no hint: by level
# type, then level (2 m and 10 m fields side by side), then parameter.
SPLIT_KEYS = ("typeOfLevel", "level:float", "paramId")


def _build(cfdataset, index, keys: dict) -> list:
    """[(keys that select this part, cfgrib Dataset)], split until every part builds.

    errors="raise": by default cfgrib leaves out a variable that does not fit the others
    and only logs it, and an inspector must not lose data quietly.
    """
    try:
        return [(keys, cfdataset.open_from_index(index, errors="raise"))]
    except cfdataset.DatasetBuildError as e:
        hint = e.args[2] if len(e.args) > 2 else None
        if isinstance(hint, list) and hint and all(isinstance(h, dict) for h in hint):
            splits = hint
        else:
            key = next((k for k in SPLIT_KEYS if len(index[k]) > 1), None)
            if key is None:
                raise NcGazeError(f"cannot arrange these GRIB messages as arrays: {e}") from None
            splits = [{key: v} for v in sorted(index[key])]
        out = []
        for split in splits:
            sub = {k: v for k, v in split.items() if k not in keys}
            out.extend(_build(cfdataset, index.subindex(sub), {**keys, **sub}))
        return out


def _group_name(keys: dict, ds) -> str:
    def text(value) -> str:
        return f"{value:g}" if isinstance(value, float) else str(value)

    names = [text(v) for k, v in keys.items() if k != "paramId"]
    if "paramId" in keys:  # name a part split by parameter after its data variables
        names += [n for n, v in ds.variables.items() if hasattr(v.data, "index")]
    return "_".join(names) or "data"


class GribGroup:
    read_limit = None

    def __init__(self, name: str, parent: GribGroup | None, path: str, ds=None, common=None):
        self.name, self.parent, self.path = name, parent, path
        self.variables: dict[str, GribVariable] = {}
        self.dimensions: dict[str, ZarrDimension] = {}
        self.groups: dict[str, GribGroup] = {}
        self._attrs: dict = {}
        if ds is not None:
            self._attrs = {k: v for k, v in ds.attributes.items() if k not in (common or {})}
            # Coordinate variables first, then data variables, each in cfgrib's order.
            for name_, var in ds.variables.items():
                self.variables[name_] = GribVariable(var, name_, self)
            for dim, size in ds.dimensions.items():
                self.dimensions[dim] = ZarrDimension(dim, int(size))

    def ncattrs(self) -> list[str]:
        return list(self._attrs)

    def getncattr(self, name: str):
        return self._attrs[name]

    def __getitem__(self, name: str) -> GribVariable:
        return self.variables[name]


class GribDataset(GribGroup):
    def __init__(self, source: str, parts: list):
        first = parts[0][1]
        edition = first.attributes.get("GRIB_edition")
        self.data_model = f"GRIB{edition}" if edition else "GRIB"
        self.disk_format = "GRIB"
        if len(parts) == 1:
            super().__init__("/", None, "/", first)
            return
        # Attributes every part shares (centre, edition, conventions) belong to the file.
        common = {
            k: v
            for k, v in first.attributes.items()
            if all(ds.attributes.get(k) == v for _, ds in parts[1:])
        }
        super().__init__("/", None, "/")
        self._attrs = common
        for keys, ds in parts:
            name = base = _group_name(keys, ds)
            n = 2
            while name in self.groups:  # two parts that cfgrib told apart by an unnamed key
                name, n = f"{base}_{n}", n + 1
            self.groups[name] = GribGroup(name, self, f"/{name}", ds, common)

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def _wmo_names(var) -> dict:
    """Name and units from the WMO tables for a parameter ecCodes calls "unknown", such as
    the precipitation of Canadian ensembles."""
    if var.attributes.get("long_name") != "unknown" or not hasattr(var.data, "index"):
        return {}
    try:
        message = var.data.index.first()
        found = {"long_name": message["parameterName"], "units": message["parameterUnits"]}
    except Exception:
        return {}
    return {k: v for k, v in found.items() if isinstance(v, str) and v.lower() != "unknown"}


class GribVariable:
    def __init__(self, var, name: str, group: GribGroup):
        self._var, self.name, self._group = var, name, group
        self.dimensions = tuple(var.dimensions)
        data = var.data
        self._lazy = hasattr(data, "index")  # an OnDiskArray: decoded message by message
        self.shape = tuple(int(n) for n in data.shape)
        self.ndim = len(self.shape)
        self.dtype = np.dtype(data.dtype)
        self._geo_ndim = getattr(data, "geo_ndim", 0)
        self._attrs = {**var.attributes, **_wmo_names(var)}

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def group(self) -> GribGroup:
        return self._group

    def ncattrs(self) -> list[str]:
        return list(self._attrs)

    def getncattr(self, name: str):
        return self._attrs[name]

    def chunking(self):
        """One GRIB message holds one field, the last one or two dimensions."""
        if not self._lazy:
            return "contiguous"
        return [1] * (self.ndim - self._geo_ndim) + list(self.shape[self.ndim - self._geo_ndim :])

    def filters(self) -> dict:
        packing = self._attrs.get("GRIB_packingType")
        return {str(packing): True} if packing else {}

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        if any(k is Ellipsis for k in key):
            i = next(i for i, k in enumerate(key) if k is Ellipsis)
            key = key[:i] + (slice(None),) * (self.ndim - len(key) + 1) + key[i + 1 :]
        key = key + (slice(None),) * (self.ndim - len(key))
        if not self._lazy:
            return np.asarray(self._var.data)[key] if self.ndim else np.asarray(self._var.data)
        # cfgrib's arrays take ints and slices; turn lists into a read then a pick.
        plain = tuple(slice(None) if isinstance(k, (list, np.ndarray)) else k for k in key)
        a = np.asarray(self._var.data[plain])
        picks = [k for k in key if not isinstance(k, int)]
        for axis, k in enumerate(picks):
            if isinstance(k, (list, np.ndarray)):
                a = np.take(a, k, axis=axis)
        return a
