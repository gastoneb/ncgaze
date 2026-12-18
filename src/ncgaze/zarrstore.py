"""Read Zarr stores through the same small API ncgaze uses from netCDF4.

ZarrDataset / ZarrGroup / ZarrVariable mimic the parts of netCDF4.Dataset / Group /
Variable that the rest of the code touches (variables, dimensions, groups, attributes,
masked-and-scaled reads), so describe, stats, plots and the agent work unchanged.

Dimension names follow xarray's conventions: the `_ARRAY_DIMENSIONS` attribute (Zarr v2)
or `dimension_names` metadata (Zarr v3). Masking and unpacking follow netCDF4-python:
_FillValue, missing_value and valid_* are masked, then scale_factor/add_offset applied.
"""

from __future__ import annotations

import base64
import contextlib
import importlib
import json
import math
import os
import re
import sys

import numpy as np

from . import NcGazeError
from .coords import chunks_touched

ZARR_MARKERS = (".zgroup", ".zarray", ".zmetadata", "zarr.json")
INTERNAL_ATTRS = {
    "_ARRAY_DIMENSIONS",
    "_FillValue",
    "_NCZARR_ATTR",
    "_nczarr_array",
    "_nczarr_group",
    "_nczarr_superblock",
}


# Remote stores are read anonymously; a read that would fetch more than this many bytes
# (uncompressed, whole chunks) is refused, so a time series through a store chunked by time
# step cannot quietly download terabytes.
REMOTE_READ_LIMIT = 500_000_000
# A read at one index of a dimension chunked many indices deep (one time step from a store
# chunked for time series) decodes the whole depth of its chunks. When the same region is
# read again at another index (stepping through an interactive map), as much of that depth
# as fits in this many bytes is read and kept, so the steps after read nothing.
CACHE_BYTES = 256_000_000
# (id of the array, region, the depths read) -> (the array, raw values), oldest first; one
# for all variables. Each entry holds its array, so no other array can take its id meanwhile.
_CACHE: dict = {}


def is_url(path: str) -> bool:
    return re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*://", str(path)) is not None


def is_zarr(path: str) -> bool:
    if is_url(path):
        # Object stores (s3://, gs://) hold only Zarr for ncgaze. Over http(s) the path must
        # say .zarr; anything else (THREDDS dodsC, dap4://) goes to netCDF4 as OPeNDAP.
        scheme, _, rest = path.partition("://")
        netcdf = scheme.lower() in ("http", "https", "dap2", "dap4", "file")
        return not netcdf or ".zarr" in rest.split("?")[0].lower()
    p = path.rstrip("/" + os.sep)
    if p.endswith(".zarr"):
        return True
    return os.path.isdir(p) and any(os.path.exists(os.path.join(p, m)) for m in ZARR_MARKERS)


METADATA = ("zarr.json", ".zmetadata", ".zgroup", ".zarray", ".zattrs")


def modified(path: str) -> float:
    """When a local file or Zarr store last changed. Appending to a store rewrites the
    metadata in its folders and may leave the store's own folder as it was, so the metadata of
    every group and array counts. Chunks are never listed: a store can have millions."""
    latest = os.path.getmtime(path)
    if not os.path.isdir(path):
        return latest
    todo = [path]
    while todo:
        folder = todo.pop()
        for name in METADATA:
            with contextlib.suppress(OSError):
                latest = max(latest, os.path.getmtime(os.path.join(folder, name)))
        if _is_group(folder):
            with contextlib.suppress(OSError), os.scandir(folder) as entries:
                todo += [e.path for e in entries if e.is_dir(follow_symlinks=False)]
    return latest


def _is_group(folder: str) -> bool:
    if os.path.exists(os.path.join(folder, ".zgroup")):
        return True
    try:
        with open(os.path.join(folder, "zarr.json"), "rb") as f:
            return json.load(f).get("node_type") == "group"
    except (OSError, ValueError, AttributeError):
        return False


def open_zarr(path: str) -> ZarrDataset:
    if is_url(path):
        return _open_remote(path)
    try:
        import zarr
    except ImportError:
        raise NcGazeError(
            "reading Zarr stores needs the zarr extra: pip install 'ncgaze[zarr]', "
            "or run: uvx --from 'ncgaze[zarr]' ncgaze STORE"
        ) from None
    if not os.path.exists(path.rstrip("/" + os.sep)):
        raise FileNotFoundError(2, "No such file or directory", path)
    # A store in many small chunks reads ~30% faster with more files read at once.
    with contextlib.suppress(AttributeError):  # zarr 2 has no config
        zarr.config.set({"async.concurrency": 64})
    try:
        node = zarr.open(path.rstrip("/" + os.sep), mode="r")
    except Exception as e:
        raise NcGazeError(f"cannot open Zarr store {path}: {e}") from None
    return ZarrDataset(path, node)


def _open_remote(url: str) -> ZarrDataset:
    """Open s3://, gs:// or http(s):// read-only and anonymously, with zarr-python 3 and fsspec."""
    scheme, _, rest = url.partition("://")
    scheme = scheme.lower()
    if scheme in ("gs", "gcs"):
        # Public buckets are served over HTTPS too: no gcsfs and Google auth stack needed.
        # Without listing, this needs consolidated metadata, which public stores have.
        scheme, target = "https", f"https://storage.googleapis.com/{rest}"
    else:
        target = url
    try:
        import zarr

        big = int(zarr.__version__.split(".")[0]) >= 3
        importlib.import_module("fsspec")
        importlib.import_module("s3fs" if scheme == "s3" else "aiohttp")
    except ImportError:
        big = False
    if not big:
        if sys.version_info < (3, 11):
            raise NcGazeError(
                "remote Zarr stores need zarr-python 3, which needs Python 3.11 or newer"
            )
        raise NcGazeError(
            "reading remote Zarr stores needs the remote extra: pip install 'ncgaze[remote]', "
            "or run: uvx --from 'ncgaze[remote]' ncgaze URL"
        )
    # Each chunk is one request, so latency dominates: fetch many at once. A coordinate
    # stored in thousands of tiny chunks (MUR SST's time) reads ~6x faster this way.
    zarr.config.set({"async.concurrency": 64})
    options = (
        {"anon": True, "config_kwargs": {"max_pool_connections": 64}} if scheme == "s3" else {}
    )
    try:
        node = zarr.open(target.rstrip("/"), mode="r", storage_options=options)
    except FileNotFoundError:
        raise NcGazeError(f"no Zarr store at {url}") from None
    except Exception as e:
        raise NcGazeError(f"cannot open Zarr store {url}: {type(e).__name__}: {e}") from None
    return ZarrDataset(url, node, read_limit=REMOTE_READ_LIMIT)


class ZarrDimension:
    def __init__(self, name: str, size: int):
        self.name, self.size = name, size

    def __len__(self) -> int:
        return self.size

    def isunlimited(self) -> bool:
        return False


def _zarr_format(node) -> int:
    return int(getattr(getattr(node, "metadata", None), "zarr_format", 2) or 2)


class ZarrGroup:
    read_limit: int | None = None  # bytes one read may fetch; None for local stores

    def __init__(self, node, name: str, parent: ZarrGroup | None, path: str):
        self._node, self.name, self.parent, self.path = node, name, parent, path
        if parent is not None:
            self.read_limit = parent.read_limit
        self.variables: dict[str, ZarrVariable] = {}
        self.dimensions: dict[str, ZarrDimension] = {}
        self.groups: dict[str, ZarrGroup] = {}
        self._attrs = {k: v for k, v in dict(node.attrs).items() if k not in INTERNAL_ATTRS}
        arrays = sorted(node.arrays(), key=lambda kv: kv[0])
        for array_name, array in arrays:
            self._add(ZarrVariable(array, array_name, self))
        for group_name, sub in sorted(node.groups(), key=lambda kv: kv[0]):
            child = f"/{group_name}" if path == "/" else f"{path}/{group_name}"
            self.groups[group_name] = ZarrGroup(sub, group_name, self, child)

    def _add(self, var: ZarrVariable) -> None:
        self.variables[var.name] = var
        for dim, size in zip(var.dimensions, var.shape, strict=True):
            if dim not in self.dimensions and self._inherited(dim) is None:
                self.dimensions[dim] = ZarrDimension(dim, int(size))
        # Coordinate variables first, in the order their dimensions appear.
        self.dimensions = dict(
            sorted(self.dimensions.items(), key=lambda kv: kv[0] not in self.variables)
        )

    def _inherited(self, dim: str):
        g = self.parent
        while g is not None:
            if dim in g.dimensions:
                return g.dimensions[dim]
            g = g.parent
        return None

    def ncattrs(self) -> list[str]:
        return list(self._attrs)

    def getncattr(self, name: str):
        return self._attrs[name]

    def __getitem__(self, name: str) -> ZarrVariable:
        return self.variables[name]


class ZarrDataset(ZarrGroup):
    def __init__(self, source: str, node, read_limit: int | None = None):
        import zarr

        self.read_limit = read_limit
        self.data_model = f"ZARR v{_zarr_format(node)}"
        self.disk_format = "ZARR"
        if isinstance(node, zarr.Array):  # a store holding a single array
            self._node, self.name, self.parent, self.path = node, "/", None, "/"
            self.variables, self.dimensions, self.groups, self._attrs = {}, {}, {}, {}
            self._add(
                ZarrVariable(
                    node,
                    os.path.basename(source.rstrip("/" + os.sep)).removesuffix(".zarr") or "data",
                    self,
                )
            )
        else:
            super().__init__(node, "/", None, "/")

    def close(self) -> None:
        """Let go of this store's layers in the cache: a long-running MCP server opens many."""
        arrays, todo = set(), [self]
        while todo:
            g = todo.pop()
            arrays.update(id(v._array) for v in g.variables.values())
            todo += g.groups.values()
        for key in [k for k in _CACHE if k[0] in arrays]:
            del _CACHE[key]

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


def _decode_fill(value, dtype: np.dtype):
    """xarray stores float _FillValue in Zarr v3 attributes as base64 of the raw bytes."""
    if isinstance(value, str) and dtype.kind in "fc":
        try:
            raw = base64.b64decode(value, validate=True)
            return np.frombuffer(raw, dtype=f"<f{len(raw)}")[0].item()
        except (ValueError, TypeError):
            return value
    return value


class ZarrVariable:
    def __init__(self, array, name: str, group: ZarrGroup):
        self._array, self.name, self._group = array, name, group
        attrs = dict(array.attrs)
        dims = attrs.get("_ARRAY_DIMENSIONS") or getattr(
            getattr(array, "metadata", None), "dimension_names", None
        )
        xarray_style = dims is not None
        dims = list(dims or [None] * array.ndim)
        self.dimensions = tuple(d if d else f"{name}_dim_{i}" for i, d in enumerate(dims))
        self.shape = tuple(int(n) for n in array.shape)
        self.ndim = len(self.shape)
        self.dtype = array.dtype
        if self.dtype.kind in "UOT":
            self.dtype = str  # like netCDF4's variable-length strings

        fill = _decode_fill(attrs["_FillValue"], array.dtype) if "_FillValue" in attrs else None
        if fill is None and xarray_style and _zarr_format(array) == 2:
            fill = array.fill_value  # xarray treats Zarr v2 fill_value as _FillValue
        self._fill = fill if self.is_numeric else None
        self._attrs = {k: v for k, v in attrs.items() if k not in INTERNAL_ATTRS}
        self._region = None  # the region last read, to tell stepping through layers
        if self._fill is not None:
            self._attrs = {"_FillValue": _py(self._fill), **self._attrs}

    @property
    def is_numeric(self) -> bool:
        return isinstance(self.dtype, np.dtype) and self.dtype.kind in "biuf"

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def group(self) -> ZarrGroup:
        return self._group

    def ncattrs(self) -> list[str]:
        return list(self._attrs)

    def getncattr(self, name: str):
        return self._attrs[name]

    def chunking(self):
        chunks = getattr(self._array, "chunks", None)
        return [int(c) for c in chunks] if chunks else "contiguous"

    def filters(self) -> dict:
        codecs = []
        has_plural = hasattr(type(self._array), "compressors")  # zarr 3; `compressor` is zarr 2
        for attr in ("filters", "compressors" if has_plural else "compressor"):
            value = getattr(self._array, attr, None)
            if value is None:
                continue
            codecs.extend(value if isinstance(value, (list, tuple)) else [value])
        names = {}
        for c in codecs:
            name = (
                getattr(c, "codec_name", None)
                or getattr(c, "codec_id", None)
                or type(c).__name__.lower().removesuffix("codec")
            )
            names[str(name).split(".")[-1]] = True
        return names

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        fancy = any(isinstance(k, (list, np.ndarray)) for k in key)
        limit = self._group.read_limit
        if limit is not None and self.ndim:
            self._check_read(key, limit)
        raw = np.asarray(self._array.oindex[key]) if fancy else self._read(key)
        if not self.is_numeric:
            return raw
        return mask_and_scale(raw, self._attrs, self._fill)

    def _read(self, key: tuple):
        """self._array[key], through the cache of chunk depths (see CACHE_BYTES)."""
        chunks = self.chunking()
        if chunks == "contiguous" or any(k is Ellipsis for k in key) or len(key) != self.ndim:
            return np.asarray(self._array[key])
        deep = [
            i for i, (k, c) in enumerate(zip(key, chunks, strict=True))
            if not isinstance(k, slice) and c > 1
        ]  # fmt: skip
        # The region read, apart from the indices along deep dimensions: the same while
        # stepping through those, and different after a pan or zoom.
        region = tuple(
            k.indices(n) if isinstance(k, slice) else None if i in deep else int(k) % n
            for i, (k, n) in enumerate(zip(key, self.shape, strict=True))
        )
        size = math.prod(len(range(*r)) for r in region if isinstance(r, tuple))
        if not deep or not size:
            return np.asarray(self._array[key])
        at = {i: int(key[i]) % self.shape[i] for i in deep}
        for (array, reg, spans), (_, raw) in reversed(_CACHE.items()):
            if array != id(self._array) or reg != region:
                continue
            los = {i: lo for i, lo, hi in spans if lo <= at[i] < hi}
            if len(los) == len(at):
                inner = [
                    slice(None) if isinstance(r, tuple) else at[i] - los[i]
                    for i, r in enumerate(region) if isinstance(r, tuple) or i in at
                ]  # fmt: skip
                return np.array(raw[tuple(inner)])  # a copy: what is kept stays as it is
        stepping, self._region = region == self._region, region
        budget = CACHE_BYTES // max(1, np.dtype(self._array.dtype).itemsize)
        if not stepping or size * 2 > budget:
            return np.asarray(self._array[key])
        wide, spans = list(key), []
        for i in deep:  # as deep as the chunks go, within the budget
            c, n, k = chunks[i], self.shape[i], at[i]
            first, last = k // c * c, min(n, (k // c + 1) * c)
            depth = min(last - first, budget // size)
            lo = min(max(first, k - depth // 2), last - depth)
            wide[i] = slice(lo, lo + depth)
            spans.append((i, lo, lo + depth))
            size *= depth
        _CACHE[id(self._array), region, tuple(spans)] = (
            self._array,
            np.asarray(self._array[tuple(wide)]),
        )
        while sum(a.nbytes for _, a in _CACHE.values()) > CACHE_BYTES and len(_CACHE) > 1:
            del _CACHE[next(iter(_CACHE))]
        return self._read(key)

    def _check_read(self, key: tuple, limit: int) -> None:
        """Refuse a read whose chunks add up to more than `limit` bytes."""
        chunks = self.chunking()
        if chunks == "contiguous":
            chunks = list(self.shape)
        i = next((i for i, k in enumerate(key) if k is Ellipsis), None)  # `in` trips on arrays
        if i is not None:
            key = key[:i] + (slice(None),) * (self.ndim - len(key) + 1) + key[i + 1 :]
        key = key + (slice(None),) * (self.ndim - len(key))
        touched = chunks_touched(self.shape, chunks, key)
        nbytes = touched * math.prod(chunks) * np.dtype(self._array.dtype).itemsize
        if nbytes > limit:
            raise NcGazeError(
                f"reading this from {self.name!r} would fetch {touched:,} chunks "
                f"({nbytes / 1e9:,.1f} GB uncompressed) from a remote store, more than the "
                f"{limit / 1e9:g} GB limit; select a smaller region, or work on a local copy"
            )


def _py(value):
    return value.item() if isinstance(value, np.generic) else value


def mask_and_scale(raw: np.ndarray, attrs: dict, fill) -> np.ma.MaskedArray:
    """netCDF4-python's default behaviour: mask fill/missing/out-of-range, then unpack."""
    mask = np.zeros(raw.shape, dtype=bool)
    candidates = [] if fill is None else [fill]
    missing = attrs.get("missing_value")
    if missing is not None:
        candidates += list(np.atleast_1d(missing))
    with np.errstate(invalid="ignore", over="ignore"):
        for value in candidates:
            if isinstance(value, float) and math.isnan(value):
                if raw.dtype.kind == "f":
                    mask |= np.isnan(raw)
                continue
            with contextlib.suppress(OverflowError, ValueError, TypeError):
                mask |= raw == np.asarray(value).astype(raw.dtype)
        vrange = attrs.get("valid_range")
        vmin = vrange[0] if vrange is not None and len(vrange) == 2 else attrs.get("valid_min")
        vmax = vrange[1] if vrange is not None and len(vrange) == 2 else attrs.get("valid_max")
        if vmin is not None:
            mask |= raw < vmin
        if vmax is not None:
            mask |= raw > vmax
    data = np.ma.masked_array(raw, mask=mask)
    scale, offset = attrs.get("scale_factor"), attrs.get("add_offset")
    if scale is not None or offset is not None:
        data = data * (1 if scale is None else scale) + (0 if offset is None else offset)
    return data


def open_dataset(path: str):
    """Open a NetCDF or HDF5 file (or OPeNDAP URL) with netCDF4, and a Zarr store or GRIB
    file with its adapter."""
    if is_zarr(path):
        return open_zarr(path)
    from .gribstore import is_grib, open_grib

    if is_grib(path):
        return open_grib(path)
    import netCDF4

    if not is_url(path):
        return netCDF4.Dataset(path, "r")
    # libnetcdf prints curl and DAP parser messages (sometimes a whole HTML error page) to
    # stderr; keep them out of the way and report the useful line in the error instead.
    with _captured_stderr() as captured:
        try:
            return netCDF4.Dataset(path, "r")
        except OSError as e:
            detail = next((ln for ln in captured() if "curl error:" in ln), None)
            reason = e.strerror or str(e)
            if detail:
                reason += f" ({detail.split('curl error:', 1)[1].strip()})"
            raise NcGazeError(
                f"cannot open {path} as OPeNDAP: {reason} "
                "(Zarr URLs start with s3:// or gs://, or contain .zarr)"
            ) from None


@contextlib.contextmanager
def _captured_stderr():
    """Redirect file descriptor 2 (where C libraries write) to a temporary file."""
    import tempfile

    try:
        sys.stderr.flush()
        saved = os.dup(2)
    except (OSError, ValueError):  # no real stderr, e.g. under some embedders
        yield list
        return
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 2)

        def lines() -> list[str]:
            tmp.seek(0)
            return tmp.read().decode(errors="replace").splitlines()

        try:
            yield lines
        finally:
            os.dup2(saved, 2)
            os.close(saved)
