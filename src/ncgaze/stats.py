"""Memory-bounded summary statistics for netCDF variables."""

from __future__ import annotations

import itertools
import math

import numpy as np

from .coords import as_float, is_numeric
from .selection import dap_get, dap_slab

BLOCK = 1 << 22  # elements read per block (~32 MB as float64)
PROGRESS: list = []  # callables given (variable, values read, values in all) after each block


def blocks(shape, limit: int = BLOCK, chunks=None):
    """Yield index tuples that tile an array of `shape` in blocks of about `limit` elements.

    Blocks are made of whole chunks, so each chunk is read once: a block cut across chunks
    would decode them again for every block, and a store chunked for time series would be
    read once per few time steps. A chunk larger than `limit` is a block of its own.
    """
    shape = tuple(int(n) for n in shape)
    if not shape:
        yield ()
        return
    if math.prod(shape) == 0:
        return
    if chunks is None or isinstance(chunks, str):  # contiguous
        chunks = [1] * len(shape)
    block = [min(int(c), n) for c, n in zip(chunks, shape, strict=True)]
    for i in reversed(range(len(shape))):  # grow from the innermost axis out, whole chunks
        others = math.prod(block) // block[i]
        fit = max(1, limit // others) // block[i] * block[i]
        block[i] = min(shape[i], max(block[i], fit))
        if block[i] < shape[i]:
            break
    starts = itertools.product(*(range(0, n, b) for n, b in zip(shape, block, strict=True)))
    for start in starts:
        yield tuple(slice(a, a + b) for a, b in zip(start, block, strict=True))


def _chunks(var):
    try:
        return var.chunking()
    except (AttributeError, RuntimeError):
        return None


def compute_stats(var, limit: int = BLOCK) -> dict | None:
    """Count, missing, min, max, mean and std of a variable, read block by block."""
    if not is_numeric(var):
        return None
    limit = min(limit, dap_slab(var) or limit)  # small requests for OPeNDAP, see selection.py
    total = missing = n = 0
    mean = m2 = 0.0
    vmin, vmax = math.inf, -math.inf
    size = math.prod(var.shape)
    for idx in blocks(var.shape, limit, _chunks(var)):
        a = as_float(dap_get(var, idx) if idx else var[...]).ravel()
        total += a.size
        for listener in PROGRESS:
            listener(var, total, size)
        ok = a[np.isfinite(a)]
        missing += a.size - ok.size
        if not ok.size:
            continue
        # Chan et al. parallel update of mean and sum of squared deviations.
        bn, bmean = ok.size, float(ok.mean())
        bm2 = float(((ok - bmean) ** 2).sum())
        delta, tot = bmean - mean, n + bn
        mean += delta * bn / tot
        m2 += bm2 + delta * delta * n * bn / tot
        n = tot
        vmin, vmax = min(vmin, float(ok.min())), max(vmax, float(ok.max()))
    if not n:
        return {
            "count": total,
            "valid": 0,
            "missing": missing,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
        }
    return {
        "count": total,
        "valid": n,
        "missing": missing,
        "min": vmin,
        "max": vmax,
        "mean": mean,
        "std": math.sqrt(m2 / n),
    }
