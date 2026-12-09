"""Memory-bounded summary statistics for netCDF variables."""

from __future__ import annotations

import itertools
import math

import numpy as np

from .coords import as_float, is_numeric
from .selection import dap_get, dap_slab

BLOCK = 1 << 22  # elements read per block (~32 MB as float64)
PROGRESS: list = []  # callables given (variable, values read, values in all) after each block


def blocks(shape, limit: int = BLOCK):
    """Yield index tuples that tile an array of `shape` in blocks of at most ~`limit` elements."""
    shape = tuple(int(n) for n in shape)
    if not shape:
        yield ()
        return
    if math.prod(shape) == 0:
        return
    # Find the outermost axis from which everything inward fits in one block.
    axis, inner = len(shape), 1
    while axis > 0 and inner * shape[axis - 1] <= limit:
        axis -= 1
        inner *= shape[axis]
    rest = (slice(None),) * (len(shape) - axis)
    if axis == 0:
        yield rest
        return
    split = axis - 1  # this axis is cut into chunks; axes before it are iterated one by one
    step = max(1, limit // inner)
    for outer in itertools.product(*(range(n) for n in shape[:split])):
        for start in range(0, shape[split], step):
            yield (*outer, slice(start, start + step), *rest)


def compute_stats(var, limit: int = BLOCK) -> dict | None:
    """Count, missing, min, max, mean and std of a variable, read block by block."""
    if not is_numeric(var):
        return None
    limit = min(limit, dap_slab(var) or limit)  # small requests for OPeNDAP, see selection.py
    total = missing = n = 0
    mean = m2 = 0.0
    vmin, vmax = math.inf, -math.inf
    size = math.prod(var.shape)
    for idx in blocks(var.shape, limit):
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
