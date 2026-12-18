"""ncgaze: summarize and visualize NetCDF files in the terminal."""

__version__ = "0.5.0"


import os
from pathlib import Path


class NcGazeError(Exception):
    """A user-facing error: bad selection, unknown variable, and so on."""


def cache_dir(name: str) -> Path:
    """A folder in ncgaze's cache (~/.cache/ncgaze/NAME): ncgaze never writes beside the data."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ncgaze" / name
