"""ncgaze: summarize and visualize NetCDF files in the terminal."""

__version__ = "0.4.0"


class NcGazeError(Exception):
    """A user-facing error: bad selection, unknown variable, and so on."""
