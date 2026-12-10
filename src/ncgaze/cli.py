"""Command-line entry point."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import warnings

import numpy as np
from rich.console import Console
from rich.text import Text

from . import NcGazeError, __version__
from .coords import is_numeric, json_safe
from .describe import (
    classify,
    describe_file,
    describe_variable,
    find_variable,
    get_group,
    walk,
)
from .plot import CMAPS
from .render import overview, variable
from .selection import LISTENERS, human_size, parse_assignments
from .stats import PROGRESS
from .view import PlotOptions, show
from .zarrstore import is_url, open_dataset

AUTO_STATS_LIMIT = 20_000_000  # elements; bigger variables need -s for full statistics
# Over the network every value has to be downloaded first (OPeNDAP sends them uncompressed),
# so automatic statistics stop much earlier and even -s refuses a huge read.
REMOTE_AUTO_STATS_LIMIT = 2_000_000
REMOTE_STATS_LIMIT = 100_000_000

EPILOG = """\
examples:
  ncgaze data.nc                        overview: dimensions, variables, attributes
  ncgaze data.nc -s                     ... with min/max/mean/missing for every variable
  ncgaze data.nc tas                    variable details + a map of the first time step
  ncgaze data.nc tas --isel time=-1     map of the last time step
  ncgaze data.nc tas --sel time=2001-07-01 --sel lev=850
  ncgaze data.nc tas --sel lat=45.4 --sel lon=-75.7 --plot line   time series at a point
  ncgaze data.nc tas --sel lat=40..60 --sel lon=-100..-60         zoom to a box
  ncgaze data.nc tas --plot hist        distribution of values
  ncgaze data.nc tas --isel time=0 --png tas.png    also save the plot as an image
  ncgaze data.nc flow --sel station="Cedar Creek" -P   by station name, plot only
  ncgaze data.nc --json | jq .          machine-readable summary
  ncgaze s3://bucket/store.zarr         remote Zarr: s3://, gs://, https:// (needs ncgaze[remote])
  ncgaze https://server/thredds/dodsC/path/file.nc tas    OPeNDAP
  ncgaze mcp                            tools for Claude Code, Copilot and other MCP clients
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ncgaze",
        description="Summarize and visualize NetCDF, GRIB, HDF5 and Zarr data in the terminal.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "file",
        help="NetCDF, GRIB or HDF5 file, Zarr store (a directory, or an s3://, gs:// or "
        "https:// URL), or OPeNDAP URL",
    )
    p.add_argument("variable", nargs="?", help="variable to inspect and plot (name or group/path)")
    p.add_argument("-g", "--group", help="group to summarize or look in (e.g. /forecast)")
    p.add_argument(
        "-s",
        "--stats",
        action="store_true",
        help="compute statistics for every variable (reads all data)",
    )
    p.add_argument("-a", "--all-attrs", action="store_true", help="show attribute values in full")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.add_argument("-V", "--version", action="version", version=f"ncgaze {__version__}")

    v = p.add_argument_group("plotting (with a variable)")
    v.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="explore the map full-screen: pan, zoom and step through time with the keyboard",
    )
    v.add_argument(
        "-P",
        "--plot-only",
        action="store_true",
        help="skip the variable details and show only the plot",
    )
    v.add_argument(
        "-p",
        "--plot",
        default="auto",
        choices=["auto", "map", "line", "spaghetti", "hist", "none"],
        help="what to draw (default: value / line / map by number of dimensions; ensemble "
        "members by one other dimension are drawn as spaghetti)",
    )
    v.add_argument(
        "--isel",
        action="append",
        metavar="DIM=INDEX",
        help="select by index: time=0, time=-1, lat=10:20, lon=::2 (repeatable)",
    )
    v.add_argument(
        "--sel",
        action="append",
        metavar="DIM=VALUE",
        help="select by coordinate value (nearest): lat=45.5, time=2001-07-01; "
        "ranges: lat=40..60, time=2001-01..2001-12 (repeatable)",
    )
    v.add_argument(
        "--cmap",
        default="auto",
        choices=["auto", *CMAPS],
        help="colour map (auto: rdbu for data around zero, otherwise viridis)",
    )
    v.add_argument("--vmin", type=float, help="lower end of the colour scale")
    v.add_argument("--vmax", type=float, help="upper end of the colour scale")
    v.add_argument(
        "--robust",
        action="store_true",
        help="scale colours to the 2nd–98th percentile, ignoring outliers",
    )
    v.add_argument(
        "--no-coast",
        dest="coast",
        action="store_false",
        help="no coastlines over maps of latitude and longitude",
    )
    v.add_argument("--bins", type=int, default=20, help="histogram bins (default 20)")
    v.add_argument("--width", type=int, help="plot width in characters (default: terminal)")
    v.add_argument("--height", type=int, help="plot height in rows (default: terminal)")
    v.add_argument(
        "--png",
        metavar="FILE",
        help="also save the plot as a PNG image (needs matplotlib: ncgaze[png])",
    )
    v.add_argument("--ascii", action="store_true", help="plain ASCII plots, no colour or Unicode")
    v.add_argument(
        "--color",
        default="auto",
        choices=["auto", "always", "never"],
        help="colour output (default: auto)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # netCDF4 warns on every read of an integer variable whose _FillValue or missing_value is
    # NaN (ERA-Interim files have these). It rightly ignores such values; the warnings are noise.
    warnings.filterwarnings("ignore", "WARNING: (_FillValue|missing_value) not used", UserWarning)
    warnings.filterwarnings("ignore", "invalid value encountered in cast", RuntimeWarning)
    if argv and argv[0] == "mcp" and not os.path.exists("mcp"):
        from .mcpserver import main as mcp_main

        return mcp_main(argv[1:])
    args = build_parser().parse_args(argv)
    console = Console(
        highlight=False,
        force_terminal=True if args.color == "always" else None,
        no_color=True if args.color == "never" else None,
    )
    err = Console(stderr=True, highlight=False)

    def note(text: str) -> None:
        err.print(Text("note: ", style="yellow") + Text(text))

    LISTENERS.append(note)
    try:
        return run(args, console)
    except BrokenPipeError:
        # The reader stopped early (`ncgaze f --json | head`): stop quietly, like other tools.
        # Point stdout at devnull so the final flush at exit doesn't raise again.
        with contextlib.suppress(OSError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except NcGazeError as e:
        err.print(Text("error: ", style="bold red") + Text(str(e)))
        return 2
    except (FileNotFoundError, PermissionError) as e:
        err.print(
            Text("error: ", style="bold red") + Text(f"{e.strerror}: {args.file}"), soft_wrap=True
        )
        return 2
    except OSError as e:
        err.print(
            Text("error: ", style="bold red") + Text(f"cannot open {args.file}: {e}"),
            soft_wrap=True,
        )
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        LISTENERS.remove(note)


def _plot_options(args: argparse.Namespace) -> PlotOptions:
    return PlotOptions(
        mode=args.plot,
        isel=parse_assignments(args.isel),
        sel=parse_assignments(args.sel),
        cmap=args.cmap,
        vmin=args.vmin,
        vmax=args.vmax,
        robust=args.robust,
        coast=args.coast,
        ascii=args.ascii,
        width=args.width,
        height=args.height,
        bins=args.bins,
    )


def run(args: argparse.Namespace, console: Console) -> int:
    if args.interactive and (args.variable is None or args.json or args.png):
        raise NcGazeError("--interactive needs a variable, and works without --json and --png")
    if args.png and args.variable is None:
        raise NcGazeError("--png needs a variable to plot")
    if args.png and not args.png.lower().endswith(".png"):
        raise NcGazeError("--png needs a file name ending in .png")
    remote = is_url(args.file)
    with open_dataset(args.file) as ds:
        if args.variable is None:
            group = get_group(ds, args.group)
            if args.stats and remote:
                n = sum(
                    v.size
                    for g in walk(group)
                    for name, v in g.variables.items()
                    if classify(g)[name] != "coord" and is_numeric(v)
                )
                if n > REMOTE_STATS_LIMIT:
                    raise NcGazeError(
                        f"-s would download {n:,} values from {args.file}, more than the "
                        f"{REMOTE_STATS_LIMIT:,} allowed for remote data; leave out -s, or "
                        "compute statistics on a local copy"
                    )
            with _progress(console, "computing statistics…", args.stats, not args.json):
                info = describe_file(args.file, ds, group, stats=args.stats)
            if args.json:
                _dump(info)
            else:
                overview(console, info, args.all_attrs)
            return 0

        group, var = find_variable(ds, args.group, args.variable)
        if args.interactive:
            from .interactive import run as interact

            interact(console, group, var, _plot_options(args))
            return 0
        kind = classify(group)[var.name]
        n = int(np.prod(var.shape, dtype=np.int64))
        auto = REMOTE_AUTO_STATS_LIMIT if remote else AUTO_STATS_LIMIT
        want_stats = args.stats or (n <= auto and not args.plot_only)
        note = None if want_stats else f"skipped for {n:,} values; use -s to compute"
        if want_stats and remote and n > REMOTE_STATS_LIMIT:
            want_stats = False
            note = f"skipped: {n:,} values is too many to download from a remote store"
        with _progress(console, "reading…", True, not args.json):
            info = describe_variable(var, kind, stats=want_stats, coords=True)
        if args.json:
            _dump(info)
            return 0
        if not args.plot_only:
            variable(console, info, note)
        opts = _plot_options(args)
        plan = show(console, group, var, opts)
        if args.png:
            from .figure import render

            png, _ = render(group, var, opts, plan)
            with open(args.png, "wb") as f:
                f.write(png)
            console.print(
                Text(f"saved {args.png}", style="dim"), soft_wrap=True
            )  # keep paths whole
        return 0


BIG_STATS_BYTES = 1_000_000_000  # without a terminal, say when statistics read this much


@contextlib.contextmanager
def _progress(console: Console, message: str, wanted: bool, spinner: bool):
    """Progress while statistics are computed: a spinner with the variable and how far it
    has got in an interactive terminal; otherwise a line on stderr for each big variable,
    so a long silent wait doesn't look like a hang."""
    if not wanted:
        yield
        return
    tty = spinner and sys.stdout.isatty()  # no spinner mixed into JSON
    status = console.status(message, spinner="dots") if tty else None
    err = Console(stderr=True, highlight=False)
    told: set = set()

    def update(var, done: int, total: int) -> None:
        nbytes = total * getattr(var.dtype, "itemsize", 8)
        if status is not None:
            share = f"{done / total:.0%} of {human_size(nbytes)}"
            status.update(f"statistics for {var.name}: {share}")
        elif nbytes >= BIG_STATS_BYTES and var.name not in told:
            told.add(var.name)
            err.print(
                Text("note: ", style="yellow")
                + Text(f"computing statistics for {var.name} reads {human_size(nbytes)}…")
            )

    PROGRESS.append(update)
    try:
        if status is None:
            yield
        else:
            with status:
                yield
    finally:
        PROGRESS.remove(update)


def _dump(obj) -> None:
    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    json.dump(json_safe(obj), sys.stdout, indent=2, default=default, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    sys.exit(main())
