"""ncgaze as an MCP server, for Claude Code, Copilot and any other MCP client.

    ncgaze mcp        # speaks MCP over stdio; e.g. `claude mcp add ncgaze -- ncgaze mcp`

The client's model plans and ncgaze computes: the tools are those of `tools.Toolbox`, each with
a `path` argument added so one server can answer about any file. `plot` returns a PNG the model
can see. Opened files are kept for reuse and reopened when they change on disk; remote
datasets are reopened after a few minutes.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import os
import sys
import threading
import time
from collections import OrderedDict

from . import NcGazeError, __version__
from .tools import TOOLS as BASE_TOOLS
from .tools import Result, Toolbox
from .zarrstore import is_url, modified, open_dataset

INSTRUCTIONS = """\
ncgaze reads NetCDF, GRIB and HDF5 files, Zarr stores (local or s3://, gs://, https://) and
OPeNDAP URLs (read-only), computes exact numbers from them and draws plots you can look at.
GRIB files that mix kinds of levels are split into groups (variable paths like
"isobaricInhPa/t"); plain HDF5 files have numbered dimensions (phony_dim_0, ...).
Call `overview` first to learn a file's dimensions, coordinate ranges and variables. Take every
number you report from a tool result instead of estimating, and give units. If the file cannot
answer a question, say so.
Means and standard deviations from `stats` and `reduce` are area-weighted when they average
over latitude: by the cell areas the file names in `cell_measures`, else by cos(latitude).
Each result's `weighting` field says which; mention it when you report the number. Sums,
minima, maxima, medians and counts are never weighted. weights="none" gives plain averages.
Selections use coordinate values: sel="lat=40..60, time=2001-01..2001-06" (a single value
picks the nearest point; names work for labelled dimensions: sel="station=Cedar Creek").
Use isel for integer indices: isel="time=-1"."""

PATH = {
    "type": "string",
    "description": "Path to a NetCDF, GRIB or HDF5 file or a local Zarr store directory, or "
    "the URL of a "
    "remote Zarr store (s3://, gs://, https://) or an OPeNDAP dataset. Relative paths are "
    "resolved against the server's working directory.",
}

TOOLS = [
    {
        **t,
        "input_schema": {
            **t["input_schema"],
            "properties": {"path": PATH, **t["input_schema"]["properties"]},
            "required": ["path", *t["input_schema"]["required"]],
        },
    }
    for t in BASE_TOOLS
]


class Files:
    """Open datasets by path, keeping the few most recent and reopening any that changed."""

    LIMIT = 4
    # A URL has no mtime to compare, and asking the server costs as much as reopening, so a
    # remote dataset is reused for a few minutes and then reopened: long enough for a
    # conversation's run of tool calls, short enough to see a store that is appended to.
    URL_TTL = 300  # seconds

    def __init__(self):
        self._open: OrderedDict[str, tuple[float, object, Toolbox]] = OrderedDict()

    def toolbox(self, path: str) -> Toolbox:
        url = is_url(path)
        full = str(path) if url else os.path.abspath(os.path.expanduser(str(path)))
        if not url and not os.path.exists(full):
            raise NcGazeError(
                f"no such file or directory: {path} (working directory: {os.getcwd()})"
            )
        stamp = time.monotonic() if url else modified(full)
        hit = self._open.get(full)
        if hit and (stamp - hit[0] < self.URL_TTL if url else hit[0] == stamp):
            self._open.move_to_end(full)
            return hit[2]
        if hit:
            self._close(full)
        try:
            ds = open_dataset(full)
        except OSError as e:
            raise NcGazeError(f"cannot open {path}: {e}") from None
        box = Toolbox(ds, full)
        self._open[full] = (stamp, ds, box)
        while len(self._open) > self.LIMIT:
            self._close(next(iter(self._open)))
        return box

    def _close(self, full: str) -> None:
        _, ds, _ = self._open.pop(full)
        with contextlib.suppress(Exception):
            ds.close()

    def close(self) -> None:
        for full in list(self._open):
            self._close(full)


def call(files: Files, name: str, arguments: dict | None) -> Result:
    """Run one tool on the file named by its `path` argument; never raises."""
    args = dict(arguments or {})
    path = args.pop("path", None)
    if not path:
        return Result("missing required argument 'path'", True)
    try:
        box = files.toolbox(path)
    except NcGazeError as e:
        return Result(str(e), True)
    return box.call(name, args)


def build_server(files: Files):
    import mcp.types as types
    from mcp.server import Server

    readonly = types.ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    )
    writes_png = types.ToolAnnotations(
        read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False
    )
    tools = [
        types.Tool(annotations=writes_png if t["name"] == "plot" else readonly, **t) for t in TOOLS
    ]

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=tools)

    # One call at a time: libnetcdf and HDF5 are not thread-safe, and a call's notes are
    # collected in one list (selection.LISTENERS).
    lock = threading.Lock()

    def work(name: str, arguments: dict | None) -> Result:
        with lock:
            return call(files, name, arguments)

    async def on_call_tool(ctx, params):
        # In a worker thread, so a long read leaves the server free to answer pings meanwhile.
        result = await asyncio.to_thread(work, params.name, params.arguments)
        content = [types.TextContent(type="text", text=result.text)]
        if result.image is not None:
            content.append(
                types.ImageContent(
                    type="image",
                    mime_type="image/png",
                    data=base64.b64encode(result.image).decode(),
                )
            )
        return types.CallToolResult(content=content, is_error=result.is_error)

    return Server(
        "ncgaze",
        version=__version__,
        instructions=INSTRUCTIONS,
        description="Inspect NetCDF, Zarr, GRIB and HDF5 data: structure, exact statistics, plots",
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def serve() -> None:
    from mcp.server.stdio import stdio_server

    files = Files()
    server = build_server(files)
    try:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    finally:
        files.close()


def main(argv: list[str]) -> int:
    argparse.ArgumentParser(
        prog="ncgaze mcp",
        description="Serve ncgaze's tools over MCP (stdio) to Claude Code, Copilot and other "
        "clients, e.g. `claude mcp add ncgaze -- ncgaze mcp`.",
    ).parse_args(argv)
    try:
        import mcp  # noqa: F401
    except ImportError:
        print(
            "ncgaze mcp needs the mcp extra: pip install 'ncgaze[mcp]', "
            "or run it as: uvx --from 'ncgaze[mcp]' ncgaze mcp",
            file=sys.stderr,
        )
        return 2
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve())
    return 0
