import asyncio
import base64
import json
import os
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from sample import make_sample

pytest.importorskip("mcp")

from ncgaze.mcpserver import TOOLS, Files, call
from ncgaze.tools import TOOLS as BASE_TOOLS
from ncgaze.tools import Result

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return make_sample(str(tmp_path_factory.mktemp("mcp") / "sample.nc"))


def test_every_tool_takes_a_path():
    names = [t["name"] for t in TOOLS]
    assert names[0] == "overview" and "plot" in names
    assert all(t["input_schema"]["required"][0] == "path" for t in TOOLS)
    assert all("path" not in t["input_schema"]["properties"] for t in BASE_TOOLS)


def test_call_needs_an_existing_path(sample):
    files = Files()
    assert not call(files, "stats", {"path": sample, "variable": "tas"}).is_error
    assert call(files, "stats", {"variable": "tas"}) == Result(
        "missing required argument 'path'", True
    )
    r = call(files, "overview", {"path": sample + ".missing"})
    assert r.is_error and "no such file" in r.text
    files.close()


def test_reopens_a_file_that_changed(sample, tmp_path):
    path = make_sample(str(tmp_path / "s.nc"))
    files = Files()
    first = files.toolbox(path)
    assert files.toolbox(path) is first
    os.utime(path, (1, 1))
    assert files.toolbox(path) is not first
    files.close()


def test_stdio_round_trip(sample):
    """Start `python -m ncgaze mcp` and talk to it with the MCP client, as Claude Code would."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def session():
        params = StdioServerParameters(command=sys.executable, args=["-m", "ncgaze", "mcp"])
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            init = await s.initialize()
            tools = await s.list_tools()
            stats = await s.call_tool(
                "stats", {"path": sample, "variable": "flow", "sel": "station=Winnipeg"}
            )
            bad = await s.call_tool("describe_variable", {"path": sample, "variable": "nope"})
            picture = await s.call_tool(
                "plot",
                {
                    "path": sample,
                    "variable": "tas",
                    "isel": "time=0",
                    "output": out,
                    "ascii": False,
                },
            )
            return init, tools, stats, bad, picture

    out = sample.replace(".nc", "-round-trip.png")
    init, tools, stats, bad, picture = asyncio.run(asyncio.wait_for(session(), 60))
    assert init.server_info.name == "ncgaze" and "overview" in init.instructions
    assert {t.name for t in tools.tools} == {t["name"] for t in TOOLS}
    assert all(t.annotations.read_only_hint == (t.name != "plot") for t in tools.tools)
    flow = netCDF4.Dataset(sample)["flow"]
    names = list(netCDF4.Dataset(sample)["station_name"][:])
    expected = float(np.max(flow[:, names.index("Winnipeg")]))
    assert not stats.is_error
    assert json.loads(stats.content[0].text)["max"] == pytest.approx(expected, rel=1e-5)
    assert bad.is_error
    text, image = picture.content
    assert image.mime_type == "image/png" and base64.b64decode(image.data).startswith(PNG)
    assert str(Path(out).resolve()) in text.text  # resolved, as Windows short names expand
