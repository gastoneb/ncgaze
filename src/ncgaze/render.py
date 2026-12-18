"""Rich text rendering of the structures built by describe.py."""

from __future__ import annotations

import os

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .coords import fmt_num

HEADLINE_ATTRS = ("title", "summary", "institution", "source", "Conventions")
KIND_LABEL = {
    "data": "data variable",
    "aux": "auxiliary (CF coordinates/bounds/grid mapping, UGRID mesh)",
    "coord": "coordinate variable",
}


def human_bytes(n: float | None) -> str:
    if n is None:
        return "–"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def fmt_attr(value) -> str:
    if isinstance(value, list):
        return ", ".join(fmt_attr(v) for v in value)
    if isinstance(value, float):
        return fmt_num(value, 8)
    return str(value)


def _value(v) -> str:
    return v if isinstance(v, str) else fmt_num(v)


def _description(v: dict) -> str:
    a = v["attributes"]
    return str(a.get("long_name") or a.get("standard_name") or a.get("description") or "")


def _shape(v: dict) -> str:
    return "×".join(map(str, v["shape"])) if v["shape"] else "scalar"


def _missing(stats: dict) -> str:
    if not stats.get("count"):
        return "–"
    pct = 100 * stats["missing"] / stats["count"]
    return "0" if not stats["missing"] else f"{pct:.1f}%" if pct >= 0.1 else "<0.1%"


def _count(g: dict) -> tuple[int, int]:
    nv, ng = len(g["variables"]), len(g["groups"])
    for sub in g["groups"]:
        a, b = _count(sub)
        nv, ng = nv + a, ng + b
    return nv, ng


# --- file overview -------------------------------------------------------------


def overview(console: Console, info: dict, full_attrs: bool) -> None:
    root = info["root"]
    nvars, ngroups = _count(root)
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(overflow="fold")
    fmt = info["format"] or "?"
    if info.get("disk_format") and info["disk_format"] not in fmt:
        fmt += f" ({info['disk_format']})"
    grid.add_row("format", fmt)
    if info["format"] == "HDF5":
        grid.add_row(
            "",
            Text(
                "written without named dimensions, so they are numbered phony_dim_0, "
                "phony_dim_1, …; select along them by index (--isel phony_dim_0=0)",
                style="dim",
            ),
        )
    if info.get("size_bytes") is not None:
        size = human_bytes(info["size_bytes"])
        grid.add_row(
            "size",
            f"more than {size} (too many files to count)" if info.get("size_partial") else size,
        )
    ndims = len(root["dimensions"])
    contents = f"{ndims} dimension{'s' * (ndims != 1)} · {nvars} variable{'s' * (nvars != 1)}"
    if ngroups:
        contents += f" · {ngroups} group{'s' if ngroups > 1 else ''}"
    grid.add_row("contents", contents)
    for key in HEADLINE_ATTRS:
        if key in root["attributes"]:
            grid.add_row(key, Text(" ".join(fmt_attr(root["attributes"][key]).split())))
    title = Text(os.path.basename(info["file"].rstrip("/" + os.sep)) or info["file"], style="bold")
    console.print(Panel(grid, title=title, title_align="left", expand=False, border_style="blue"))
    _group(console, root, full_attrs, is_root=True)


def _group(console: Console, g: dict, full_attrs: bool, is_root: bool) -> None:
    if not is_root:
        console.print()
        console.rule(Text(f"group {g['path']}", style="bold magenta"), align="left")
    by_name = {v["name"]: v for v in g["variables"]}
    dim_names = {d["name"] for d in g["dimensions"]}
    if g["dimensions"]:
        console.print(_dims_table(g["dimensions"], by_name))
    listed = [v for v in g["variables"] if not (v["kind"] == "coord" and v["name"] in dim_names)]
    if listed:
        listed.sort(key=lambda v: v["kind"] != "data")  # data variables first, file order kept
        console.print(_vars_table(listed))
        if any(v.get("stats") for v in listed):
            console.print(_stats_table(listed))
    if g["attributes"]:
        label = "Global attributes" if is_root else "Group attributes"
        attributes(console, g["attributes"], label, full_attrs)
    for sub in g["groups"]:
        _group(console, sub, full_attrs, is_root=False)


def _dims_table(dims: list[dict], by_name: dict) -> Table:
    t = Table(
        title="Dimensions",
        title_justify="left",
        title_style="bold",
        box=box.SIMPLE_HEAD,
        header_style="dim",
        pad_edge=False,
    )
    t.add_column("name", style="bold yellow", no_wrap=True)
    t.add_column("size", justify="right", no_wrap=True)
    t.add_column("coordinate range", no_wrap=True)
    t.add_column("step", overflow="fold")
    for d in dims:
        size = Text(str(d["size"]))
        if d["unlimited"]:
            size.append(" unlimited", style="yellow")
        c = by_name.get(d["name"])
        cs = c.get("coordinate") if c and c["kind"] == "coord" else None
        if cs and cs.get("n"):
            first, last = _value(cs["first"]), _value(cs["last"])
            rng = Text(first if cs["n"] == 1 else f"{first} → {last}")
            if cs.get("calendar"):
                if cs["calendar"] not in ("standard", "gregorian", "proleptic_gregorian"):
                    rng.append(f" ({cs['calendar']})", style="dim")
            elif cs.get("units"):
                rng.append(f" {cs['units']}", style="green")
            step = cs.get("step", "")
            if cs.get("order") == "descending":
                step += ", descending"
            t.add_row(d["name"], size, rng, Text(step))
        elif d.get("labels"):
            names = ", ".join(d["labels"]["first"]) + (
                " …" if d["size"] > len(d["labels"]["first"]) else ""
            )
            rng = Text(names)
            rng.append(f" ({d['labels']['variable']})", style="dim")
            t.add_row(d["name"], size, rng, "")
        elif d.get("geo"):
            geo = d["geo"]
            note = "lat/lon in " + ", ".join(geo["variables"])
            note += " (2-D)" if geo["ndim"] > 1 else ""
            t.add_row(d["name"], size, Text(note, style="dim"), "")
        elif c is not None and c["kind"] == "coord":
            t.add_row(d["name"], size, Text(f"({c['dtype']} labels)", style="dim"), "")
        else:
            t.add_row(d["name"], size, Text("–", style="dim"), "")
    return t


def _vars_table(variables: list[dict]) -> Table:
    t = Table(
        title="Variables",
        title_justify="left",
        title_style="bold",
        box=box.SIMPLE_HEAD,
        header_style="dim",
        pad_edge=False,
    )
    t.add_column("name / description", overflow="fold", min_width=16)
    t.add_column("dimensions", overflow="fold", min_width=14)
    t.add_column("shape", justify="right", no_wrap=True)
    t.add_column("type", style="magenta", no_wrap=True)
    t.add_column("units", style="green", no_wrap=True)
    for v in variables:
        name = Text(v["name"], style="bold cyan" if v["kind"] == "data" else "cyan")
        if v["kind"] != "data":
            name.append(f" {v['kind']}", style="dim")
        if _description(v):
            name.append("\n" + _description(v), style="dim")
        dims = Text(", ".join(v["dimensions"]) if v["dimensions"] else "–")
        t.add_row(
            name, dims, _shape(v), Text(v["dtype"]), Text(str(v["attributes"].get("units", "")))
        )
    return t


def _clean(x, scale: float) -> str:
    """Format a statistic, showing round-off noise (|x| << data range) as 0."""
    if x is not None and scale and abs(x) < 1e-9 * scale:
        x = 0
    return fmt_num(x, 5)


def _stats_table(variables: list[dict]) -> Table:
    t = Table(
        title="Statistics (unweighted)",
        title_justify="left",
        title_style="bold",
        box=box.SIMPLE_HEAD,
        header_style="dim",
        pad_edge=False,
    )
    # When space runs short, wrap names rather than cut digits off the numbers.
    t.add_column("name", style="cyan", overflow="fold", min_width=12)
    for col in ("min", "max", "mean", "std", "missing"):
        t.add_column(col, justify="right", no_wrap=True)
    t.add_column("units", style="green", no_wrap=True)
    for v in variables:
        s = v.get("stats")
        if not s:
            continue
        units = Text(str(v["attributes"].get("units", "")))
        if "error" in s:
            t.add_row(
                v["name"], Text(f"could not read: {s['error']}", style="red"), "", "", "", "", units
            )
            continue
        if not s["valid"]:
            t.add_row(v["name"], "–", "–", "–", "–", Text("all", style="yellow"), units)
            continue
        scale = max(abs(s["min"]), abs(s["max"]))
        missing = Text(_missing(s), style="yellow" if s["missing"] else "")
        t.add_row(
            v["name"],
            _clean(s["min"], scale),
            _clean(s["max"], scale),
            _clean(s["mean"], scale),
            _clean(s["std"], scale),
            missing,
            units,
        )
    return t


def attributes(console: Console, attrs: dict, label: str, full: bool) -> None:
    console.print(Text(label, style="bold"))
    grid = Table.grid(padding=(0, 2))
    keyw = max((len(k) for k in attrs), default=0)
    grid.add_column(style="green", no_wrap=True, min_width=keyw + 2)
    room = max(20, console.width - keyw - 4)
    truncated = False
    if full:
        grid.add_column(overflow="fold")
    else:
        grid.add_column(no_wrap=True, overflow="ellipsis")
    for key, value in attrs.items():
        text = fmt_attr(value)
        if not full:
            flat = " ".join(text.split())
            truncated |= len(flat) > room or flat != text.strip()
            text = flat
        grid.add_row("  " + key, Text(text))
    console.print(grid)
    if truncated:
        console.print(Text("  (long values shortened; use -a to show them in full)", style="dim"))
    console.print()


# --- single variable -------------------------------------------------------------


def variable(console: Console, v: dict, note: str | None = None) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", no_wrap=True)
    grid.add_column(overflow="fold")
    grid.add_row("kind", KIND_LABEL.get(v["kind"], v["kind"]))
    grid.add_row("type", Text(v["dtype"], style="magenta"))
    if v["dimensions"]:
        dims = Text()
        for i, (d, n) in enumerate(zip(v["dimensions"], v["shape"], strict=True)):
            if i:
                dims.append(", ")
            dims.append(d, style="yellow")
            dims.append(f" = {n}")
        grid.add_row("dimensions", dims)
    else:
        grid.add_row("dimensions", "scalar")
    if v.get("size_bytes") is not None:
        grid.add_row("size", f"{human_bytes(v['size_bytes'])} uncompressed")
    st = v.get("storage") or {}
    parts = []
    if "chunking" in st:
        ch = st["chunking"]
        parts.append(ch if isinstance(ch, str) else "chunks " + "×".join(map(str, ch)))
    for k, val in (st.get("filters") or {}).items():
        if k == "complevel":
            continue
        if k == "zlib" and "complevel" in st["filters"]:
            parts.append(f"zlib level {st['filters']['complevel']}")
        else:
            parts.append(k if val is True else f"{k} {val}")
    if parts:
        grid.add_row("storage", ", ".join(parts))
    cs = v.get("coordinate")
    if cs and cs.get("n"):
        line = f"{_value(cs['first'])} → {_value(cs['last'])}"
        if cs.get("step"):
            line += f"  ·  {cs['step']}"
        if cs.get("order"):
            line += f"  ·  {cs['order']}"
        grid.add_row("range", line)
    for c in v.get("geo_coordinates", []):
        line = Text(c["name"], style="cyan")
        line.append(f" ({', '.join(c['dimensions'])})", style="dim")
        if "min" in c:
            line.append(f"  {fmt_num(c['min'])} → {fmt_num(c['max'])}")
        if c["units"]:
            line.append(f" {c['units']}", style="green")
        label = f"{len(c['dimensions'])}-D coordinate"
        grid.add_row(label if len(c["dimensions"]) > 1 else "coordinate", line)
    s = v.get("stats")
    if s and "error" not in s:
        stats = Text()
        if s["valid"]:
            scale = max(abs(s["min"]), abs(s["max"]))
            for key in ("min", "max", "mean", "std"):
                stats.append(f"{key} ", style="dim")
                stats.append(f"{_clean(s[key], scale)}   ")
            stats.append("(unweighted)   ", style="dim")  # unlike the MCP stats tool
        stats.append("missing ", style="dim")
        if s["missing"]:
            stats.append(f"{s['missing']:,} of {s['count']:,} ({_missing(s)})", style="yellow")
        else:
            stats.append("none")
        grid.add_row("statistics", stats)
    elif s:
        grid.add_row("statistics", Text(f"could not read data: {s['error']}", style="red"))
    elif note:
        grid.add_row("statistics", Text(note, style="dim"))
    if v["attributes"]:
        attrs = Table.grid(padding=(0, 2))
        attrs.add_column(style="green", no_wrap=True)
        attrs.add_column(overflow="fold")
        for key, value in v["attributes"].items():
            attrs.add_row(key, Text(fmt_attr(value)))
        grid.add_row("attributes", attrs)
    console.print(
        Panel(
            grid,
            title=Text(v["path"], style="bold cyan"),
            title_align="left",
            expand=False,
            border_style="blue",
        )
    )
