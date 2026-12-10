# ncgaze for AI assistants: `ncgaze mcp`

`ncgaze mcp` serves the same tools over the [Model Context Protocol](https://modelcontextprotocol.io),
so an assistant you already use can answer questions about your data. The assistant plans;
ncgaze computes every number. No API key needed beyond the assistant's own.

The tools, each taking a `path` so one server works for any file:
- `overview`: dimensions with decoded coordinate ranges, variables, attributes (shortened
  for files with many variables)
- `describe_variable`
- `stats`: also says where the minimum and maximum occur, with latitude and longitude on
  curvilinear grids and meshes
- `reduce`: mean, sum, etc. over chosen dimensions, such as a domain-mean time series
- `top_values`: the largest or smallest values, with their coordinates
- `plot`: returns a PNG image the model can look at, saves it to `~/.cache/ncgaze/plots/`
  (or a path you name), and includes an ASCII version for text-only models and terminals

All tools except `plot` are read-only, and `plot` never replaces an existing file unless the
call passes `overwrite: true`. No tool silently subsamples: a selection too large to compute
exactly is refused with a hint to narrow it, and errors come back as messages the model can
act on. The server tells the model to take every number from a tool result.

Means (and standard deviations) over latitude are area-weighted: by the cell areas a variable's
CF `cell_measures` attribute names, or else by cos(latitude), so a global mean is not biased
toward the poles. Each result says which weighting it used; `weights: "none"` gives plain
averages over grid points. Sums, minima, maxima and medians are never weighted.

## Set up

No separate install is needed: the client starts the server through `uvx`, which fetches
ncgaze the first time (a few seconds) and reuses it afterwards.

**Claude Code**

```
claude mcp add ncgaze -- uvx --from 'ncgaze[mcp]' ncgaze mcp
```

**GitHub Copilot in VS Code** (agent mode): add `.vscode/mcp.json` to your workspace.

```json
{
  "servers": {
    "ncgaze": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "ncgaze[mcp]", "ncgaze", "mcp"]
    }
  }
}
```

Other clients (Copilot CLI, Claude Desktop, Cursor) take the same command over stdio. If
you installed ncgaze with the `mcp` extra, `ncgaze mcp` works in place of the `uvx` command.
Relative paths in questions resolve against the server's working directory, which is
normally the folder the client was started in.

## Why plots matter

Seeing the plot matters. Asked to map January temperature over North America in the demo
file and describe only what it could see, Claude Code (via this server) answered:

> The North American continent stands out clearly in blue and dark blue against oceans that
> shade from green to bright yellow. [...] I can pick out [...] the Gulf of Mexico as a bright
> yellow bulge at the bottom centre [...] and Hudson Bay as a large green patch well inside
> the cold blue land. One thing looks off: Hudson Bay comes out nearly as warm as the open
> ocean, but in mid-January it would normally be frozen and cold.

It was right: the demo's synthetic temperature has no sea ice. The statistics alone wouldn't
have shown that.

![plot returned to Claude Code](media/mcp-plot.png)

## Fully local, with Ollama

Any MCP client that can use a local model works, and nothing
leaves your machine. Ollama can start Claude Code (or Copilot CLI, VS Code, Codex and others)
on a local model, and the `ncgaze` registration above carries over:

```
ollama launch claude --model qwen3:8b
```

Lighter clients such as [ollmcp](https://github.com/jonigl/mcp-client-for-ollama) also work.
Small local models are much weaker at choosing tools than hosted ones, and Claude Code's long
prompt is slow to process without a GPU. In a test on a CPU, Claude Code on `qwen3:8b` called
the ncgaze tools and reported their numbers correctly, but took 11 minutes and answered about
the wrong variable. Use the largest model your hardware runs comfortably.
