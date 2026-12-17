#!/usr/bin/env python3
"""EMBRACE validation tools MCP server (optional) — requires `pip install mcp`.

Lets the model call the calculation and validation tools on its own from MCP-capable clients
(LM Studio, Claude Code, etc.). All tools are read-only calculations.

The agent loops of the web UI, run_plan.py and run_model_compare.py use the same tools directly without
this server (setting agent.tools or --tools). This server is needed only for separate use from an MCP client.

    python mcp_server.py            # stdio transport

Note: this server is for the model's self-check. Whether an adjusted plan finally passes is decided by the
orchestrator of run_plan.py, which re-checks with the same functions. Even if the model does not call these tools or
misreads the results, a violating plan does not reach the physician.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ebrtbt import tools  # noqa: E402

try:                                   # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:
    try:                               # mcp 1.x
        from mcp.server.fastmcp import FastMCP as _Server
    except ImportError:  # pragma: no cover
        sys.exit("mcp 패키지가 없습니다: pip install mcp")

server = _Server("ebrtbt-guard")
for _fn in (tools.eqd2_convert, tools.per_fraction_dose, tools.remaining_budget,
            tools.validate_dwell_times,
            # plan queries: critical points, trade-offs, weight dry runs, sensitivity, protocol principles
            tools.plan_key_points, tools.plan_tradeoff, tools.try_weights,
            tools.weight_sensitivity, tools.protocol_guidance):
    server.tool()(_fn)

if __name__ == "__main__":
    server.run()
