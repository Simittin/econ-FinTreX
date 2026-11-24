"""MCP server of the BIST 100 harness (stdio, fully offline).

Run:   .venv\\Scripts\\python.exe mcp_server.py               # agents get the HARNESS (default)
       .venv\\Scripts\\python.exe mcp_server.py --raw-tools   # development only: the 15 raw tools

By default an agent can only start_analysis / observe / step / replay: every deterministic tool call goes
through the stateful harness (state permissions, committed evidence, risk gate, decision log), so the agent
cannot bypass it. With --raw-tools the 15 deterministic tools of bist_harness.tools are exposed directly,
for development and tool testing; nothing published after the analysis date (2026-09-10) is ever returned.
"""
import sys

from mcp.server.mcpserver import MCPServer

from bist_harness import config

RAW_TOOLS = "--raw-tools" in sys.argv

if RAW_TOOLS:
    from bist_harness.tools import REGISTRY as EXPOSED
    INSTRUCTIONS = (
        f"DEVELOPMENT MODE: raw deterministic tools without the harness. Analysis date is {config.AS_OF}: never "
        "ask for or use data after it. Tools calculate; you explain only what tool outputs contain.")
else:
    from bist_harness.harness.mcp_api import HARNESS_API as EXPOSED
    INSTRUCTIONS = (
        f"Educational BIST 100 research harness. Analysis date is {config.AS_OF}. Start with start_analysis, then "
        "call observe and step one step at a time: only the tools and actions listed as allowed in the current "
        "state work. Tools calculate; commit evidence by path; explain only committed evidence. "
        "Never give investment advice or price targets.")

server = MCPServer(name="bist-harness", version="0.2.0", instructions=INSTRUCTIONS)
for name, fn in EXPOSED.items():
    server.tool(name=name)(fn)

if __name__ == "__main__":
    server.run("stdio")
