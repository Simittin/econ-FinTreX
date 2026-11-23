"""MCP server exposing the 15 deterministic tools of the BIST 100 harness (stdio, fully offline).

Run:   .venv\\Scripts\\python.exe mcp_server.py
Every tool is a thin wrapper of bist_harness.tools; all data come from the frozen local snapshot and
nothing published after the analysis date (2026-09-10) can be returned.
"""
from mcp.server.mcpserver import MCPServer

from bist_harness import config
from bist_harness.tools import REGISTRY

INSTRUCTIONS = (
    f"Educational BIST 100 research tools. Analysis date is {config.AS_OF}: never ask for or use data after it. "
    "Tools calculate; you explain only what tool outputs contain. Never give investment advice or price targets."
)

server = MCPServer(name="bist-harness", version="0.1.0", instructions=INSTRUCTIONS)
for name, fn in REGISTRY.items():
    server.tool(name=name)(fn)

if __name__ == "__main__":
    server.run("stdio")
