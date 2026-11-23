"""MCP layer: the 15 document tools are registered with JSON schemas and callable."""
import asyncio
import json

from bist_harness import tools
from bist_harness.tools import TOOL_NAMES


def test_registry_has_the_15_document_tools():
    assert len(TOOL_NAMES) == 15 and set(tools.REGISTRY) == set(TOOL_NAMES)


def test_mcp_server_lists_tools_with_schemas():
    from mcp_server import server
    listed = asyncio.run(server.list_tools())
    names = {t.name for t in listed}
    assert names == set(TOOL_NAMES)
    weekday = next(t for t in listed if t.name == "test_weekday_pattern")
    assert {"ticker", "pattern"} <= set(weekday.input_schema["properties"])


def test_tool_outputs_are_json_and_clamped():
    out = tools.get_stock_history("THYAO", "2026-09-01", "2026-12-31")
    json.dumps(out)
    assert out["last_date"] <= "2026-09-10"
    assert any(w.startswith("END_CLAMPED_TO_AS_OF") for w in out["warnings"])


def test_bad_input_returns_structured_error():
    out = tools.detect_reversal_events("ASELS", event="NOT_AN_EVENT")
    assert "error" in out and "Allowed" in out["error"]
