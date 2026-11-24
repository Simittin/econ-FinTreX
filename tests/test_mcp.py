"""MCP layer: the 15 document tools are registered with JSON schemas and callable."""
import asyncio
import json

from bist_harness import tools
from bist_harness.tools import TOOL_NAMES


def test_registry_has_the_15_document_tools():
    assert len(TOOL_NAMES) == 15 and set(tools.REGISTRY) == set(TOOL_NAMES)


def _load_server(monkeypatch, argv):
    import importlib
    import sys
    monkeypatch.setattr(sys, "argv", argv)
    sys.modules.pop("mcp_server", None)
    return importlib.import_module("mcp_server")


def test_mcp_server_exposes_the_harness_not_the_raw_tools(monkeypatch):
    server = _load_server(monkeypatch, ["mcp_server.py"]).server
    listed = asyncio.run(server.list_tools())
    assert {t.name for t in listed} == {"start_analysis", "observe", "step", "replay"}
    step = next(t for t in listed if t.name == "step")
    assert {"analysis_id", "name", "args"} <= set(step.input_schema["properties"])


def test_mcp_server_raw_tools_only_with_the_development_flag(monkeypatch):
    server = _load_server(monkeypatch, ["mcp_server.py", "--raw-tools"]).server
    listed = asyncio.run(server.list_tools())
    assert {t.name for t in listed} == set(TOOL_NAMES)
    weekday = next(t for t in listed if t.name == "test_weekday_pattern")
    assert {"ticker", "pattern"} <= set(weekday.input_schema["properties"])


def test_harness_api_routes_every_step_through_the_harness():
    from bist_harness.harness import mcp_api
    a = mcp_api.start_analysis("Perakende?", "E")
    aid = a["analysis_id"]
    assert a["observation"]["state"] == "START" and a["observation"]["allowed_tools"] == []
    r = mcp_api.step(aid, "rank_sector_relative_strength", {"sector": "Perakende"})
    assert r["code"] == "TOOL_NOT_ALLOWED_IN_STATE"                 # no way around the state machine
    assert mcp_api.step(aid, "advance")["ok"]
    assert mcp_api.observe(aid)["state"] == "SELECT_UNIVERSE"
    assert mcp_api.step("A-none", "advance")["code"] == "UNKNOWN_ANALYSIS"
    s = mcp_api._SESSIONS[aid]
    assert s.abort("test")["code"] == "ABORTED_SAFELY" and s.conclusion["action"] == "INVESTIGATE"


def test_tool_outputs_are_json_and_clamped():
    out = tools.get_stock_history("THYAO", "2026-09-01", "2026-12-31")
    json.dumps(out)
    assert out["last_date"] <= "2026-09-10"
    assert any(w.startswith("END_CLAMPED_TO_AS_OF") for w in out["warnings"])


def test_bad_input_returns_structured_error():
    out = tools.detect_reversal_events("ASELS", event="NOT_AN_EVENT")
    assert "error" in out and "Allowed" in out["error"]
