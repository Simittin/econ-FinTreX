"""What the MCP server exposes to an agent: the HARNESS, not the raw tools (doc sections 21-23).

An MCP client (an LLM agent) can only start an analysis, observe it and take steps through it; every
deterministic tool call therefore passes the harness (state permissions, evidence, gate, log). The raw
tools are only exposed by `mcp_server.py --raw-tools`, for development.

Sessions live in this server process; every step is also written to the SQLite decision log.
"""
from __future__ import annotations

from .session import AnalysisSession
from .states import HarnessConfig
from .store import replay_analysis

_SESSIONS: dict[str, AnalysisSession] = {}
MAX_OPEN = 50


def _get(analysis_id: str) -> AnalysisSession:
    s = _SESSIONS.get(analysis_id)
    if s is None:
        raise ValueError(f"unknown or finished analysis id '{analysis_id}'; start one with start_analysis")
    return s


def start_analysis(question: str, preset: str = "E") -> dict:
    """Start a harnessed analysis of an educational research question about the BIST study universe.
    preset: harness configuration (E = full harness; B, C, D are reduced configurations for experiments).
    Returns the analysis id and the first observation (state, allowed tools and actions)."""
    if len(_SESSIONS) >= MAX_OPEN:
        oldest = next(iter(_SESSIONS))
        _SESSIONS.pop(oldest).abort("too many open analyses on this server")
    s = AnalysisSession(question, HarnessConfig.preset(preset))
    _SESSIONS[s.id] = s
    return {"analysis_id": s.id, "observation": s.observation()}


def observe(analysis_id: str) -> dict:
    """Current state of an analysis: allowed tools and actions now, universe, calls, committed evidence, gate."""
    try:
        return _get(analysis_id).observation()
    except ValueError as ex:
        return {"error": str(ex)}


def step(analysis_id: str, name: str, args: dict | None = None) -> dict:
    """Take one step: `name` is an allowed MCP tool or harness action (advance, select_universe,
    commit_evidence, preview_strategy, conclude, review, close) and `args` its named arguments.
    Refused steps are returned with a code and logged; they never execute anything."""
    try:
        s = _get(analysis_id)
    except ValueError as ex:
        return {"ok": False, "code": "UNKNOWN_ANALYSIS", "detail": str(ex)}
    r = s.step(name, args)
    if s.closed:
        _SESSIONS.pop(analysis_id, None)
    return r


def replay(analysis_id: str) -> dict:
    """Re-run every tool call of a logged analysis and report whether outputs and evidence are identical."""
    try:
        return replay_analysis(analysis_id)
    except ValueError as ex:
        return {"error": str(ex)}


HARNESS_API = {"start_analysis": start_analysis, "observe": observe, "step": step, "replay": replay}
