"""The model must SEE every result a tool produces (the evidence paths it may commit).

Observed before: scenarios.base (the backtest result after costs) was hidden by a noise filter, and the latest
disclosed quarter was cut by the line limit; the model could not commit what it never saw. Instead of fixing
such cases one by one, this test runs every tool on real inputs, flattens the RAW output (no filter, no limit)
and requires: for every result field of the tool (tools.RESULT_FIELDS) that exists in the raw output, at least
one path of that field is offered to the model (path_preview with the real line limit).
"""
import re

import pytest

from bist_harness import tools
from bist_harness.harness.agent import path_preview
from bist_harness.tools import PREVIEW_LINES, RESULT_FIELDS

CALLS = [
    ("run_backtest", {"strategy": {"type": "technical_event", "tickers": ["ASELS"], "event": "BB_LOWER_TOUCH"}}),
    ("run_backtest", {"strategy": {"type": "sector_catchup", "sector": "Bankacılık"}}),
    ("run_backtest", {"strategy": {"type": "variants", "base": {"tickers": ["ASELS"], "event": "BB_LOWER_TOUCH"}}}),
    ("run_backtest", {"strategy": {"type": "weekday", "ticker": "THYAO", "pattern": "MON- => FRI+"}}),
    ("rank_sector_relative_strength", {"sector": "Bankacılık"}),
    ("detect_reversal_events", {"ticker": "ASELS", "event": "BB_LOWER_TOUCH", "conditions": ["RSI_LOCAL_LOW"]}),
    ("test_weekday_pattern", {"ticker": "THYAO", "pattern": "DDD => UU", "out_sample_start": "2026-01-01"}),
    ("calculate_fundamental_change", {"ticker": "EREGL"}),
    ("calculate_fundamental_change", {"ticker": "AKBNK"}),
    ("get_fundamental_metrics", {"ticker": "EREGL"}),
    ("get_fundamental_metrics", {"ticker": "AKBNK"}),
    ("calculate_indicators", {"ticker": "ASELS"}),
    ("get_macro_context", {"ticker": "EREGL", "start": "2025-01-01", "end": "2025-12-31"}),
    ("find_support_resistance", {"ticker": "ASELS"}),
    ("get_stock_history", {"ticker": "ASELS"}),
    ("get_index_history", {}),
]


def raw_paths(x, p=""):
    """Every leaf path of an output, in the evidence path syntax, without any filter."""
    if isinstance(x, dict) and set(x) == {"columns", "rows"}:
        for r in x["rows"]:
            yield from raw_paths(dict(zip(x["columns"], r)), f"{p}[{x['columns'][0]}={r[0]}]")
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from raw_paths(v, f"{p}.{k}" if p else str(k))
    elif isinstance(x, list) and x and all(isinstance(i, dict) for i in x):
        key = next((k for k in ("ticker", "period", "variant", "day", "start", "eid") if k in x[0]), None)
        for i, item in enumerate(x):
            yield from raw_paths(item, f"{p}[{key}={item[key]}]" if key else f"{p}[{i}]")
    else:
        yield p


@pytest.mark.parametrize("tool,args", CALLS, ids=[f"{t}-{i}" for i, (t, _) in enumerate(CALLS)])
def test_every_result_field_of_a_tool_is_offered(tool, args):
    out = tools.REGISTRY[tool](**args)
    assert "error" not in out, out.get("error")
    raw = list(raw_paths(out))
    offered = [ln.split(" = ", 1)[0] for ln in path_preview(out, PREVIEW_LINES.get(tool, 6), tool)]
    missing = []
    for pat in map(re.compile, RESULT_FIELDS.get(tool, [])):
        if any(pat.search(r) for r in raw) and not any(pat.search(o) for o in offered):
            missing.append(pat.pattern)
    assert not missing, f"{tool}: result fields in the output but never offered to the model: {missing}"


def test_every_tool_with_results_is_covered():
    """A new analysis tool must get RESULT_FIELDS and a call above (otherwise it is never checked here)."""
    covered = {t for t, _ in CALLS}
    assert set(RESULT_FIELDS) <= covered


def test_offered_paths_are_exactly_the_listed_paths(tmp_path):
    """The schema offers a (call, path) only if the model was shown it in PATHS, also when the character
    budget leaves calls out (before: such calls were 'not listed' but still committable, i.e. blind)."""
    import re as _re
    from bist_harness.harness import AnalysisSession
    from bist_harness.harness.agent import evidence_paths, listed_calls, paths_block
    s = AnalysisSession("q", db_path=tmp_path / "v.db")
    for i, (tool, args) in enumerate(CALLS[:10]):
        s.calls[f"C{i + 1}"] = {"call_id": f"C{i + 1}", "tool": tool, "args": args, "status": "ok",
                               "output": tools.REGISTRY[tool](**args), "state": "X"}
    assert any(lines is None for _, lines in listed_calls(s))              # the budget is really exceeded
    shown = set(_re.findall(r'call_id="(C\d+)" path="([^"]+)"', "\n".join(paths_block(s))))
    offered = {(cid, p) for cid, paths in evidence_paths(s) for p in paths}
    assert offered == shown
