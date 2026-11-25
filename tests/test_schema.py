"""Closed sets are enforced for EVERY parameter, not one at a time after a failure was observed.

Observed before: sector='ALL' (8 times), metrics=['revenue', 'net_income'] (3 runs), invented condition texts.
Each was fixed alone; these tests make the rule general:
1. every parameter the model can fill is classified: a closed set (tools.param_choices), a harness enum, or
   deliberately open with a reason (tools.OPEN_PARAMS); a new parameter fails here until it is classified;
2. every value of every closed set is accepted by the tool (the schema never offers a value that fails);
3. the offered schema carries the enum for every closed parameter of every tool.
"""
import inspect

import pytest

from bist_harness import tools
from bist_harness.harness import AnalysisSession
from bist_harness.harness.agent import ACTION_DOCS, offered_functions

# filled from the session (agent.py); date_reading: the readings of the question's date (evidence.date_reading_options)
HARNESS_ENUMS = {"to", "action", "states", "call_id", "path", "date_role"}
QUESTION_DATES = {"question_dates"}           # declared by the model, verified by the harness (harness/dates.py)
FREE_TEXT = {"explanation", "reason"}                                 # length-limited (HarnessConfig.text_limits)
TICKERS = ["AKBNK", "EREGL"]                                          # a bank and an industrial company


def _params():
    out = {}
    for name, fn in tools.REGISTRY.items():
        for p in inspect.signature(fn).parameters.values():
            out.setdefault(p.name, set()).add(name)
    for a in ACTION_DOCS:
        for p in inspect.signature(getattr(AnalysisSession, a)).parameters.values():
            if p.name not in ("self", "reviewer"):
                out.setdefault(p.name, set()).add(a)
    return out


def test_every_parameter_is_classified():
    closed = set(tools.param_choices(TICKERS))
    unclassified = {p: sorted(fns) for p, fns in _params().items()
                    if p not in closed | set(tools.OPEN_PARAMS) | set(tools.PARAM_GRAMMARS)
                    | set(tools.HIDDEN_FROM_MODEL) | HARNESS_ENUMS
                    | FREE_TEXT | QUESTION_DATES | {"spec"}}
    assert not unclassified, f"classify these parameters (param_choices or OPEN_PARAMS): {unclassified}"


@pytest.mark.parametrize("param", ["sector", "event", "conditions", "index", "fx", "metrics"])
def test_every_offered_value_is_accepted_by_the_tool(param):
    from bist_harness.events import condition_query
    from bist_harness.sector import resolve_group
    ch = tools.param_choices(TICKERS)
    for v in ch[param]:
        if param == "sector":
            resolve_group(v)
        elif param == "conditions":
            condition_query(v)
        elif param == "event":
            assert "error" not in tools.detect_reversal_events("ASELS", v, conditions=["RSI_LOCAL_LOW"]), v
        elif param == "index":
            assert "error" not in tools.get_index_history(v), v
        elif param == "fx":
            assert "error" not in tools.get_macro_context(ticker="EREGL", fx=v), v
        else:
            # a company-dependent set: each metric works for at least one of the selected companies
            assert any("error" not in tools.get_fundamental_metrics(t, metrics=[v]) for t in TICKERS), v


def test_offered_schemas_carry_every_closed_set(tmp_path):
    from bist_harness.harness.states import NOT_IN_UNIVERSE
    s = AnalysisSession("AKBNK ve EREGL?", db_path=tmp_path / "s.db")
    s.step("advance")
    s.step("select_universe", {"tickers": TICKERS})
    ch = tools.param_choices(TICKERS)
    seen = set()
    for state in ("SELECT_UNIVERSE", "LOAD_MARKET_DATA", "CALCULATE_TECHNICALS", "RUN_SECTOR_RELATIVE_ANALYSIS",
                  "RUN_PATTERN_AND_REVERSAL_ANALYSIS", "LOAD_FUNDAMENTALS", "LOAD_MACRO_CONTEXT",
                  "LOAD_NEWS_AND_SPEECH_CONTEXT"):
        s.state = state                                  # only to list the functions offered in each state
        for f in offered_functions(s):
            for p, spec in f["function"]["parameters"]["properties"].items():
                if p in ch:
                    enum = spec.get("enum") or spec.get("items", {}).get("enum")
                    # select_universe adds the one exit of the sector list (states.NOT_IN_UNIVERSE)
                    extra = [NOT_IN_UNIVERSE] if (f["function"]["name"], p) == ("select_universe", "sector") \
                        and s.sector_exit_refusal() is None else []
                    assert enum == ch[p] + extra, (f["function"]["name"], p)
                    seen.add(p)
    assert seen == set(ch) - {"condition"}               # 'condition' lives inside the strategy schema


def test_pattern_grammar_accepts_exactly_what_the_parser_accepts():
    """Observed: an invented preset 'MON_TUE_WED_FALLS_THU_FRI_RISES' repeated until the session was aborted."""
    import re
    from bist_harness.patterns import PRESETS, _parse, pattern_schema
    alts = pattern_schema()["anyOf"]

    def offered(x):
        return any(x in a.get("enum", []) or ("pattern" in a and re.match(a["pattern"], x)) for a in alts)
    for name, text in PRESETS.items():
        assert offered(name) and offered(text)
        _parse(name)
    for good in ["MON- => FRI+", "MON-,TUE-,WED- => THU+,FRI+", "DDD => UU", "LARGE_DOWN => UUU"]:
        assert offered(good)
        _parse(good)
    for bad in ["MON_TUE_WED_FALLS_THU_FRI_RISES", "Monday down => Friday up", "DDX => UU", "MON- FRI+"]:
        assert not offered(bad)
