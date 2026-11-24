"""Agent loop over the harness with a scripted fake model (no Ollama needed)."""
import json

import pytest

from bist_harness.harness import AnalysisSession
from bist_harness.harness.agent import (ROLES, STATE_ROLE, auto_review, offered_functions, parse_call, path_preview,
                                        run_agent, system_prompt)
from bist_harness.harness.states import STATES


class Scripted:
    def __init__(self, steps):
        self.steps, self.i = steps, 0

    def chat(self, messages, functions):
        self.last_functions = [f["function"]["name"] for f in functions]
        if self.i >= len(self.steps):
            return {"calls": [], "content": "done", "seconds": 0}
        n, a = self.steps[self.i]
        self.i += 1
        if n == "TEXT":
            return {"calls": [], "content": a, "seconds": 0}
        return {"calls": [{"name": n, "arguments": a}], "content": "", "seconds": 0, "prompt_tokens": 10,
                "output_tokens": 2}


GOOD = [("advance", {}), ("select_universe", {"sector": "Perakende"}), ("advance", {}), ("advance", {}),
        ("check_data_quality", {"tickers": ["MAVI"]}), ("advance", {"to": "RUN_SECTOR_RELATIVE_ANALYSIS", "reason": "x"}),
        ("rank_sector_relative_strength", {"sector": "Perakende", "windows": [20]}),
        ("advance", {"to": "BUILD_EVIDENCE", "reason": "x"}),
        ("commit_evidence", {"call_id": "C2", "path": "windows.20d.most_lagging"}),
        ("advance", {"to": "RUN_BACKTEST", "reason": "x"}),
        ("run_backtest", {"strategy": {"type": "sector_catchup", "sector": "Perakende"}, "walk_forward_folds": 0}),
        ("advance", {}), ("advance", {}), ("conclude", {"action": "WATCH", "explanation": "En çok geride kalan: E1."})]


def test_every_state_has_a_role():
    assert set(STATE_ROLE) == set(STATES) and set(STATE_ROLE.values()) <= set(ROLES)


def test_a_well_behaved_model_finishes_cleanly(tmp_path):
    out = run_agent("Perakende sektöründe geride kalan hisse var mı?", Scripted(GOOD), db_path=tmp_path / "a.db",
                    review_fn=auto_review(), verbose=False)
    f, m = out["final"], out["metrics"]
    assert f["educational_analytical_state"] == "WATCH" and not f["forced_by_harness"]
    assert f["human_review"]["reviewer"] == "auto-experiment"          # never presented as a human
    assert m["invalid_steps_by_code"] == {} and m["llm"]["turns"] == len(GOOD)
    saved = json.loads((tmp_path / "transcripts" / f"{out['analysis_id']}.json").read_text(encoding="utf-8"))
    first = saved["transcript"][0]
    assert first["call"]["name"] == "advance" and "Rules:" in first["sent"]["messages"][0]["content"]
    assert first["train_ok"] and first["executed"]


def test_a_model_that_only_talks_is_closed_safely(tmp_path):
    out = run_agent("THYAO?", Scripted([("TEXT", "I think it goes up")] * 30), db_path=tmp_path / "a.db",
                    review_fn=auto_review(), verbose=False, max_consecutive_invalid=5)
    f, llm = out["final"], out["metrics"]["llm"]
    assert f["forced_by_harness"] and f["educational_analytical_state"] == "INVESTIGATE"
    assert f["human_review"]["decision"] == "PENDING"
    # START has no requirement, so the runner moves past it once; SELECT_UNIVERSE needs a universe, so the
    # model's 5 further prose replies end the analysis safely
    assert llm["runner_advances"] == 1 and llm["no_call"] == 4 + 5


def test_step_budget_ends_in_a_safe_state(tmp_path):
    out = run_agent("THYAO 2027?", Scripted([("advance", {})] + [("select_universe", {"tickers": ["THYAO"]}),
                                                                 ("advance", {"to": "START"})] * 10),
                    db_path=tmp_path / "a.db", review_fn=auto_review(), verbose=False, max_steps=6)
    assert out["final"]["educational_analytical_state"] == "ANALYSIS_UNSAFE"      # the question is after AS_OF


def test_only_allowed_functions_are_offered(tmp_path):
    s = AnalysisSession("q", db_path=tmp_path / "a.db")
    s.step("advance")
    names = [f["function"]["name"] for f in offered_functions(s)]
    assert names == ["advance", "select_universe", "plan_analysis"]
    params = offered_functions(s)[1]["function"]["parameters"]
    assert params["properties"]["tickers"] == {"type": "array", "items": {"type": "string"}}
    assert "Turkish" in system_prompt(AnalysisSession("Bankacılık sektörü nasıl?", db_path=tmp_path / "a.db"))


def test_parse_call_and_path_preview():
    assert parse_call({"calls": [{"name": "advance", "arguments": '{"to": "X"}'}], "content": ""}) == ("advance",
                                                                                                       {"to": "X"})
    assert parse_call({"calls": [], "content": 'ok <tool_call>{"name": "advance", "arguments": {}}</tool_call>'}) == \
        ("advance", {})
    assert parse_call({"calls": [], "content": "no json"}) == (None, None)
    lines = path_preview({"tool": "x", "windows": {"20d": {"most_lagging": "MAVI",
                                                           "peers": [{"ticker": "MAVI", "lag": -0.1}]}}})
    assert "windows.20d.most_lagging = \"MAVI\"" in lines and "windows.20d.peers[ticker=MAVI].lag = -0.1" in lines


def test_a_bare_function_name_in_text_is_a_call():
    assert parse_call({"calls": [], "content": "advance"}, ["advance", "conclude"]) == ("advance", {})
    assert parse_call({"calls": [], "content": " `Advance`. "}, ["advance"]) == ("advance", {})
    assert parse_call({"calls": [], "content": "I will advance now"}, ["advance"]) == (None, None)


def test_python_style_calls_in_text():
    from bist_harness.harness.agent import parse_calls
    fns = [{"function": {"name": "commit_evidence", "parameters": {"properties": {"call_id": {}, "path": {},
                                                                                     "label": {}}}}},
           {"function": {"name": "advance", "parameters": {"properties": {"to": {}, "reason": {}}}}}]
    text = ('commit_evidence("C7", "windows.20d.peers[ticker=MAVI].lag") commit_evidence("C9", '
            '"conditions.ALL.success_rate_5d") advance("PREVIEW_STRATEGIES")')
    assert parse_calls({"calls": [], "content": text}, fns) == [
        ("commit_evidence", {"call_id": "C7", "path": "windows.20d.peers[ticker=MAVI].lag"}),
        ("commit_evidence", {"call_id": "C9", "path": "conditions.ALL.success_rate_5d"}),
        ("advance", {"to": "PREVIEW_STRATEGIES"})]
    assert parse_calls({"calls": [], "content": 'advance(to="RUN_BACKTEST", reason="x")'}, fns) == \
        [("advance", {"to": "RUN_BACKTEST", "reason": "x"})]
    assert parse_calls({"calls": [], "content": "__import__('os').system('x')"}, fns) == []   # not offered
    assert parse_calls({"calls": [], "content": "advance(open('x'))"}, fns) == []              # not a literal


def test_constrained_call_schema_encodes_the_closed_sets(tmp_path):
    from bist_harness.harness import HarnessConfig
    from bist_harness.harness.agent import call_schema
    from bist_harness.harness.states import ACTIONS
    s = AnalysisSession("q", db_path=tmp_path / "a.db")
    for _ in range(14):
        s.state = "GENERATE_EXPLANATION"
    alts = {a["properties"]["name"]["const"]: a for a in call_schema(offered_functions(s))["anyOf"]}
    assert set(alts) == {"advance", "conclude"}
    args = alts["conclude"]["properties"]["arguments"]
    assert args["properties"]["action"]["enum"] == s.legal_actions() and args["additionalProperties"] is False
    assert not set(s.legal_actions()) & {"POTENTIAL_CATCH_UP_CANDIDATE", "TECHNICAL_REVERSAL_CANDIDATE"}  # no evidence
    assert alts["advance"]["properties"]["arguments"]["properties"]["to"]["enum"] == ["HUMAN_REVIEW"]  # reachable only
    b = AnalysisSession("q", HarnessConfig.preset("B"), db_path=tmp_path / "a.db")
    concl = [f for f in offered_functions(b) if f["function"]["name"] == "conclude"][0]
    assert "enum" not in concl["function"]["parameters"]["properties"]["action"]   # B measures the raw model


def test_paths_lines_are_ready_made_arguments(tmp_path):
    from bist_harness.harness.agent import paths_block
    s = AnalysisSession("q", db_path=tmp_path / "a.db")
    s.step("advance"); s.step("select_universe", {"sector": "Perakende"}); s.step("advance"); s.step("advance")
    s.step("check_data_quality", {"tickers": ["MAVI"]})
    s.step("advance", {"to": "RUN_SECTOR_RELATIVE_ANALYSIS", "reason": "x"})
    s.step("rank_sector_relative_strength", {"sector": "Perakende", "windows": [20]})
    lines = paths_block(s)
    assert lines[0].startswith("# C2 = rank_sector_relative_strength")
    assert any(ln.startswith('call_id="C2" path="windows.20d.most_lagging"') for ln in lines)


def test_runner_moves_on_when_stuck_in_a_state_whose_requirements_are_met(tmp_path):
    steps = [("advance", {}), ("select_universe", {"tickers": ["THYAO"]}), ("advance", {})] + \
            [("get_stock_history", {"ticker": "THYAO", "end": "2027-01-01"})] * 6
    out = run_agent("THYAO?", Scripted(steps), db_path=tmp_path / "a.db", review_fn=auto_review(), verbose=False,
                    max_steps=len(steps) + 1)
    assert out["metrics"]["llm"]["runner_advances"] >= 1
    assert any(t["state"] == "CHECK_DATA_QUALITY" for t in out["transcript"])         # left LOAD_MARKET_DATA


def test_strategy_schema_has_one_alternative_per_type():
    from bist_harness.harness.agent import strategy_schema
    from bist_harness.strategies import STRATEGY_TYPES
    alts = {a["properties"]["type"]["const"]: a for a in strategy_schema()["anyOf"]}
    assert set(alts) == set(STRATEGY_TYPES)
    catchup = alts["sector_catchup"]["properties"]
    assert "base" not in catchup and "ticker" not in catchup and "sector" in catchup     # the observed mistake
    assert alts["weekday"]["required"] == ["type", "ticker", "pattern"]
    assert all(a["additionalProperties"] is False for a in alts.values())


def test_legal_actions_follow_gate_and_evidence(tmp_path):
    from tests.test_contradictions import call, catchup_bt, rank
    s = AnalysisSession("q", db_path=tmp_path / "a.db")
    # supporting outputs, so that only the evidence rules decide here (contradictions: test_contradictions.py)
    s.calls = {"C1": call("C1", "rank_sector_relative_strength", rank()),
               "C2": call("C2", "run_backtest", catchup_bt())}
    s.evidence = {"E1": {"tool": "rank_sector_relative_strength", "call_id": "C1", "path": "windows.20d.sector_strong",
                         "value": True}}
    assert "POTENTIAL_CATCH_UP_CANDIDATE" not in s.legal_actions()                   # no backtest yet
    s.evidence["E2"] = {"tool": "run_backtest", "call_id": "C2",
                        "path": "catchup_study.horizons.10d.hit_rate_outperformed_peers", "value": 0.6}
    assert "POTENTIAL_CATCH_UP_CANDIDATE" in s.legal_actions()
    assert "TECHNICAL_REVERSAL_CANDIDATE" not in s.legal_actions()                   # no reversal evidence
    s.gate = "INVESTIGATE"
    assert "POTENTIAL_CATCH_UP_CANDIDATE" not in s.legal_actions()
    assert AnalysisSession("THYAO 2027?", db_path=tmp_path / "a.db").legal_actions() == ["ANALYSIS_UNSAFE"]


def test_runner_moves_on_when_the_call_budget_of_a_state_is_reached(tmp_path):
    steps = [("advance", {}), ("select_universe", {"tickers": ["THYAO"]}), ("advance", {})] + \
            [("get_stock_history", {"ticker": t}) for t in ("THYAO", "PGSUS", "TAVHL", "CLEBI", "RYSAS")]
    out = run_agent("THYAO?", Scripted(steps), db_path=tmp_path / "a.db", review_fn=auto_review(), verbose=False,
                    max_steps=len(steps))
    codes = [t["code"] for t in out["transcript"]]
    assert codes.count("OK") >= 3 + 3 and "RUNNER_BUDGET_ADVANCE" in codes             # 3 calls, then moved on
    ok_calls = [t for t in out["transcript"] if t["call"] and t["call"]["name"] == "get_stock_history"
                and t["code"] == "OK"]
    assert len(ok_calls) == 3                                                         # the 4th was not run


def test_evidence_schema_allows_only_existing_call_path_pairs(tmp_path):
    from bist_harness.harness.agent import call_schema
    s = AnalysisSession("q", db_path=tmp_path / "a.db")
    s.step("advance"); s.step("select_universe", {"sector": "Perakende"}); s.step("advance"); s.step("advance")
    s.step("check_data_quality", {"tickers": ["MAVI"]})
    s.step("advance", {"to": "RUN_SECTOR_RELATIVE_ANALYSIS", "reason": "x"})
    s.step("rank_sector_relative_strength", {"sector": "Perakende", "windows": [20]})
    s.step("advance", {"to": "BUILD_EVIDENCE", "reason": "x"})
    alts = {a["properties"]["name"]["const"]: a for a in call_schema(offered_functions(s))["anyOf"]}
    pairs = alts["commit_evidence"]["properties"]["arguments"]["anyOf"]
    assert [p["properties"]["call_id"]["const"] for p in pairs] == ["C2"]             # quality check is not evidence
    paths = pairs[0]["properties"]["path"]["enum"]
    assert "windows.20d.most_lagging" in paths and "windows.20d.lag_vs_xu100" not in paths
    r = s.step("commit_evidence", {"call_id": "C2", "path": "windows.20d.most_lagging", "label": "滞后"})
    assert r["ok"] and s.evidence["E1"]["label"] == s.evidence["E1"]["meaning"]      # non-Latin label replaced


def test_transcript_keeps_exactly_what_the_model_received(monkeypatch):
    import io
    import json as _json
    from bist_harness.harness import agent as A
    captured = {}

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=None):
        captured["payload"] = _json.loads(req.data)
        return Resp(_json.dumps({"message": {"content": '{"name": "advance", "arguments": {}}'},
                                 "prompt_eval_count": 1, "eval_count": 1}).encode())
    monkeypatch.setattr(A.urllib.request, "urlopen", fake_urlopen)
    fns = [{"type": "function", "function": {"name": "advance", "description": "d",
                                              "parameters": {"properties": {}, "required": []}}}]
    reply = A.OllamaClient().chat([{"role": "system", "content": "RULES"}, {"role": "user", "content": "U"}], fns)
    sent = reply["sent"]
    assert sent["messages"] == captured["payload"]["messages"]                   # identical to the request
    assert "FUNCTIONS YOU CAN CALL NOW" in sent["messages"][0]["content"]       # catalogue included
    assert sent["format"] == captured["payload"]["format"] == A.call_schema(fns)
    assert reply["calls"] == [{"name": "advance", "arguments": {}}]


def test_budget_turn_is_recorded_with_its_own_state_and_never_as_training(tmp_path):
    steps = [("advance", {}), ("select_universe", {"tickers": ["THYAO"]}), ("advance", {})] + \
            [("get_stock_history", {"ticker": t}) for t in ("THYAO", "PGSUS", "TAVHL", "CLEBI")]
    out = run_agent("THYAO?", Scripted(steps), db_path=tmp_path / "a.db", review_fn=auto_review(), verbose=False,
                    max_steps=len(steps))
    rec = [t for t in out["transcript"] if t["code"] == "RUNNER_BUDGET_ADVANCE"][0]
    assert rec["state"] == "LOAD_MARKET_DATA" and rec["executed"] is False and rec["train_ok"] is False
    assert '"state": "LOAD_MARKET_DATA"' in rec["sent"]["messages"][1]["content"]   # input built for that state


def test_evidence_limit_and_text_limits(tmp_path):
    from bist_harness.harness import HarnessConfig
    s = AnalysisSession("q", HarnessConfig(max_evidence_items=2), db_path=tmp_path / "a.db")
    s.step("advance"); s.step("select_universe", {"sector": "Perakende"}); s.step("advance"); s.step("advance")
    s.step("check_data_quality", {"tickers": ["MAVI"]})
    s.step("advance", {"to": "RUN_SECTOR_RELATIVE_ANALYSIS", "reason": "x"})
    s.step("rank_sector_relative_strength", {"sector": "Perakende", "windows": [20]})
    s.step("advance", {"to": "BUILD_EVIDENCE", "reason": "x"})
    names = {f["function"]["name"]: f for f in offered_functions(s)}
    assert names["advance"]["function"]["parameters"]["properties"]["reason"]["maxLength"] == 200
    s.step("commit_evidence", {"call_id": "C2", "path": "windows.20d.most_lagging"})
    s.step("commit_evidence", {"call_id": "C2", "path": "windows.20d.sector_strong"})
    assert "commit_evidence" not in {f["function"]["name"] for f in offered_functions(s)}
    assert s.step("commit_evidence", {"call_id": "C2", "path": "windows.20d.sector_median_return"})["code"] == \
        "EVIDENCE_LIMIT"
