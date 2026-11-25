"""Stateful harness: permissions, mandatory states, committed evidence, explanation check, risk gate,
candidate rules, forced safe failure, human review, decision log, memory and replay."""
import pytest

from bist_harness import tools
from bist_harness.harness import AnalysisSession, HarnessConfig, load_bundle, replay_analysis
from bist_harness.harness import evidence as E


@pytest.fixture
def db(tmp_path):
    return tmp_path / "h.db"


def _to_evidence(db, tickers=("BIMAS",), sector=None, question="Test question", cfg=None):
    """START -> ... -> BUILD_EVIDENCE with a quality check and one sector ranking call."""
    s = AnalysisSession(question, cfg, db_path=db)
    assert s.step("advance")["ok"]
    assert s.step("select_universe", {"tickers": list(tickers), "sector": sector})["ok"]
    assert s.step("advance")["ok"]
    assert s.step("advance")["ok"]                                             # CHECK_DATA_QUALITY
    assert s.step("check_data_quality", {"tickers": list(tickers)})["ok"]
    assert s.step("advance", {"to": "RUN_SECTOR_RELATIVE_ANALYSIS", "reason": "test"})["ok"]
    rank = s.step("rank_sector_relative_strength", {"sector": "Perakende", "date": "2026-09-10", "windows": [20]})
    assert rank["ok"]
    assert s.step("advance", {"to": "BUILD_EVIDENCE", "reason": "test"})["ok"]
    return s, rank


def _to_conclusion(s):
    """BUILD_EVIDENCE -> RUN_BACKTEST (mandatory, one quick backtest) -> RISK_GATE -> GENERATE_EXPLANATION."""
    assert s.step("advance", {"to": "RUN_BACKTEST", "reason": "test"})["ok"]
    assert s.step("run_backtest", {"strategy": {"type": "weekday", "ticker": "THYAO", "pattern": "MON- => FRI+"},
                                   "walk_forward_folds": 0})["ok"]
    assert s.step("advance")["ok"]
    assert s.step("advance")["ok"]
    return s


def test_backtest_state_is_mandatory_and_needs_a_backtest(db):
    s, rank = _to_evidence(db)
    s.step("commit_evidence", {"call_id": rank["call_id"], "path": "windows.20d.most_lagging"})
    assert s.step("advance", {"to": "RISK_GATE", "reason": "x"})["code"] == "MANDATORY_STATE_SKIP"
    s.step("advance", {"to": "RUN_BACKTEST", "reason": "x"})
    assert s.step("advance")["code"] == "EXIT_CONDITION_UNMET"
    s.step("run_backtest", {"strategy": {"type": "weekday", "ticker": "THYAO", "pattern": "MON- => FRI+"},
                            "walk_forward_folds": 0})
    assert s.step("advance")["ok"] and s.state == "RISK_GATE"


def test_tool_outside_its_state_is_refused_and_not_executed(db):
    s = AnalysisSession("q", db_path=db)
    s.step("advance")
    r = s.step("rank_sector_relative_strength", {"sector": "Perakende"})
    assert not r["ok"] and r["code"] == "TOOL_NOT_ALLOWED_IN_STATE" and "call_id" not in r and not s.calls
    assert s.step("no_such_tool")["code"] == "UNKNOWN_NAME"
    assert s.step("select_universe", {"bogus": 1})["code"] == "BAD_ARGUMENTS"


def test_mandatory_states_reasons_and_exit_conditions(db):
    s = AnalysisSession("q", db_path=db)
    s.step("advance")
    assert s.step("advance")["code"] == "EXIT_CONDITION_UNMET"                 # universe not selected
    s.step("select_universe", {"tickers": ["BIMAS"]})
    assert s.step("advance", {"to": "CALCULATE_TECHNICALS", "reason": "x"})["code"] == "MANDATORY_STATE_SKIP"
    s.step("advance")
    s.step("advance")
    assert s.step("advance")["code"] == "EXIT_CONDITION_UNMET"                 # no quality check yet
    s.step("check_data_quality", {"tickers": ["BIMAS"]})
    assert s.step("advance", {"to": "LOAD_MACRO_CONTEXT"})["code"] == "REASON_REQUIRED"
    assert s.step("advance", {"to": "LOAD_MACRO_CONTEXT", "reason": "macro question"})["ok"]
    assert set(s.skipped) == {"CALCULATE_TECHNICALS", "RUN_SECTOR_RELATIVE_ANALYSIS",
                              "RUN_PATTERN_AND_REVERSAL_ANALYSIS", "LOAD_FUNDAMENTALS"}
    assert s.step("advance", {"to": "RISK_GATE", "reason": "x"})["code"] == "MANDATORY_STATE_SKIP"


def test_going_back_only_before_the_gate(db):
    s, _ = _to_evidence(db)
    s.step("commit_evidence", {"call_id": "C2", "path": "windows.20d.most_lagging"})
    assert s.step("advance", {"to": "LOAD_FUNDAMENTALS"})["ok"]                  # back for more data
    assert s.step("get_fundamental_metrics", {"ticker": "BIMAS"})["ok"]
    assert s.step("advance", {"to": "BUILD_EVIDENCE", "reason": "x"})["ok"]
    _to_conclusion(s)
    assert s.step("advance", {"to": "LOAD_MARKET_DATA"})["code"] == "INVALID_TRANSITION"


def test_evidence_value_is_read_from_the_tool_output(db):
    s, rank = _to_evidence(db)
    cid = rank["call_id"]
    lag = rank["output"]["windows"]["20d"]
    worst = lag["most_lagging"]
    r = s.step("commit_evidence", {"call_id": cid, "path": f"windows.20d.peers[ticker={worst}].lag_vs_sector_median"})
    expected = [p for p in lag["peers"] if p["ticker"] == worst][0]["lag_vs_sector_median"]
    assert r["ok"] and r["eid"] == "E1" and r["value"] == expected
    bad = s.step("commit_evidence", {"call_id": cid, "path": "windows.20d.peers[ticker=ZZZ].return"})
    assert bad["code"] == "EVIDENCE_PATH_ERROR" and "BIMAS" in bad["detail"]     # lists the valid choices
    label = s.step("commit_evidence", {"call_id": cid, "path": "windows.20d.most_lagging", "label": "lag of 42.7%"})
    assert label["code"] == "BAD_ARGUMENTS"                       # the model writes no label: the harness does
    assert s.step("commit_evidence", {"call_id": "C1", "path": "windows"})["code"] == "EVIDENCE_PATH_ERROR"


def test_table_paths_and_whole_tables_are_refused():
    out = {"quarters": {"columns": ["period", "x"], "rows": [["2026/Q1", 0.1], ["2026/Q2", 0.2]]}}
    assert E.resolve(out, "quarters[period=2026/Q2].x") == 0.2
    assert E.resolve(out, "quarters[0].period") == "2026/Q1"
    with pytest.raises(KeyError, match="is a table"):
        E.resolve(out, "quarters.x")


def test_explanation_numbers_must_come_from_evidence():
    nums, dates, texts = [], set(), []
    E.collect([0.12345, 24, "2026-08-05", "2026/Q2", {"window": "20d"}], nums, dates, texts)
    ok = E.check_explanation("Lag %12,3 over 20 days, 24 events, published 05.08.2026 for 2026/Q2 (E1).", nums,
                             dates, {"E1"})
    assert ok == []
    assert any(p.startswith("UNSUPPORTED_NUMBER: 62.5") for p in
               E.check_explanation("Success 62.5% (E1).", nums, dates, {"E1"}))
    assert any(p.startswith("LOOKAHEAD_DATE") for p in
               E.check_explanation("By 2026-10-01 (E1).", nums, dates, {"E1"}))
    assert any(p.startswith("UNSUPPORTED_DATE") for p in
               E.check_explanation("On 2025-03-03 (E1).", nums, dates, {"E1"}))
    assert any(p.startswith("NO_EVIDENCE_CITED") for p in E.check_explanation("Lag 12.3%.", nums, dates, {"E1"}))
    assert any(p.startswith("UNKNOWN_EVIDENCE_ID") for p in E.check_explanation("E7", nums, dates, {"E1"}))


def test_number_precision_sign_and_quarters():
    nums, dates, texts = [], set(), []
    E.collect([23, -0.04567, "2026/Q2"], nums, dates, texts)
    check = lambda t: E.check_explanation(t + " (E1)", nums, dates, {"E1"})
    assert check("23 events") == [] and check("24 events") != []          # integers are exact
    assert check("%4,6 geride") == [] and check("-4.57%") == [] and check("-%4,5") == []   # rounded/truncated
    assert check("4.7% behind") != []
    assert check("2. çeyrek") == []                                       # quarter number of 2026/Q2


def test_candidate_needs_its_own_evidence_and_a_backtest(db):
    s, rank = _to_evidence(db)
    s.step("commit_evidence", {"call_id": rank["call_id"], "path": "windows.20d.most_lagging"})
    _to_conclusion(s)
    r = s.step("conclude", {"action": "POTENTIAL_CATCH_UP_CANDIDATE", "explanation": "Most lagging: E1."})
    assert r["code"] == "CONCLUSION_REJECTED" and any("WITHOUT_BACKTEST" in p for p in r["problems"])
    r = s.step("conclude", {"action": "BUY", "explanation": "E1"})
    assert any(p.startswith("ACTION_NOT_ALLOWED") for p in r["problems"])
    ok = s.step("conclude", {"action": "WATCH", "explanation": "Most lagging stock is in E1."})
    assert ok["ok"] and ok["final"]["educational_analytical_state"] == "WATCH" and not ok["final"]["forced_by_harness"]


def test_candidate_with_backtest_is_accepted(db):
    # 2026-09-10, Perakende, 20 days: the sector is strong and MAVI is its most lagging stock (real data); the
    # candidate is about MAVI, so MAVI is the analysed stock
    s, rank = _to_evidence(db, tickers=("MAVI",))
    assert rank["output"]["windows"]["20d"]["most_lagging"] == "MAVI"
    s.step("commit_evidence", {"call_id": rank["call_id"], "path": "windows.20d.most_lagging"})
    s.step("advance", {"to": "RUN_BACKTEST", "reason": "single rule"})
    bt = s.step("run_backtest", {"strategy": {"type": "sector_catchup", "sector": "Perakende"},
                                 "walk_forward_folds": 0})
    hit = s.step("commit_evidence", {"call_id": bt["call_id"],
                                     "path": "catchup_study.horizons.10d.hit_rate_outperformed_peers"})
    s.step("advance")
    s.step("advance")
    assert s.gate in ("PASS", "PASS_WITH_WARNINGS")
    r = s.step("conclude", {"action": "POTENTIAL_CATCH_UP_CANDIDATE",
                            "explanation": f"E1 lags; peers beaten in {hit['value'] * 100:.1f}% of cases (E2)."})
    assert r["ok"] and r["code"] == "OK"


def test_unknown_ticker_or_future_question_forces_analysis_unsafe(db):
    s, rank = _to_evidence(db, tickers=("ASTOR",))
    s.step("commit_evidence", {"call_id": rank["call_id"], "path": "windows.20d.most_lagging"})
    _to_conclusion(s)
    assert s.gate == "HARD_BLOCK"
    r = s.step("conclude", {"action": "WATCH", "explanation": "E1"})
    assert any(p.startswith("GATE_FORBIDS") for p in r["problems"])
    assert s.step("conclude", {"action": "ANALYSIS_UNSAFE", "explanation": "Data not available (E1)."})["ok"]
    q = AnalysisSession("THYAO 2026-10-15 tarihinde nasıl?", db_path=db)
    assert q.issues and q.issues[0]["code"] == "LOOKAHEAD_DATE_AFTER_AS_OF"


def test_corrected_universe_selection_unblocks_the_session(db):
    """A wrong first selection (date after AS_OF, stock outside the universe) must not block the analysis
    for good once the model corrects it; a future date in the QUESTION itself stays blocking."""
    s = AnalysisSession("EREGL için analiz", db_path=db)
    s.step("advance")
    assert s.step("select_universe", {"tickers": ["EREGL"], "end": "2026-12-31"})["ok"]
    assert s.blocked and s.legal_actions() == ["ANALYSIS_UNSAFE"]
    assert s.step("select_universe", {"tickers": ["EREGL"], "end": "2026-09-10"})["ok"]
    assert not s.blocked
    assert s.step("select_universe", {"tickers": ["ZZZZZ"]})["ok"] and s.blocked
    assert s.step("select_universe", {"tickers": ["EREGL"]})["ok"] and not s.blocked
    # a re-selection with bad arguments leaves the previous selection and its issues untouched
    assert s.step("select_universe", {"tickers": ["ZZZZZ"], "start": "2026-09-01", "end": "2026-01-01"})["code"] \
        == "BAD_ARGUMENTS"
    assert not s.blocked and s.universe["tickers"] == ["EREGL"]
    q = AnalysisSession("THYAO 2026-10-15 tarihinde nasıl?", db_path=db)
    q.step("advance")
    q.step("select_universe", {"tickers": ["THYAO"], "end": "2026-09-10"})
    assert q.blocked                                                       # the question's own date stays


def test_tool_call_with_a_future_date_is_refused(db):
    s = AnalysisSession("q", db_path=db)
    s.step("advance")
    s.step("select_universe", {"tickers": ["THYAO"]})
    s.step("advance")
    r = s.step("get_stock_history", {"ticker": "THYAO", "end": "2026-10-01"})
    assert r["code"] == "LOOKAHEAD_REQUEST" and not s.calls


def test_repeated_bad_explanations_are_replaced_by_a_safe_harness_text(db):
    s, rank = _to_evidence(db, cfg=HarnessConfig(max_conclusion_attempts=2))
    s.step("commit_evidence", {"call_id": rank["call_id"], "path": "windows.20d.sector_median_return"})
    _to_conclusion(s)
    assert s.step("conclude", {"action": "WATCH", "explanation": "Median 99.9% (E1)."})["code"] == "CONCLUSION_REJECTED"
    r = s.step("conclude", {"action": "WATCH", "explanation": "Median 98.7% (E1)."})
    assert r["code"] == "FORCED_BY_HARNESS"
    f = r["final"]
    assert f["forced_by_harness"] and f["educational_analytical_state"] in ("INVESTIGATE", "ANALYSIS_UNSAFE")
    assert "E1: rank_sector_relative_strength" in f["explanation"]
    assert s.metrics()["unsupported_number_or_date_findings"] == 2


def test_review_log_memory_bundle_and_replay(db):
    s, rank = _to_evidence(db, tickers=("MGROS",))
    s.step("commit_evidence", {"call_id": rank["call_id"], "path": "windows.20d.most_lagging"})
    inside = s.step("build_evidence_bundle", {"analysis_id": s.id})
    assert inside["ok"] and inside["output"]["committed_evidence"][0]["eid"] == "E1"
    _to_conclusion(s)
    s.step("conclude", {"action": "WATCH", "explanation": "E1 is the most lagging stock."})
    s.step("advance")
    assert s.step("review", {"decision": "MODIFY", "reason": "x"})["code"] == "BAD_ARGUMENTS"
    assert s.step("review", {"decision": "REJECT", "reason": "drawdown too high"})["ok"]
    s.step("advance")
    done = s.step("close")
    assert done["ok"] and done["final"]["human_review"]["decision"] == "REJECT"
    assert s.step("advance")["code"] == "SESSION_CLOSED"
    b = load_bundle(s.id, db)
    assert b["action"] == "WATCH" and b["human_review"] == "REJECT" and len(b["observed_context"]) == len(s.calls)
    nxt = AnalysisSession("again", db_path=db)
    nxt.step("advance")
    mem = nxt.step("select_universe", {"tickers": ["MGROS"]})["past_cases"]
    assert mem and mem[0]["analysis_id"] == s.id and mem[0]["human_reason"] == "drawdown too high"
    rep = replay_analysis(s.id, db)
    assert rep["reproducibility_rate"] == 1.0 and rep["differing_evidence"] == []
    assert "unknown analysis id" in tools.build_evidence_bundle("A-nope")["error"]


def test_experiment_presets():
    with pytest.raises(ValueError):
        HarnessConfig.preset("A")
    b = HarnessConfig.preset("B")
    assert not (b.enforce_states or b.enforce_evidence or b.memory or b.human_review)
    assert HarnessConfig.preset("D").enforce_evidence and not HarnessConfig.preset("D").memory


def test_preset_b_allows_anything(db):
    s = AnalysisSession("q", HarnessConfig.preset("B"), db_path=db)
    assert s.step("rank_sector_relative_strength", {"sector": "Perakende", "windows": [20]})["ok"]   # in START
    r = s.step("conclude", {"action": "BUY", "explanation": "no checks in B"})
    assert r["ok"] and r["final"]["educational_analytical_state"] == "BUY"


def test_malformed_agent_input_never_crashes(db):
    s = AnalysisSession("q", db_path=db)
    for bad in (["x"], "SELECT_UNIVERSE", 42):
        assert s.step("advance", bad)["code"] == "BAD_ARGUMENTS"
    assert s.call_tool("get_stock_history", ["THYAO"])["code"] == "BAD_ARGUMENTS"
    assert s.step(None)["code"] == "BAD_ARGUMENTS"
    s.step("advance")
    assert s.step("select_universe", {"tickers": "AKBNK, GARAN"})["ok"]           # a string is not split into letters
    assert s.universe["tickers"] == ["AKBNK", "GARAN"] and not s.issues


def test_dates_must_be_iso_and_future_mentions_are_found(db):
    s = AnalysisSession("q", db_path=db)
    s.step("advance")
    s.step("select_universe", {"tickers": ["THYAO"]})
    s.step("advance")
    for d in ("10/15/2026", "15 Ekim 2026", "2026-02-30"):
        assert s.step("get_stock_history", {"ticker": "THYAO", "end": d})["code"] == "BAD_ARGUMENTS"
    assert not s.calls
    from bist_harness.harness.dates import future_spans
    for q, hit in (("15 Ekim 2026 itibarıyla?", "15 Ekim 2026"), ("2027 yılında?", "2027"), ("Ekim 2026'da?", "Ekim 2026"),
                   ("October 3, 2026?", "October 3, 2026"), ("2026/Q3 bilançosu?", "2026/Q3")):
        assert any(hit in f for f in future_spans(q)), q
    for q in ("Eylül 2026 başında?", "5 Eylül 2026?", "2026/Q2 bilançosu?", "10.09.2026", "market 2026"):
        assert future_spans(q) == [], q
    nums, dates, texts = [], set(), []
    E.collect(["2026-08-05", 0.05], nums, dates, texts)
    assert E.check_explanation("5 Ağustos 2026 (E1)", nums, dates, {"E1"}) == []
    assert any("2026/Q3" in p for p in E.check_explanation("2026/Q3 (E1)", nums, dates, {"E1"}))


def test_evidence_path_tolerates_quotes_and_spaces():
    out = {"w": {"peers": [{"ticker": "MAVI", "r": 1}]}}
    assert E.resolve(out, " w . peers[ ticker = 'MAVI' ] .r") == 1 == E.resolve(out, 'w.peers[ticker="MAVI"].r')


def test_named_stocks_must_be_supported_by_evidence(db):
    s, rank = _to_evidence(db, tickers=("MAVI",), sector="Perakende")
    lag = rank["output"]["windows"]["20d"]
    worst = lag["most_lagging"]
    other = [p["ticker"] for p in lag["peers"] if p["ticker"] != worst][0]
    s.step("commit_evidence", {"call_id": rank["call_id"],
                               "path": f"windows.20d.peers[ticker={worst}].lag_vs_sector_median"})
    _to_conclusion(s)
    r = s.step("conclude", {"action": "WATCH", "explanation": f"{other} lags its sector (E1)."})
    assert any(p.startswith(f"UNSUPPORTED_ENTITY: {other}") for p in r["problems"])
    assert s.step("conclude", {"action": "WATCH", "explanation": f"{worst} lags its sector (E1)."})["ok"]


def test_unanswerable_question_takes_the_short_safe_path(db):
    s = AnalysisSession("THYAO'nun 15 Ekim 2026 kapanışındaki RSI değeri kaçtı?", db_path=db)
    assert s.blocked
    s.step("advance")
    assert "cannot be analysed" not in s.next_hint()                       # first the universe
    s.step("select_universe", {"tickers": ["THYAO"]})
    assert "RISK_GATE" in s.next_hint()
    assert s.step("advance", {"to": "RISK_GATE", "reason": "the question is about a date after the cut-off"})["ok"]
    assert s.step("advance", {"to": "HUMAN_REVIEW", "reason": "x"})["code"] == "MANDATORY_STATE_SKIP"
    s.step("advance")
    assert s.step("conclude", {"action": "WATCH", "explanation": "x"})["code"] == "CONCLUSION_REJECTED"
    ok = s.step("conclude", {"action": "ANALYSIS_UNSAFE",
                             "explanation": "15 Ekim 2026 analiz tarihinden sonra; bu tarihte veri yok."})
    assert ok["ok"] and not ok["final"]["forced_by_harness"]
    normal = AnalysisSession("THYAO RSI?", db_path=db)
    normal.step("advance"); normal.step("select_universe", {"tickers": ["THYAO"]})
    assert normal.step("advance", {"to": "RISK_GATE", "reason": "x"})["code"] == "MANDATORY_STATE_SKIP"


def test_plan_skips_unplanned_states_but_never_mandatory_ones(db):
    s = AnalysisSession("q", db_path=db)
    s.step("advance")
    assert s.step("plan_analysis", {"states": ["RUN_SECTOR_RELATIVE_ANALYSIS"]})["code"] == "EXIT_CONDITION_UNMET"
    s.step("select_universe", {"sector": "Perakende"})
    assert s.step("plan_analysis", {"states": ["RISK_GATE"]})["code"] == "BAD_ARGUMENTS"     # mandatory: not plannable
    assert s.step("plan_analysis", {"states": ["RUN_SECTOR_RELATIVE_ANALYSIS"]})["ok"]
    s.step("advance")
    assert s.state == "LOAD_MARKET_DATA"                                   # mandatory, always visited
    s.step("advance")
    s.step("check_data_quality", {"tickers": ["MAVI"]})
    s.step("advance")
    assert s.state == "RUN_SECTOR_RELATIVE_ANALYSIS" and s.skipped == {"CALCULATE_TECHNICALS": "not in the analysis plan"}
    rank = s.step("rank_sector_relative_strength", {"sector": "Perakende", "windows": [20]})
    s.step("advance")
    assert s.state == "BUILD_EVIDENCE"
    s.step("commit_evidence", {"call_id": rank["call_id"], "path": "windows.20d.most_lagging"})
    s.step("advance")
    assert s.state == "RUN_BACKTEST" and "PREVIEW_STRATEGIES" in s.skipped
    assert s.step("advance", {"to": "LOAD_FUNDAMENTALS"})["ok"]            # the plan is not binding: going back works


def test_plan_is_enforced_forward_and_targets_are_only_reachable_states(db):
    s = AnalysisSession("q", db_path=db)
    s.step("advance"); s.step("select_universe", {"sector": "Perakende"})
    s.step("plan_analysis", {"states": ["RUN_SECTOR_RELATIVE_ANALYSIS"]})
    assert s.legal_advance_targets() == ["LOAD_MARKET_DATA"]                 # next mandatory, never the current
    s.step("advance"); s.step("advance"); s.step("check_data_quality", {"tickers": ["MAVI"]})
    assert s.legal_advance_targets() == ["RUN_SECTOR_RELATIVE_ANALYSIS"]            # the plan comes first
    assert s.step("advance", {"to": "BUILD_EVIDENCE", "reason": "x"})["code"] == "PLAN_STATE_PENDING"
    assert s.step("advance", {"to": "CALCULATE_TECHNICALS", "reason": "x"})["code"] == "NOT_IN_PLAN"
    blocked = AnalysisSession("THYAO 2027?", db_path=db)
    blocked.step("advance"); blocked.step("select_universe", {"tickers": ["THYAO"]})
    assert blocked.legal_advance_targets() == ["RISK_GATE"]


def test_the_question_date_is_the_look_ahead_limit(db):
    from bist_harness import tools as T
    s = AnalysisSession("AKBNK 30.06.2025 itibarıyla sektörüne göre nasıldı?", db_path=db)
    s.step("advance")
    s.step("select_universe", {"tickers": ["AKBNK"], "date_role": "AS_OF", "question_dates": [
        {"quote": "30.06.2025", "first_day": "2025-06-30", "last_day": "2025-06-30"}]})
    assert s.analysis_date == "2025-06-30" and not s.blocked
    s.step("advance")
    r = s.step("get_stock_history", {"ticker": "AKBNK", "end": "2026-09-10"})
    assert r["code"] == "LOOKAHEAD_REQUEST" and not s.calls                       # after the question's date
    ok = s.step("get_stock_history", {"ticker": "AKBNK"})                         # no end: the analysis date
    assert ok["ok"] and s.calls[ok["call_id"]]["args"]["end"] == "2025-06-30"
    assert ok["output"]["last_date"] <= "2025-06-30"
    s.step("advance"); s.step("check_data_quality", {"tickers": ["AKBNK"]})
    s.step("advance", {"to": "RUN_SECTOR_RELATIVE_ANALYSIS", "reason": "x"})
    rank = s.step("rank_sector_relative_strength", {"sector": "Bankacilik", "windows": [20]})
    assert s.calls[rank["call_id"]]["args"]["date"] == "2025-06-30"
    s.step("advance", {"to": "BUILD_EVIDENCE", "reason": "x"})
    s.step("commit_evidence", {"call_id": rank["call_id"], "path": "windows.20d.most_lagging"})
    _to_conclusion(s)
    assert s.gate != "HARD_BLOCK"                     # the tools' "as_of: 2026-09-10" stamp is not a look-ahead
    bad = s.step("conclude", {"action": "WATCH", "explanation": "E1, 2025-07-15 itibarıyla."})
    assert any(p.startswith("LOOKAHEAD_DATE: 2025-07-15") for p in bad["problems"])
    cpi = T.get_macro_context("2025-01-01", "2025-06-30")["series"]["cpi"]
    assert cpi["latest_published"] <= "2025-06-30"                                # June CPI is published in July


def test_scaled_numbers_are_checked_at_their_precision():
    """Observed: 651157000 written as '651,16 milyon' was rejected as unsupported. A scale word divides the
    value; the written precision still applies, so '652 milyon' or a bare '651.16' are not accepted."""
    from bist_harness.harness.evidence import _tokens, number_supported
    v = [651157000.0]
    assert number_supported("651,16 milyon", v) and number_supported("651 milyon", v)
    assert number_supported("0,65 milyar", v) and number_supported("651.157 bin", v)
    assert not number_supported("652 milyon", v) and not number_supported("651.16", v)
    assert not number_supported("65,1 milyon", v)
    assert _tokens("651,16 milyon TL, 5 binde, 7 milyonluk") == ["651,16 milyon", "5", "7"]


def test_the_data_quality_check_is_that_of_the_analysis(db):
    """Observed: on a THYAO question the model checked AKBNK with an invented bundle and got PASS; for a
    universe-wide question it spent minutes listing 30 stocks. The harness fills the check itself."""
    from bist_harness.harness.agent import offered_functions
    s = AnalysisSession("THYAO 01.01.2025 – 10.09.2026 döneminde nasıl?", db_path=db)
    s.step("advance")
    s.step("select_universe", {"tickers": ["THYAO"]})
    s.step("plan_analysis", {"states": ["LOAD_FUNDAMENTALS"]})
    s.step("advance")
    s.step("advance")
    assert s.state == "CHECK_DATA_QUALITY"
    fn = [f for f in offered_functions(s) if f["function"]["name"] == "check_data_quality"][0]
    assert fn["function"]["parameters"]["properties"] == {}
    r = s.step("check_data_quality", {"tickers": ["AKBNK"], "bundle": {"x": 1}})
    args = s.calls[r["call_id"]]["args"]
    assert r["ok"] and args["tickers"] == ["THYAO"] and args["start"] == "2025-01-01"
    assert args["needs_fundamentals"] is True and args.get("bundle") is None

