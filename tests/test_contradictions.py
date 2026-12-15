"""Orchestrator contradiction detection (doc section 20): every rule blocks when contradicted and allows when
supported; a contradicting call cannot be hidden by not committing it; notes never block."""

from bist_harness.harness import AnalysisSession
from bist_harness.harness.contradictions import find_contradictions

CU, TR, FU = "POTENTIAL_CATCH_UP_CANDIDATE", "TECHNICAL_REVERSAL_CANDIDATE", "FUNDAMENTAL_IMPROVEMENT_CANDIDATE"


def call(cid, tool, output, args=None):
    return {"call_id": cid, "tool": tool, "status": "ok", "args": args or {}, "output": output, "state": "X"}


def rank(strong=True, laggard=True):
    return {"windows": {"20d": {"sector_strong": strong, "peers": [{"ticker": "A", "is_laggard": laggard},
                                                                   {"ticker": "B", "is_laggard": False}]}}}


def catchup_bt(hit=0.6, n=20, hold=10, xu=0.1, pr=0.1):
    return {"spec": {"type": "sector_catchup"}, "hold_days": hold, "n_trades": n,
            "benchmark_difference_vs_xu100_base_cost": xu, "difference_vs_policy_rate_base_cost": pr,
            "catchup_study": {"horizons": {f"{hold}d": {"n_complete": n, "hit_rate_outperformed_peers": hit}}},
            "scenarios": {"base": {}}}


def fund_bt(win=0.7, avg=0.02, n=12):
    return {"spec": {"type": "fundamental_event"}, "n_trades": n,
            "scenarios": {"base": {"win_rate": win, "avg_trade_net_return": avg}}}


def tech_bt(win=0.6, avg=0.01, n=20):
    return {"spec": {"type": "technical_event"}, "n_trades": n, "scenarios": {"base": {"win_rate": win,
                                                                                       "avg_trade_net_return": avg}}}


def events(rate=0.6, n=12, strength=0.01, base=0.5, p=0.01):
    # base rate and binomial test as the tool reports them (2026-12-02); significant by default, so that the tests
    # here exercise the other candidate rules (test_feedback covers the edge rule)
    return {"event": "BB_LOWER_TOUCH", "conditions": {"ALL": {"n_complete": n, "success_rate_5d": rate,
                                                              "mean_strength_5d": strength, "base_rate_5d": base,
                                                              "binom_p_value_5d": p}}}


def fund(label="IMPROVING", mean=0.01):
    return {"quarters": {"columns": ["period", "label"], "rows": [["2026/Q1", "NOT_IMPROVING"], ["2026/Q2", label]]},
            "group_comparison": {"IMPROVING": {"abn_vs_xu100_5d": {"n": 3, "mean": mean}}}}


def blocking(calls):
    return {a: [f["rule"] for f in fs] for a, fs in find_contradictions(calls)["blocking"].items()}


def test_catch_up_supported_and_each_contradiction():
    ok = {"C1": call("C1", "rank_sector_relative_strength", rank()), "C2": call("C2", "run_backtest", catchup_bt())}
    assert CU not in blocking(ok)
    assert blocking({**ok, "C2": call("C2", "run_backtest", catchup_bt(hit=0.48))})[CU] == ["CATCHUP_NOT_SUPPORTED"]
    assert blocking({**ok, "C2": call("C2", "run_backtest", catchup_bt(n=3))})[CU] == ["CATCHUP_NOT_SUPPORTED"]
    assert blocking({**ok, "C1": call("C1", "rank_sector_relative_strength", rank(strong=False))})[CU] == \
        ["NO_LAGGARD_IN_STRONG_SECTOR"]
    weekday_only = {"C1": ok["C1"], "C2": call("C2", "run_backtest", {"spec": {"type": "weekday"}, "n_trades": 30})}
    assert blocking(weekday_only)[CU] == ["NO_CATCHUP_VERIFICATION"]               # wrong kind of verification
    two = {**ok, "C3": call("C3", "run_backtest", catchup_bt(hit=0.4))}
    assert CU not in blocking(two)                                                    # one supporting test suffices


def test_technical_reversal_rules():
    ok = {"C1": call("C1", "detect_reversal_events", events()), "C2": call("C2", "run_backtest", tech_bt())}
    assert TR not in blocking(ok)
    assert blocking({**ok, "C1": call("C1", "detect_reversal_events", events(rate=0.45))})[TR] == \
        ["REVERSAL_HISTORY_WEAK"]
    assert blocking({**ok, "C1": call("C1", "detect_reversal_events", events(strength=-0.01))})[TR] == \
        ["REVERSAL_HISTORY_WEAK"]
    assert blocking({**ok, "C2": call("C2", "run_backtest", tech_bt(avg=-0.002))})[TR] == \
        ["REVERSAL_BACKTEST_NOT_SUPPORTED"]
    variants = {"variants": [{"variant": "A", "n_trades": 30, "win_rate": 0.55, "cumulative_return": 0.1},
                             {"variant": "C", "n_trades": 1, "win_rate": 1.0, "cumulative_return": 0.2}]}
    assert TR not in blocking({**ok, "C2": call("C2", "run_backtest", variants)})
    variants["variants"][0]["win_rate"] = 0.45                                        # only a 1-trade variant wins
    assert blocking({**ok, "C2": call("C2", "run_backtest", variants)})[TR] == ["REVERSAL_BACKTEST_NOT_SUPPORTED"]


def test_fundamental_rules_and_notes_never_block():
    ok = {"C1": call("C1", "calculate_fundamental_change", fund()), "C9": call("C9", "run_backtest", fund_bt())}
    assert FU not in blocking(ok)
    # the improving-quarter rule is verified by its own backtest (doc sections 14, 18), like every candidate
    assert blocking({"C1": call("C1", "calculate_fundamental_change", fund())})[FU] == ["NO_FUNDAMENTAL_VERIFICATION"]
    assert blocking({**ok, "C9": call("C9", "run_backtest", fund_bt(win=0.4))})[FU] == \
        ["FUNDAMENTAL_BACKTEST_NOT_SUPPORTED"]
    assert blocking({**ok, "C1": call("C1", "calculate_fundamental_change", fund(label="UNDETERMINED"))})[FU] == \
        ["LATEST_QUARTER_NOT_IMPROVING"]
    notes = find_contradictions({"C1": call("C1", "calculate_fundamental_change", fund(mean=-0.02)),
                                 "C2": call("C2", "run_backtest", catchup_bt(xu=-0.3, pr=-0.5)),
                                 "C9": call("C9", "run_backtest", fund_bt())})
    assert {f["rule"] for f in notes["info"]} == {"IMPROVEMENT_NOT_REWARDED", "UNDERPERFORMED_XU100",
                                                  "BELOW_POLICY_RATE"}
    assert FU not in notes["blocking"]


LAG_A = {"tool": "rank_sector_relative_strength", "call_id": "C1", "args": {}, "meaning": "",
         "path": "windows.20d.peers[ticker=A].lag_vs_sector_median", "value": -0.08}


def _session_with(tmp_path, calls, evidence_tools):
    s = AnalysisSession("q", db_path=tmp_path / "c.db")
    s.calls = calls
    s.evidence = {f"E{i + 1}": {"tool": t, "call_id": "", "path": "", "value": 0, "args": {},
                                "meaning": ""} for i, t in enumerate(evidence_tools)}
    s.gate = "PASS"
    return s


def test_a_contradiction_cannot_be_hidden_by_not_committing_it(tmp_path):
    calls = {"C1": call("C1", "rank_sector_relative_strength", rank()),
             "C2": call("C2", "run_backtest", catchup_bt(hit=0.42))}
    s = _session_with(tmp_path, calls, ["rank_sector_relative_strength", "run_backtest"])
    assert CU not in s.legal_actions()
    s.state = "GENERATE_EXPLANATION"
    r = s.step("conclude", {"action": CU, "explanation": "x"})
    assert any(p.startswith("CONTRADICTION: CATCHUP_NOT_SUPPORTED") for p in r["problems"])
    assert "not possible: CATCHUP_NOT_SUPPORTED" in s.next_hint()


def test_real_catch_up_session_is_consistent_with_its_tool_outputs(tmp_path):
    s = AnalysisSession("Perakende?", db_path=tmp_path / "r.db")
    s.step("advance"); s.step("select_universe", {"sector": "Perakende"}); s.step("advance"); s.step("advance")
    s.step("check_data_quality", {"tickers": ["MAVI"]})
    s.step("advance", {"to": "RUN_SECTOR_RELATIVE_ANALYSIS", "reason": "x"})
    r = s.step("rank_sector_relative_strength", {"sector": "Perakende", "windows": [20]})
    s.step("advance", {"to": "BUILD_EVIDENCE", "reason": "x"})
    s.step("commit_evidence", {"call_id": r["call_id"], "path": "windows.20d.most_lagging"})
    s.step("advance", {"to": "RUN_BACKTEST", "reason": "x"})
    bt = s.step("run_backtest", {"strategy": {"type": "sector_catchup", "sector": "Perakende", "hold": 10},
                                 "walk_forward_folds": 0})
    s.step("commit_evidence", {"call_id": bt["call_id"],
                               "path": "catchup_study.horizons.10d.hit_rate_outperformed_peers"})
    s.step("advance")
    st = bt["output"]["catchup_study"]["horizons"]["10d"]
    w = r["output"]["windows"]["20d"]
    supported = st["hit_rate_outperformed_peers"] > 0.5 and st["n_complete"] >= 5 and w["sector_strong"] and \
        any(p["is_laggard"] for p in w["peers"])
    assert (CU in s.legal_actions()) == supported
    if not supported:
        assert CU in s.gate_report["contradictions"]["blocked_candidates"]


def test_a_forced_conclusion_is_never_a_training_example(tmp_path):
    from bist_harness.harness.agent import auto_review, run_agent
    from tests.test_agent import GOOD, Scripted
    bad = [("conclude", {"action": "WATCH", "explanation": "E1 ve 99,99 puan."})] * 3
    out = run_agent("Perakende?", Scripted(GOOD[:-1] + bad), db_path=tmp_path / "t.db", review_fn=auto_review(),
                    verbose=False)
    concl = [t for t in out["transcript"] if t["call"] and t["call"]["name"] == "conclude"]
    assert [t["code"] for t in concl] == ["CONCLUSION_REJECTED", "CONCLUSION_REJECTED", "FORCED_BY_HARNESS"]
    assert not any(t["train_ok"] for t in concl)


def test_committed_evidence_must_support_the_candidate(tmp_path):
    calls = {"C1": call("C1", "rank_sector_relative_strength", rank()),
             "C2": call("C2", "run_backtest", {**catchup_bt(hit=0.6), "catchup_study": {"horizons": {
                 "10d": {"n_complete": 20, "hit_rate_outperformed_peers": 0.6},
                 "20d": {"n_complete": 20, "hit_rate_outperformed_peers": 0.48}}}})}
    ev = lambda path, value: {"tool": "run_backtest", "call_id": "C2", "path": path, "value": value, "args": {},
                              "meaning": ""}
    s = _session_with(tmp_path, calls, [])
    s.evidence["E1"] = LAG_A
    s.evidence["E2"] = ev("catchup_study.horizons.20d.hit_rate_outperformed_peers", 0.48)   # the observed mistake
    assert CU not in s.legal_actions()
    assert "COMMITTED_EVIDENCE_DOES_NOT_SUPPORT" in [f["rule"] for f in s.contradictions()["blocking"][CU]]
    s.evidence["E3"] = ev("catchup_study.horizons.10d.hit_rate_outperformed_peers", 0.6)
    assert CU in s.legal_actions()
    s.evidence["E3"]["value"] = s.evidence["E3"]["value"]
    calls["C2"]["output"]["catchup_study"]["horizons"]["10d"]["n_complete"] = 3            # too few events
    assert CU not in s.legal_actions()


def test_fundamental_support_must_be_the_latest_quarter(tmp_path):
    calls = {"C1": call("C1", "calculate_fundamental_change", {"quarters": {"columns": ["period", "label"], "rows": [
        ["2026/Q1", "IMPROVING"], ["2026/Q2", "IMPROVING"]]}}), "C2": call("C2", "run_backtest", fund_bt())}
    s = _session_with(tmp_path, calls, [])
    old = {"tool": "calculate_fundamental_change", "call_id": "C1", "path": "quarters[period=2026/Q1].label",
           "value": "IMPROVING", "args": {}, "meaning": ""}
    verified = {"tool": "run_backtest", "call_id": "C2", "path": "scenarios.base.win_rate", "value": 0.7,
                "args": {}, "meaning": ""}
    s.evidence = {"E1": old, "E2": verified}
    assert FU not in s.legal_actions()                                       # an older quarter does not count
    s.evidence["E1"] = {**old, "path": "quarters[period=2026/Q2].label"}
    assert FU in s.legal_actions()


def _ev(cid, tool, path, value):
    return {"tool": tool, "call_id": cid, "path": path, "value": value, "args": {}, "meaning": ""}


def test_review_screen_shows_the_harness_meaning_of_each_value(tmp_path):
    """Observed: E5 = 13 (completed events) labelled by the model as 'failed cases'. Model labels are gone; the
    reviewer sees what each committed value is, built by the harness from the call and the path."""
    from bist_harness.harness.review import render
    from bist_harness.harness.store import load_bundle
    s = AnalysisSession("Perakende?", db_path=tmp_path / "v.db")
    s.step("advance"); s.step("select_universe", {"sector": "Perakende"}); s.step("advance"); s.step("advance")
    s.step("check_data_quality", {"tickers": ["MAVI"]})
    s.step("advance", {"to": "RUN_SECTOR_RELATIVE_ANALYSIS", "reason": "x"})
    r = s.step("rank_sector_relative_strength", {"sector": "Perakende", "windows": [20]})
    s.step("advance", {"to": "BUILD_EVIDENCE", "reason": "x"})
    s.step("commit_evidence", {"call_id": r["call_id"], "path": "windows.20d.sector_median_return"})
    s.conclusion = {"action": "WATCH", "explanation": "x"}
    text = render(s.final_output())          # the same renderer serves the live session and the review CLI
    assert "meaning: rank_sector_relative_strength(sector=Perakende): windows / 20d / sector median " \
           "return" in text
    stored = load_bundle(s.id, tmp_path / "v.db")["committed_evidence"][0]
    assert stored["meaning"] == s.evidence["E1"]["meaning"]                    # rebuilt from the decision log


def test_a_candidate_needs_its_historical_verification_committed(tmp_path):
    """Doc sections 18 and 25 (E7): the verification behind a candidate must be in the committed set, not only
    somewhere in the session. Observed: a reversal candidate whose only committed backtest value was n_trades."""
    calls = {"C1": call("C1", "detect_reversal_events", events()), "C2": call("C2", "run_backtest", tech_bt())}
    s = _session_with(tmp_path, calls, [])
    s.evidence = {"E1": _ev("C1", "detect_reversal_events", "conditions.ALL.success_rate_5d", 0.6),
                  "E2": _ev("C2", "run_backtest", "n_trades", 20)}
    assert TR not in s.legal_actions()
    assert [f["rule"] for f in s.contradictions()["blocking"][TR]] == ["VERIFICATION_NOT_COMMITTED"]
    s.evidence["E3"] = _ev("C2", "run_backtest", "scenarios.base.win_rate", 0.6)
    assert TR in s.legal_actions()
    s.evidence["E3"] = _ev("C2", "run_backtest", "scenarios.zero.win_rate", 0.6)      # before costs: not enough
    assert TR not in s.legal_actions()
    s.evidence["E3"] = _ev("C2", "run_backtest", "benchmark_difference_vs_xu100_base_cost", 0.1)
    assert TR in s.legal_actions()
    # the performance must come from a backtest that supports the rule, not from a failing one
    calls["C3"] = call("C3", "run_backtest", tech_bt(avg=-0.01))
    s.evidence["E3"] = _ev("C3", "run_backtest", "scenarios.base.win_rate", 0.6)
    assert TR not in s.legal_actions()
    # fundamental: the improving latest quarter alone is not enough; the backtest of the improving-quarter rule
    # must be committed, not an unrelated (technical) one
    calls["C4"] = call("C4", "calculate_fundamental_change", fund())
    calls["C5"] = call("C5", "run_backtest", fund_bt())
    s.evidence = {"E1": _ev("C4", "calculate_fundamental_change", "quarters[period=2026/Q2].label", "IMPROVING"),
                  "E3": _ev("C2", "run_backtest", "scenarios.base.win_rate", 0.6)}
    assert "VERIFICATION_NOT_COMMITTED" in [f["rule"] for f in s.contradictions()["blocking"][FU]]
    s.evidence["E2"] = _ev("C5", "run_backtest", "scenarios.base.win_rate", 0.7)
    assert FU in s.legal_actions()


# ----------------------------------------------------------------------------- the catch-up claim
def _catchup_session(tmp_path, windows, lag_path, focus=None, bt_window=None):
    calls = {"C1": call("C1", "rank_sector_relative_strength", {"windows": windows}),
             "C2": call("C2", "run_backtest", {**catchup_bt(hit=0.6),
                                               "spec": {"type": "sector_catchup",
                                                        **({"window": bt_window} if bt_window else {})}})}
    s = _session_with(tmp_path, calls, [])
    if focus:
        s.universe = {"tickers": focus, "sector_group": "X", "peers": ["A", "B"]}
    s.evidence = {"E1": {**LAG_A, "path": lag_path},
                  "E2": {"tool": "run_backtest", "call_id": "C2", "args": {}, "meaning": "",
                         "path": "catchup_study.horizons.10d.hit_rate_outperformed_peers", "value": 0.6}}
    return s


def _w(strong, laggard):
    return {"sector_strong": strong, "peers": [{"ticker": "A", "is_laggard": laggard}, {"ticker": "B", "is_laggard": False}]}


def _rules(s):
    return [f["rule"] for f in s.contradictions()["blocking"].get(CU, [])]


def test_catch_up_is_judged_on_the_committed_window(tmp_path):
    """Observed: a laggard in the 60-day window let the candidate pass for a 20-day question. The claim is the
    window of the committed lag: there the sector must be strong and the stock a laggard."""
    windows = {"20d": _w(False, True), "60d": _w(True, True)}
    s = _catchup_session(tmp_path, windows, "windows.20d.peers[ticker=A].lag_vs_sector_median")
    assert CU not in s.legal_actions() and "CATCHUP_SITUATION_NOT_COMMITTED" in _rules(s)
    s = _catchup_session(tmp_path, windows, "windows.60d.peers[ticker=A].lag_vs_sector_median", bt_window=60)
    assert CU in s.legal_actions()


def test_catch_up_stock_must_be_a_stock_of_the_analysis(tmp_path):
    windows = {"20d": _w(True, True)}
    s = _catchup_session(tmp_path, windows, "windows.20d.peers[ticker=A].lag_vs_sector_median", focus=["B"])
    assert CU not in s.legal_actions() and "CATCHUP_SITUATION_NOT_COMMITTED" in _rules(s)
    s = _catchup_session(tmp_path, windows, "windows.20d.peers[ticker=A].lag_vs_sector_median", focus=["A", "B"])
    assert CU in s.legal_actions()


def test_catch_up_backtest_must_test_the_committed_window(tmp_path):
    windows = {"20d": _w(True, True)}
    s = _catchup_session(tmp_path, windows, "windows.20d.peers[ticker=A].lag_vs_sector_median", bt_window=60)
    assert CU not in s.legal_actions() and "CATCHUP_WINDOW_MISMATCH" in _rules(s)


def test_a_universe_wide_lag_is_judged_on_the_stocks_own_sector(tmp_path):
    """With ALL_SECTORS each stock carries its own sector's strength; the window has none of its own."""
    windows = {"20d": {"peers": [{"ticker": "A", "is_laggard": True, "sector_strong": True},
                                 {"ticker": "B", "is_laggard": True, "sector_strong": False}]}}
    s = _catchup_session(tmp_path, windows, "windows.20d.peers[ticker=A].lag_vs_sector_median")
    assert CU in s.legal_actions()
    s = _catchup_session(tmp_path, windows, "windows.20d.peers[ticker=B].lag_vs_sector_median")
    assert CU not in s.legal_actions() and "CATCHUP_SITUATION_NOT_COMMITTED" in _rules(s)

