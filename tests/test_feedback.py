"""Instructor feedback of 2026-12-02 on the live questions (KRDMD lower-band touches with RSI, PGSUS negative RSI
divergence): base rates, condition subsets in one unit, divergence detection, labels, unsupported analyses and
the context of a label."""
from bist_harness import tools as T
from bist_harness.harness import AnalysisSession
from bist_harness.harness import evidence as E

PERIOD = {"start": "2024-01-01", "end": "2026-09-10"}


def test_event_statistics_have_a_base_rate_a_test_and_20_days():
    o = T.detect_reversal_events("KRDMD", event="BB_LOWER_TOUCH", conditions=["RSI_BELOW_30", "RSI_LOCAL_LOW"],
                                 **PERIOD)
    a = o["conditions"]["ALL"]
    assert 0 < a["base_rate_5d"] < 1 and a["binom_p_value_5d"] is not None
    assert abs(a["edge_vs_base_5d"] - (a["success_rate_5d"] - a["base_rate_5d"])) < 1e-3
    assert set(a["horizons"]) == {"1d", "3d", "5d", "10d", "20d"} and a["success_rate_20d"] is not None
    assert "5 trading days" not in o["success_rule"] and "close h trading days after" in o["success_rule"]
    # the episodes are listed with their forward returns
    assert len(o["episodes"]["rows"]) == o["n_episodes"] and "fwd_ret_20d" in o["episodes"]["columns"]


def test_condition_subsets_are_episodes_of_all_and_never_larger():
    """A subset is the episodes in which the condition holds on any event day, counted like ALL."""
    o = T.detect_reversal_events("KRDMD", event="BB_LOWER_TOUCH", conditions=["RSI_BELOW_30", "RSI_LOCAL_LOW"],
                                 **PERIOD)
    c = o["conditions"]
    for name in ("RSI_BELOW_30", "RSI_LOCAL_LOW"):
        assert c[name]["n_complete"] <= c["ALL"]["n_complete"]
        assert c[name]["success_5d"] <= c[name]["n_complete"]
    # RSI crossed 30 on later touch days of three episodes (a first-day reading found only one)
    assert c["RSI_BELOW_30"]["n_complete"] == 3


def test_negative_divergence_follows_its_definition_without_look_ahead():
    o = T.detect_reversal_events("PGSUS", event="RSI_BEARISH_DIVERGENCE", **PERIOD)
    cols = o["candidates"]["columns"]
    rows = [dict(zip(cols, r)) for r in o["candidates"]["rows"]]
    assert rows and o["expected_direction"] == "DOWN" and len(rows) == o["n_event_days"]
    for r in rows:
        assert r["pivot2_price"] >= r["pivot1_price"] * 0.98 - 1e-6
        assert r["pivot2_rsi"] <= r["pivot1_rsi"] - 3 + 1e-6
        assert r["signal_date"] > r["pivot2_date"]
    assert {"pivot_window", "price_rule", "rsi_rule", "signal_day"} <= set(o["definition"])
    # the March 2025 top: RSI also made a higher high, so it is no negative divergence
    assert not any(r["pivot2_date"].startswith("2025-03") for r in rows)
    # no look-ahead: a study ending earlier finds the same signals up to its end
    early = T.detect_reversal_events("PGSUS", event="RSI_BEARISH_DIVERGENCE", start="2024-01-01", end="2025-06-30")
    upto = [r for r in o["episode_dates"] if r <= "2025-06-30"]
    assert early["episode_dates"] == upto


def test_an_event_count_cannot_be_written_as_successes():
    ev = {"E6": {"path": "conditions.RSI_LOCAL_LOW.n_complete", "value": "10"},
          "E2": {"path": "conditions.ALL.success_5d", "value": "9"}}
    bad = "RSI dibi ile birlikte beklenen yönde hareket eden olay sayısı: 10 (E6)."
    assert E.check_labels(bad, ev) and "success_5d" in E.check_labels(bad, ev)[0]
    good = ("RSI dibi ile birlikte gerçekleşen olay sayısı: 10 (E6). Tüm olaylarda 5 gün içinde beklenen yönde "
            "hareket eden olay sayısı: 9 (E2).")
    assert E.check_labels(good, ev) == []
    base = {"E8": {"path": "conditions.ALL.horizons.1d.base_rate", "value": "0.5261"}}
    assert E.check_labels("Tüm olaylarda 1 günde baz maliyet: %52,61 (E8).", base)
    assert E.check_labels("Tüm olaylarda 1 günlük temel oran: %52,61 (E8).", base) == []


def test_a_divergence_question_without_a_divergence_analysis_can_only_be_investigated(tmp_path):
    q = ("PGSUS'ta 01.01.2024 – 10.09.2026 döneminde negatif RSI uyumsuzluğu adaylarını tespit et. Her aday "
         "olaydan sonraki 20 işlem günü getirisi nedir?")
    s = AnalysisSession(q, db_path=tmp_path / "d.db")
    s.step("advance")
    assert s.step("select_universe", {"tickers": ["PGSUS"]})["ok"]
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    assert s.unmet_capabilities() and set(s.legal_actions()) <= {"INVESTIGATE", "ANALYSIS_UNSAFE"}
    assert s.decision_context()["not_analysed"]
    # an analysis of another event does not answer it (and is refused)
    assert s.call_tool("detect_reversal_events", {"ticker": "PGSUS", "event": "RSI_TROUGH"})["code"] == "BAD_ARGUMENTS"
    assert s.unmet_capabilities()
    assert s.call_tool("detect_reversal_events", {"ticker": "PGSUS", "event": "RSI_BEARISH_DIVERGENCE"})["ok"]
    assert s.unmet_capabilities() == [] and "REJECT_SIGNAL" in s.legal_actions()


def test_every_event_family_has_question_terms():
    """The terms table covers every event, so the rule is the same for every event (not only the ones asked)."""
    import re
    from bist_harness.events import EVENT_FAMILIES, EVENT_TERMS
    assert set(EVENT_TERMS) == set(EVENT_FAMILIES)
    examples = {"BB_UPPER_TOUCH": "üst Bollinger bandına dokunuşlar", "RSI_PEAK": "RSI tepe dönüşü olayları",
                "SR_SUPPORT_TOUCH": "destek seviyesine dokunuldu", "SUPERTREND_FLIP_UP": "Supertrend yukarı döndü",
                "RSI_BULLISH_DIVERGENCE": "pozitif RSI uyumsuzluğu", "KAMA_CROSS_UP": "fiyat KAMA'yı kesti"}
    for event, text in examples.items():
        assert re.search(EVENT_TERMS[event], text, re.IGNORECASE), (event, text)
    # an indicator used as a condition does not name an event
    assert not re.search(EVENT_TERMS["SUPERTREND_FLIP_DOWN"], "Supertrend düşüş yönündeyken", re.IGNORECASE)
    assert not re.search(EVENT_TERMS["RSI_TROUGH"], "RSI yerel dipteyken", re.IGNORECASE)


def test_the_event_the_question_names_is_the_event_analysed(tmp_path):
    """Observed (live test): 'RSI(14) <= 30 and a lower Bollinger touch' analysed as RSI troughs and as a bullish
    divergence; 'negative RSI divergence' analysed as RSI troughs."""
    from bist_harness.harness.agent import offered_functions
    q = ("KRDMD'de 01.01.2024 – 10.09.2026 döneminde RSI(14)'ün 30'a indiği ya da altına düştüğü ve fiyatın alt "
         "Bollinger bandına dokunduğu olayları listele.")
    s = AnalysisSession(q, db_path=tmp_path / "d.db")
    s.step("advance")
    assert s.step("select_universe", {"tickers": ["KRDMD"]})["ok"]
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    fn = [f for f in offered_functions(s) if f["function"]["name"] == "detect_reversal_events"][0]["function"]
    assert fn["parameters"]["properties"]["event"]["enum"] == ["BB_LOWER_TOUCH"]
    r = s.call_tool("detect_reversal_events", {"ticker": "KRDMD", "event": "RSI_TROUGH"})
    assert r["code"] == "BAD_ARGUMENTS" and "BB_LOWER_TOUCH" in r["detail"]
    assert s.call_tool("detect_reversal_events", {"ticker": "KRDMD", "event": "BB_LOWER_TOUCH",
                                                  "conditions": ["RSI_BELOW_30"]})["ok"]
    # the same event in a technical-event backtest (observed: asked 8 times for another event, then aborted)
    s.state = "RUN_BACKTEST"
    bt = [f for f in offered_functions(s) if f["function"]["name"] == "run_backtest"][0]["function"]
    alts = bt["parameters"]["properties"]["strategy"]["anyOf"]
    assert [a["properties"]["event"]["enum"] for a in alts
            if a["properties"]["type"]["const"] == "technical_event"] == [["BB_LOWER_TOUCH"]]
    neg = AnalysisSession("PGSUS'ta negatif RSI uyumsuzluğu adaylarını bul", db_path=tmp_path / "d.db")
    assert neg.question_events() == {"RSI_BEARISH_DIVERGENCE"}
    assert AnalysisSession("FROTO'da RSI kaç kez döndü?", db_path=tmp_path / "d.db").question_events() == set()


def test_a_threshold_in_a_condition_name_may_be_quoted():
    ev = {"E1": {"path": "conditions.RSI_BELOW_30.n_complete", "value": "3",
                 "args": {"conditions": ["RSI_BELOW_30"]}}}
    nums, dates, texts = [], set(), []
    E.collect([[e["value"], e["path"], e["args"]] for e in ev.values()], nums, dates, texts)
    assert 30.0 in nums and 3.0 in nums
    nums2 = []                                                    # a horizon suffix ('_20d') is not a threshold
    E.collect("abn_vs_xu100_20d", nums2, set(), [])
    assert 20.0 not in nums2


def test_a_long_only_backtest_of_a_downward_event_says_what_its_win_rate_means():
    down = T.run_backtest({"type": "technical_event", "event": "RSI_BEARISH_DIVERGENCE", "tickers": ["PGSUS"],
                           "hold": 20}, **PERIOD)
    assert down["position"] == "LONG" and "signal failed" in down["position_note"]
    assert any(w.startswith("LONG_ONLY_ON_DOWNWARD_EVENT") for w in down["warnings"])
    up = T.run_backtest({"type": "technical_event", "event": "BB_LOWER_TOUCH", "tickers": ["KRDMD"], "hold": 5},
                        **PERIOD)
    assert up["position"] == "LONG" and "position_note" not in up


def test_conditions_that_exclude_each_other_are_refused():
    assert "RSI_BELOW_30 & RSI_ABOVE_70" not in T.condition_names()
    o = T.detect_reversal_events("KRDMD", event="BB_LOWER_TOUCH", conditions=["RSI_BELOW_30 & RSI_ABOVE_70"],
                                 **PERIOD)
    assert "cannot hold on the same day" in o["error"]


def test_a_candidate_needs_an_edge_over_the_base_rate(tmp_path):
    """KRDMD lower-band touches: 60% success against a 53% base rate (binomial p ~0.8) is no edge."""
    s = AnalysisSession("KRDMD alt Bollinger bandı dokunuşları", db_path=tmp_path / "d.db")
    s.step("advance")
    assert s.step("select_universe", {"tickers": ["KRDMD"]})["ok"]
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    assert s.call_tool("detect_reversal_events", {"ticker": "KRDMD", "event": "BB_LOWER_TOUCH"})["ok"]
    assert s.candidate_edge_problems() and "TECHNICAL_REVERSAL_CANDIDATE" not in s.legal_actions()
    assert s.decision_context()["no_candidate_because"]


def test_the_label_comes_with_its_context(tmp_path):
    s = AnalysisSession("KRDMD alt Bollinger bandı dokunuşları", db_path=tmp_path / "d.db")
    s.step("advance")
    assert s.step("select_universe", {"tickers": ["KRDMD"]})["ok"]
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    assert s.call_tool("detect_reversal_events", {"ticker": "KRDMD", "event": "BB_LOWER_TOUCH"})["ok"]
    s.state = "RUN_BACKTEST"
    assert s.call_tool("run_backtest", {"strategy": {"type": "technical_event", "event": "BB_LOWER_TOUCH",
                                                     "tickers": ["KRDMD"], "hold": 5}})["ok"]
    ctx = s.decision_context()
    bt, ev = ctx["backtest"], ctx["events"]
    assert "enter open t+1" in bt["rule"] and bt["hold_days"] == 5
    assert bt["stocks_buy_and_hold"] is not None and bt["xu100_buy_and_hold"] is not None
    assert bt["difference_vs_xu100"] is not None
    assert ev["base_rate_5d"] is not None and ev["binom_p_value_5d"] is not None and "not_analysed" not in ctx
