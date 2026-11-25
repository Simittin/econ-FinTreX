"""The analysis date is read from the question's dates; when a date has several readings the model chooses.

Observed: '01.01.2025'ten beri' was read as 'as of 01.01.2025' and every later price was refused; an English
question's '9/10/2026' was read as 9 October and the question was refused as asking about the future; a date
followed by a suffix without apostrophe ('01.01.2025ten') was not read at all.
"""
from bist_harness import config
from bist_harness.harness import AnalysisSession
from bist_harness.harness import evidence as E
from bist_harness.harness.agent import offered_functions

AS_OF = config.AS_OF


def test_the_model_chooses_the_role_of_the_date():
    assert E.date_reading_options("01.01.2025'ten beri kaç dokunuş?") == ["AS_OF 2025-01-01", "SINCE 2025-01-01"]
    assert E.date_reading_options("As of 9/10/2026 is THYAO lagging?") == ["AS_OF 2026-10-09", "AS_OF 2026-09-10"]
    assert E.date_reading_options("01.01.2024 – 31.12.2025 ve 01.01.2026 – 10.09.2026") == [f"AS_OF {AS_OF}"]
    assert E.reading_dates("SINCE 2025-01-01") == ("2025-01-01", AS_OF)
    assert E.reading_dates("AS_OF 2025-03-31") == (None, "2025-03-31")


def test_readings_of_the_question_dates():
    assert E.analysis_date_readings("31.03.2025 itibarıyla geride mi?") == ["2025-03-31", AS_OF]
    assert E.analysis_date_readings("01.01.2025ten beri kaç dokunuş?") == ["2025-01-01", AS_OF]
    assert E.analysis_date_readings("As of 9/10/2026 is THYAO lagging?") == ["2026-09-10", "2026-10-09"]
    assert E.analysis_date_readings("13/02/2025 tarihinden beri") == ["2025-02-13", AS_OF]   # 13 is no month
    # a period: its latest date, one reading
    assert E.analysis_date_readings("01.01.2024 – 31.12.2025 ve 01.01.2026 – 10.09.2026") == [AS_OF]
    assert E.analysis_date_readings(f"Bugün {AS_OF[8:]}.{AS_OF[5:7]}.{AS_OF[:4]}") == [AS_OF]
    assert E.analysis_date_readings("THYAO geride mi?") == []
    assert E.date_mentions("31.02.2025") == []                                        # not a calendar day


def test_a_date_after_the_data_in_every_reading_is_the_future_in_one_reading_it_is_not():
    assert E.future_mentions("15.10.2026 itibarıyla") == ["2026-10-15"]
    assert E.future_mentions("As of 9/10/2026") == []                         # September 10 is a valid reading
    assert E.check_explanation("As of 9/10/2026 (E1).", [], {AS_OF}, {"E1"}) == []


def _select(tmp_path, q, **args):
    s = AnalysisSession(q, db_path=tmp_path / "d.db")
    s.step("advance")
    fn = [f for f in offered_functions(s) if f["function"]["name"] == "select_universe"][0]
    props = fn["function"]["parameters"]["properties"]
    enum = props["date_reading"]["enum"] if "date_reading" in props else None
    assert ("end" in props) == (enum is None)                 # with readings, the model gives the role, not an end
    r = s.step("select_universe", args)
    return s, r, enum


def test_since_question_reads_the_date_as_the_start(tmp_path):
    s, r, enum = _select(tmp_path, "01.01.2025'ten beri ASELS kaç kez alt Bollinger bandına dokundu?",
                         tickers=["ASELS"], date_reading="SINCE 2025-01-01")
    assert enum == ["AS_OF 2025-01-01", "SINCE 2025-01-01"]
    assert r["ok"] and s.analysis_date == AS_OF and s.period == {"start": "2025-01-01", "end": AS_OF}
    assert "START" in r["detail"]
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    t = s.call_tool("detect_reversal_events", {"ticker": "ASELS", "start": "2025-01-01"})
    assert t["code"] == "OK"                                          # data after 01.01.2025 is not look-ahead


def test_as_of_question_keeps_its_date(tmp_path):
    s, r, enum = _select(tmp_path, "31.03.2025 itibarıyla AKBNK sektörünün gerisinde mi?", tickers=["AKBNK"],
                         date_reading="AS_OF 2025-03-31")
    assert enum == ["AS_OF 2025-03-31", "SINCE 2025-03-31"] and s.analysis_date == "2025-03-31" \
        and s.period["end"] == "2025-03-31"
    s.state = "RUN_SECTOR_RELATIVE_ANALYSIS"
    t = s.call_tool("rank_sector_relative_strength", {"sector": "Bankacılık", "date": "2025-06-30"})
    assert t["code"] == "LOOKAHEAD_REQUEST"                           # nothing after the question's date


def test_an_end_that_is_no_reading_of_the_question_is_refused(tmp_path):
    s, r, _ = _select(tmp_path, "31.03.2025 itibarıyla AKBNK geride mi?", tickers=["AKBNK"], end="2025-12-31")
    assert r["code"] == "BAD_ARGUMENTS" and "2025-03-31" in r["detail"] and s.universe is None
    s, r, _ = _select(tmp_path, "31.03.2025 itibarıyla AKBNK geride mi?", tickers=["AKBNK"],
                      date_reading="SINCE 2024-01-01")
    assert r["code"] == "BAD_ARGUMENTS" and s.universe is None
    # a caller giving `end` (MCP, scripts) gets the reading with that end
    s, r, _ = _select(tmp_path, "01.01.2025'ten beri ASELS?", tickers=["ASELS"], end=AS_OF)
    assert r["ok"] and s.period == {"start": "2025-01-01", "end": AS_OF}


def test_ambiguous_day_month_order_is_chosen_and_the_future_reading_is_unsafe(tmp_path):
    q = "As of 9/10/2026, is THYAO lagging its sector?"
    s, r, enum = _select(tmp_path, q, tickers=["THYAO"], date_reading="AS_OF 2026-09-10")
    assert enum == ["AS_OF 2026-10-09", "AS_OF 2026-09-10"] and r["ok"] and not s.blocked
    s, r, _ = _select(tmp_path, q, tickers=["THYAO"], date_reading="AS_OF 2026-10-09")
    assert s.blocked and any(i["code"] == "LOOKAHEAD_DATE_AFTER_AS_OF" for i in s.issues)


def test_questions_without_choice_are_unchanged(tmp_path):
    s, r, enum = _select(tmp_path, "THYAO sektörünün gerisinde mi?", tickers=["THYAO"])
    assert enum is None and s.analysis_date == AS_OF
    q = "THYAO'da 01.01.2024 – 31.12.2025 ve 01.01.2026 – 10.09.2026 dönemlerinde örüntü var mı?"
    s, r, enum = _select(tmp_path, q, tickers=["THYAO"], end="2025-12-31")
    assert enum is None and s.analysis_date == AS_OF



def test_each_number_comes_from_the_evidence_cited_in_its_sentence():
    """Observed: 'Bu dokunuşların 4'ünde fiyat yükseldi (E10)' with E10 = 7 (the number of complete events)."""
    ev = {"E9": {"value": 4, "path": "conditions.ALL.success_5d", "args": {}},
          "E10": {"value": 7, "path": "conditions.ALL.n_complete", "args": {}},
          "E8": {"value": 0.5714, "path": "conditions.ALL.success_rate_5d", "args": {}}}
    q = "ASELS'te kaç kez dokunuldu ve kaçında fiyat yükseldi?"

    def sup(t):
        return E.number_supported(t, [4, 7, 0.5714])
    assert E.check_citations("7 olayın 4'ünde fiyat yükseldi (E10, E9).", ev, q, sup) == []
    assert E.check_citations("Başarı oranı %57,14 (E8).", ev, q, sup) == []
    bad = E.check_citations("Bu dokunuşların 4'ünde fiyat yükseldi (E10).", ev, q, sup)
    assert bad and bad[0].startswith("CITATION_MISMATCH: 4")
    assert E.check_citations("Başarı oranı %57,14.", ev, q, sup)[0].startswith("CITATION_MISMATCH")
    # a number the question itself gives may be repeated without a citation
    assert E.check_citations("Soru 5 günlük yükselişi soruyor.", ev, "5 gün içinde yükseldi mi?", sup) == []


# ----------------------------------------------------------------------------- the date range of a tool call
Q3 = ("ASELS'te 01.01.2024 – 10.09.2026 döneminde kaç kez alt Bollinger bandına dokunuldu? Bunların kaçında fiyat "
      "5 gün içinde yükseldi?")


def _in(tmp_path, q, state, **select):
    s = AnalysisSession(q, db_path=tmp_path / "t.db")
    s.step("advance")
    assert s.step("select_universe", select)["ok"]
    s.state = state
    return s


def test_a_question_that_names_its_period_fixes_the_dates_of_the_calls(tmp_path):
    """The evaluation checks 'the right date range': a '01.01.2024 – 10.09.2026' study starts on 01.01.2024."""
    s = _in(tmp_path, Q3, "RUN_PATTERN_AND_REVERSAL_ANALYSIS", tickers=["ASELS"])
    assert s.tool_dates == ["2024-01-01", AS_OF]
    fns = {f["function"]["name"]: f for f in offered_functions(s)}
    assert fns["detect_reversal_events"]["function"]["parameters"]["properties"]["start"]["enum"] == s.tool_dates
    r = s.call_tool("detect_reversal_events", {"ticker": "ASELS", "start": "2025-01-01"})
    assert r["code"] == "BAD_ARGUMENTS" and "2024-01-01" in r["detail"]
    r = s.call_tool("detect_reversal_events", {"ticker": "ASELS"})           # left out: the question's period
    assert r["code"] == "OK" and s.calls[r["call_id"]]["args"]["start"] == "2024-01-01"
    assert s.calls[r["call_id"]]["args"]["end"] == AS_OF


def test_a_since_question_starts_its_calls_on_the_date(tmp_path):
    s = _in(tmp_path, "01.01.2025'ten beri ASELS'te kaç kez alt banda dokunuldu?", "RUN_PATTERN_AND_REVERSAL_ANALYSIS",
            tickers=["ASELS"], date_reading="SINCE 2025-01-01")
    assert s.tool_dates == ["2025-01-01", AS_OF]
    r = s.call_tool("detect_reversal_events", {"ticker": "ASELS"})
    assert r["code"] == "OK" and s.calls[r["call_id"]]["args"]["start"] == "2025-01-01"


def test_in_and_out_of_sample_dates_come_from_the_question(tmp_path):
    q = "THYAO'da 01.01.2024 – 31.12.2025 döneminde örüntü var mı? 01.01.2026 – 10.09.2026 döneminde devam ediyor mu?"
    s = _in(tmp_path, q, "RUN_PATTERN_AND_REVERSAL_ANALYSIS", tickers=["THYAO"])
    assert s.tool_dates == ["2024-01-01", "2025-12-31", "2026-01-01", AS_OF]
    ok = s.call_tool("test_weekday_pattern", {"ticker": "THYAO", "pattern": "MON- => FRI+",
                                              "in_sample_start": "2024-01-01", "in_sample_end": "2025-12-31",
                                              "out_sample_start": "2026-01-01", "out_sample_end": AS_OF})
    assert ok["code"] == "OK"
    bad = s.call_tool("test_weekday_pattern", {"ticker": "THYAO", "pattern": "MON- => FRI+",
                                               "in_sample_start": "2024-01-01", "in_sample_end": "2025-06-30"})
    assert bad["code"] == "BAD_ARGUMENTS"


def test_an_as_of_question_or_no_date_leaves_the_start_free(tmp_path):
    """'31.03.2025 itibarıyla son 6 ayda' gives no start date: a relative period must stay possible."""
    s = _in(tmp_path, "31.03.2025 itibarıyla son 6 ayda AKBNK nasıl?", "LOAD_MARKET_DATA", tickers=["AKBNK"],
            date_reading="AS_OF 2025-03-31")
    assert s.tool_dates is None
    assert s.call_tool("get_stock_history", {"ticker": "AKBNK", "start": "2024-10-01"})["code"] == "OK"
    n = _in(tmp_path, "THYAO son 20 günde geride mi?", "LOAD_MARKET_DATA", tickers=["THYAO"])
    assert n.tool_dates is None


def test_numbers_of_a_shown_warning_may_be_quoted():
    """Observed: 'fewer than 10 trades in folds starting 2025-08-12', quoted from a warning the model was shown
    under its call, was refused as an unsupported number."""
    ev = {"E1": {"value": -0.07, "path": "scenarios.base.cumulative_return", "args": {}}}
    notes = {"E1": ["walk_forward: fewer than 10 trades in folds starting ['2025-08-12']"]}

    def sup(t):
        return E.number_supported(t, [-0.07, 10])
    ok = "Getiri %-7 oldu (E1); dilimlerde 10'dan az işlem var (E1)."
    assert E.check_citations(ok, ev, "q", sup, notes) == []
    assert E.check_citations(ok, ev, "q", sup, {}) != []
