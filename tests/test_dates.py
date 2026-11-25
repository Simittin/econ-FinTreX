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
    end = [f for f in offered_functions(s) if f["function"]["name"] == "select_universe"][0]
    enum = end["function"]["parameters"]["properties"]["end"].get("enum")
    r = s.step("select_universe", args)
    return s, r, enum


def test_since_question_reads_the_date_as_the_start(tmp_path):
    s, r, enum = _select(tmp_path, "01.01.2025'ten beri ASELS kaç kez alt Bollinger bandına dokundu?",
                         tickers=["ASELS"], end=AS_OF)
    assert enum == ["2025-01-01", AS_OF]
    assert r["ok"] and s.analysis_date == AS_OF and s.period == {"start": "2025-01-01", "end": AS_OF}
    assert "START" in r["detail"]
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    t = s.call_tool("detect_reversal_events", {"ticker": "ASELS", "start": "2025-01-01"})
    assert t["code"] == "OK"                                          # data after 01.01.2025 is not look-ahead


def test_as_of_question_keeps_its_date(tmp_path):
    s, r, enum = _select(tmp_path, "31.03.2025 itibarıyla AKBNK sektörünün gerisinde mi?", tickers=["AKBNK"],
                         end="2025-03-31")
    assert enum == ["2025-03-31", AS_OF] and s.analysis_date == "2025-03-31" and s.period["end"] == "2025-03-31"
    s.state = "RUN_SECTOR_RELATIVE_ANALYSIS"
    t = s.call_tool("rank_sector_relative_strength", {"sector": "Bankacılık", "date": "2025-06-30"})
    assert t["code"] == "LOOKAHEAD_REQUEST"                           # nothing after the question's date


def test_an_end_that_is_no_reading_of_the_question_is_refused(tmp_path):
    s, r, _ = _select(tmp_path, "31.03.2025 itibarıyla AKBNK geride mi?", tickers=["AKBNK"], end="2025-12-31")
    assert r["code"] == "BAD_ARGUMENTS" and "2025-03-31" in r["detail"] and s.universe is None


def test_ambiguous_day_month_order_is_chosen_and_the_future_reading_is_unsafe(tmp_path):
    q = "As of 9/10/2026, is THYAO lagging its sector?"
    s, r, enum = _select(tmp_path, q, tickers=["THYAO"], end="2026-09-10")
    assert enum == ["2026-09-10", "2026-10-09"] and r["ok"] and not s.blocked
    s, r, _ = _select(tmp_path, q, tickers=["THYAO"], end="2026-10-09")
    assert s.blocked and any(i["code"] == "LOOKAHEAD_DATE_AFTER_AS_OF" for i in s.issues)


def test_questions_without_choice_are_unchanged(tmp_path):
    s, r, enum = _select(tmp_path, "THYAO sektörünün gerisinde mi?", tickers=["THYAO"])
    assert enum is None and s.analysis_date == AS_OF
    q = "THYAO'da 01.01.2024 – 31.12.2025 ve 01.01.2026 – 10.09.2026 dönemlerinde örüntü var mı?"
    s, r, enum = _select(tmp_path, q, tickers=["THYAO"], end="2025-12-31")
    assert enum is None and s.analysis_date == AS_OF
