"""The question's dates: read by the model, verified by the harness, and the source of every date range.

The harness does not read dates with formats or month names written by hand (harness/dates.py): it finds the
date-like places of a question (three numbers with one separator, a CLDR month name next to a number, a 4-digit
year), requires the model to declare each of them, and checks every declaration against what is written.
Observed before: 'since 01.01.2025' read as 'as of'; '9/10/2026' read as 9 October; '31.03.25', '01-01-2024' and
'Haziran 2025 itibarıyla' not read at all (the analysis date stayed 10.09.2026: later data could be used).
"""
from bist_harness import config
from bist_harness.harness import AnalysisSession
from bist_harness.harness import dates as D
from bist_harness.harness.agent import offered_functions

AS_OF = config.AS_OF


def spans(text):
    return [(s.text, s.readings) for s in D.date_spans(text)]


# ----------------------------------------------------------------------------- where the dates are
def test_date_like_places_are_found_without_a_list_of_formats():
    assert spans("01.01.2024 – 10.09.2026") == [("01.01.2024", [("2024-01-01", "2024-01-01")]),
                                                 ("10.09.2026", [("2026-09-10", "2026-09-10")])]
    for text, day in [("31.03.25 itibarıyla", "2025-03-31"), ("01-01-2024 ile", "2024-01-01"),
                      ("2024/01/01", "2024-01-01"), ("01.01.2025ten beri", "2025-01-01"), ("2025-06-30", "2025-06-30"),
                      ("10 Eylül 2025", "2025-09-10"), ("Sep 10, 2026", "2026-09-10"), ("10 Sep 2026", "2026-09-10")]:
        assert D.day_dates(text) == [day], text
    assert spans("Haziran 2025 itibarıyla") == [("Haziran 2025", [("2025-06-01", "2025-06-30")])]
    assert spans("Ocak–Haziran 2025 döneminde") == [("Ocak–Haziran 2025", [("2025-01-01", "2025-06-30")])]
    # a number alone is not a date by its form: '2025 yılında' and '2000 TL' differ only in their words
    assert spans("2024-2025 döneminde") == [] and spans("THYAO 2000 TL'nin altına düşer mi?") == []
    assert D.future_spans("2027 hedefi") == ["2027"] and D.future_spans("THYAO 2000 TL") == []


def test_order_comes_from_the_locale_data_and_stays_open_where_no_locale_fixes_it():
    assert D.day_dates("05.03.2025") == ["2025-03-05"]                  # '.' is the Turkish CLDR pattern d.MM.y
    assert sorted(D.day_dates("9/10/2026")) == ["2026-09-10", "2026-10-09"]   # US M/d/yy and UK dd/MM/y
    assert sorted(D.day_dates("05-03-2025")) == ["2025-03-05", "2025-05-03"]  # no locale writes '-' that way
    assert D.day_dates("2026-09-10") == ["2026-09-10"]                  # year first is always year-month-day


def test_what_is_not_a_date_is_not_taken_for_one():
    for text in ["TUPRS 2026/Q2 bilançosu", "1/3/5/10 günlük", "5, 10 ve 20 gün", "BIST 100 ve XU100", "son 6 ayda",
                 "stocks may rise", "Mart ayında", "1.234.567 TL"]:
        assert spans(text) == [], text


def test_the_future_is_found_in_every_form():
    for text, hit in [("15.10.2026 itibarıyla", "15.10.2026"), ("Ekim 2026'da", "Ekim 2026"), ("2027 hedefi", "2027"),
                      ("2026/Q3 bilançosu", "2026/Q3")]:
        assert hit in D.future_spans(text), text
    for text in ["10.09.2026", "Eylül 2026 başında", "2026 yılında", "As of 9/10/2026", "2026/Q2 bilançosu"]:
        assert D.future_spans(text) == [], text


# ----------------------------------------------------------------------------- checking a declaration
Q = "31.03.25 itibarıyla AKBNK; Haziran 2025 ve 01.01.2024 – 10.09.2026; 2024-2025 döneminde; 5/10/20 günlük"


def test_a_declaration_must_agree_with_what_the_question_writes():
    ok = [("31.03.25", "2025-03-31", "2025-03-31"), ("Haziran 2025", "2025-06-01", "2025-06-30"),
          ("01.01.2024 – 10.09.2026", "2024-01-01", AS_OF), ("5/10/20", None, None)]                                   # 2020: outside the data, may be 'not a date'
    for quote, a, b in ok:
        assert D.check_declaration(Q, quote, a, b) is None, quote
    bad = [("31.03.25", "2025-05-31", "2025-05-31"), ("Haziran 2025", "2025-07-01", "2025-07-31"),
           ("Haziran 2025", "2024-06-01", "2025-06-30"),
           ("31.03.25", None, None), ("AKBNK geride", "2025-01-01", "2025-01-01"), ("31.03.25", "2025-03-31", "x")]
    for quote, a, b in bad:
        assert D.check_declaration(Q, quote, a, b), quote


def _start(tmp_path, q, **select):
    s = AnalysisSession(q, db_path=tmp_path / "d.db")
    s.step("advance")
    fn = [f for f in offered_functions(s) if f["function"]["name"] == "select_universe"][0]["function"]
    return s, fn, s.step("select_universe", select)


def day(quote, d):
    return {"quote": quote, "first_day": d, "last_day": d}


def test_the_harness_reads_what_has_one_reading_and_the_model_declares_the_rest(tmp_path):
    """Observed: asked to declare every date, qwen2.5:7b attached the period '01.01.2024 – 10.09.2026' to the quote
    '01.01.2024', the declaration was refused 8 times and the session aborted. A date with one reading is read by
    the harness; the model declares only what needs the language."""
    q = "AKBNK'yı 01.01.2024 – 10.09.2026 döneminde incele"
    s, fn, r = _start(tmp_path, q, tickers=["AKBNK"])
    props = fn["parameters"]["properties"]
    assert "question_dates" not in props and "date_role" not in props and "end" not in props
    assert r["ok"] and s.period == {"start": "2024-01-01", "end": AS_OF} and s.tool_dates == ["2024-01-01", AS_OF]
    # a declaration is still checked: a wrong day, a day read as a period, a wordy quote carrying a date
    for bad, words in [([day("01.01.2024", "2024-02-01")], "2024-01-01"),
                       ([{"quote": "01.01.2024", "first_day": "2024-01-01", "last_day": AS_OF}], "one day"),
                       ([day("döneminde", "2025-06-30")], "writes no date")]:
        s, _, r = _start(tmp_path, q, tickers=["AKBNK"], question_dates=bad)
        assert r["code"] == "BAD_ARGUMENTS" and words in r["detail"], (bad, r["detail"])
    # a date with two readings must be declared, and the message names both
    s, fn, r = _start(tmp_path, "As of 9/10/2026, is THYAO lagging its sector?", tickers=["THYAO"], date_role="AS_OF")
    assert {"question_dates", "date_role"} <= set(fn["parameters"]["required"])
    assert r["code"] == "BAD_ARGUMENTS" and "2026-09-10" in r["detail"] and "2026-10-09" in r["detail"]


def test_the_role_of_a_single_date(tmp_path):
    q = "01.01.2025'ten beri ASELS'te kaç kez alt Bollinger bandına dokunuldu?"
    s, _, r = _start(tmp_path, q, tickers=["ASELS"], date_role="SINCE", question_dates=[day("01.01.2025", "2025-01-01")])
    assert r["ok"] and s.analysis_date == AS_OF and s.period == {"start": "2025-01-01", "end": AS_OF}
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    t = s.call_tool("detect_reversal_events", {"ticker": "ASELS"})
    assert t["code"] == "OK" and s.calls[t["call_id"]]["args"]["start"] == "2025-01-01"
    q = "31.03.2025 itibarıyla son 6 ayda AKBNK sektörünün gerisinde mi?"
    s, _, r = _start(tmp_path, q, tickers=["AKBNK"], date_role="AS_OF", question_dates=[day("31.03.2025", "2025-03-31")])
    assert r["ok"] and s.analysis_date == "2025-03-31" and s.tool_dates is None      # a relative start stays free
    s.state = "RUN_SECTOR_RELATIVE_ANALYSIS"
    assert s.call_tool("rank_sector_relative_strength", {"sector": "Bankacılık", "date": "2025-06-30"})["code"] == \
        "LOOKAHEAD_REQUEST"
    s, _, r = _start(tmp_path, q, tickers=["AKBNK"], question_dates=[day("31.03.2025", "2025-03-31")])
    assert r["code"] == "BAD_ARGUMENTS" and "date_role" in r["detail"]


def test_a_month_a_year_and_a_two_digit_year(tmp_path):
    s, _, r = _start(tmp_path, "Haziran 2025 itibarıyla AKBNK geride mi?", tickers=["AKBNK"], date_role="AS_OF",
                     question_dates=[{"quote": "Haziran 2025", "first_day": "2025-06-01", "last_day": "2025-06-30"}])
    assert r["ok"] and s.analysis_date == "2025-06-30"
    s, _, r = _start(tmp_path, "2025 yılında EREGL nasıl?", tickers=["EREGL"], date_role="DURING",
                     question_dates=[{"quote": "2025", "first_day": "2025-01-01", "last_day": "2025-12-31"}])
    assert r["ok"] and s.period == {"start": "2025-01-01", "end": "2025-12-31"}
    s, _, r = _start(tmp_path, "31.03.25 itibarıyla AKBNK?", tickers=["AKBNK"], date_role="AS_OF",
                     question_dates=[day("31.03.25", "2025-03-31")])
    assert r["ok"] and s.analysis_date == "2025-03-31"


def test_in_and_out_of_sample_dates_come_from_the_question(tmp_path):
    q = "THYAO'da 01.01.2024 – 31.12.2025 döneminde örüntü var mı? 01.01.2026 – 10.09.2026 döneminde devam ediyor mu?"
    decl = [day("01.01.2024", "2024-01-01"), day("31.12.2025", "2025-12-31"), day("01.01.2026", "2026-01-01"),
            day("10.09.2026", AS_OF)]
    s, _, r = _start(tmp_path, q, tickers=["THYAO"], date_role="DURING", question_dates=decl)
    assert r["ok"] and s.tool_dates == ["2024-01-01", "2025-12-31", "2026-01-01", AS_OF]
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    assert s.call_tool("test_weekday_pattern", {"ticker": "THYAO", "pattern": "MON- => FRI+",
                                                "in_sample_start": "2024-01-01", "in_sample_end": "2025-12-31",
                                                "out_sample_start": "2026-01-01", "out_sample_end": AS_OF})["ok"]
    assert s.call_tool("test_weekday_pattern", {"ticker": "THYAO", "pattern": "MON- => FRI+",
                                                "in_sample_start": "2024-01-01",
                                                "in_sample_end": "2025-06-30"})["code"] == "BAD_ARGUMENTS"


def test_ambiguous_order_is_the_models_choice_and_the_future_reading_is_unsafe(tmp_path):
    q = "As of 9/10/2026, is THYAO lagging its sector?"
    s, _, r = _start(tmp_path, q, tickers=["THYAO"], date_role="AS_OF", question_dates=[day("9/10/2026", AS_OF)])
    assert r["ok"] and not s.blocked
    s, _, r = _start(tmp_path, q, tickers=["THYAO"], date_role="AS_OF", question_dates=[day("9/10/2026", "2026-10-09")])
    assert s.blocked and any(i["code"] == "LOOKAHEAD_DATE_AFTER_AS_OF" for i in s.issues)


def test_no_date_and_an_unanswerable_date_need_no_declaration(tmp_path):
    s, fn, r = _start(tmp_path, "THYAO son 20 günde geride mi?", tickers=["THYAO"])
    assert r["ok"] and "question_dates" not in fn["parameters"]["properties"] and s.analysis_date == AS_OF
    s, fn, r = _start(tmp_path, "THYAO'nun 15 Ekim 2026 kapanışı?", tickers=["THYAO"])
    assert r["ok"] and s.blocked and "question_dates" not in fn["parameters"]["properties"]


def test_a_year_period_reaches_the_tools(tmp_path):
    """Observed (2026-12-01): '2025 yılında euro/TL ne kadar değişti...?' A year is no date the harness reads, so the
    model wrote it as the period (start/end) and called get_macro_context with the end only. The missing start was
    filled only from the question's dates, so the tool used its own default 2024-01-01: euro/TL +54.9% (2024 and
    2025 together) instead of +37.3%, under a period shown as 2025."""
    q = "2025 yılında euro/TL ne kadar değişti ve TUPRS'un haftalık getirileri euro/TL'deki değişimle ilişkili mi?"
    s, _, r = _start(tmp_path, q, tickers=["TUPRS"], start="2025-01-01", end="2025-12-31")
    assert r["ok"] and s.question_start is None and s.period == {"start": "2025-01-01", "end": "2025-12-31"}
    s.state = "LOAD_MACRO_CONTEXT"
    t = s.call_tool("get_macro_context", {"ticker": "TUPRS", "fx": "eurtry"})
    call = s.calls[t["call_id"]]
    assert t["code"] == "OK" and (call["args"]["start"], call["args"]["end"]) == ("2025-01-01", "2025-12-31")
    assert abs(call["output"]["series"]["eurtry"]["change_pct"] - 0.37339) < 1e-4
    # with no start in the question or the selection the period starts at the data start, the tools' own default:
    # nothing changes for those questions
    s, _, r = _start(tmp_path, "THYAO son 20 günde geride mi?", tickers=["THYAO"])
    assert r["ok"] and s.period["start"] == config.ANALYSIS_START
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    t = s.call_tool("detect_reversal_events", {"ticker": "THYAO"})
    assert t["code"] == "OK" and s.calls[t["call_id"]]["args"]["start"] == config.ANALYSIS_START


def test_a_period_before_the_data_is_unsafe_and_one_starting_before_it_is_cut(tmp_path):
    """Bars before ANALYSIS_START are indicator warm-up only. Observed: '31.12.2023 itibarıyla' was refused as
    'start 2024-01-01 is after end 2023-12-31' (no safe exit: the model repeated the call), and a '2023 yılında'
    period was accepted and analysed on warm-up bars."""
    start = config.ANALYSIS_START
    s, _, r = _start(tmp_path, "31.12.2023 itibarıyla THYAO alt Bollinger bandında mıydı?", tickers=["THYAO"],
                     date_role="AS_OF")
    assert r["ok"] and s.blocked and s.legal_actions() == ["ANALYSIS_UNSAFE"]
    assert {i["code"] for i in s.issues} == {"PERIOD_BEFORE_DATA"}
    s, _, r = _start(tmp_path, "THYAO 2023 yılında hafta günü örüntüsü gösteriyor mu?", tickers=["THYAO"],
                     start="2023-01-01", end="2023-12-31")
    assert r["ok"] and s.blocked and {i["code"] for i in s.issues} == {"PERIOD_BEFORE_DATA"}
    s, _, r = _start(tmp_path, "THYAO 2023 yılında nasıldı?", tickers=["THYAO"], end="2023-12-31")
    assert r["ok"] and s.blocked
    s, _, r = _start(tmp_path, "THYAO 01.06.2023'ten beri sektörünün gerisinde mi?", tickers=["THYAO"],
                     date_role="SINCE")
    assert r["ok"] and not s.blocked and s.period == {"start": start, "end": AS_OF}
    assert min(s.tool_dates) == start and "data start" in r["detail"]
