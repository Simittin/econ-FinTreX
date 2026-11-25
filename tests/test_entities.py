"""The stocks a question names are read from the question (like its dates), not left to the model."""
from bist_harness.data import load_universe
from bist_harness.harness import AnalysisSession
from bist_harness.harness.entities import known_terms, question_entities, ticker_like_words

UNI = set(load_universe()["ticker"])


def test_ticker_like_words_and_turkish_suffixes():
    assert ticker_like_words("THYAO'yu ve ASELS’in SASA'sını, XU100 ile karşılaştır; TL ve RSI") == \
        ["THYAO", "ASELS", "SASA"]
    assert ticker_like_words("Bankacılık sektöründe 31.03.2025 itibarıyla geride kalan var mı?") == []
    assert ticker_like_words("thyao") == []                                        # documented limitation


def test_terms_of_the_system_are_not_stocks():
    q = "TCMB ve FOMC kararlarından sonra BIST 100, EVDS ve TÜİK verisiyle KAMA, MACD ve HOLD durumu"
    assert question_entities(q, UNI) == {"in_universe": [], "unknown": []}
    from bist_harness import macro
    from bist_harness.indicators import DEFAULT_CONFIG
    # the vocabulary comes from the code's constants: a new indicator or data source is covered automatically
    assert {k.upper() for k in DEFAULT_CONFIG if k.isalpha()} <= known_terms()
    assert {"TCMB", "EVDS", "FRED", "TUIK"} <= known_terms() and "TCMB" in " ".join(macro.SOURCES.values())


def test_unknown_stock_in_the_question_makes_the_analysis_unsafe(tmp_path):
    """Observed: 'ASTOR hissesi enerji sektörünün gerisinde mi?' -> the model selected only the sector and
    concluded WATCH about a stock without data."""
    s = AnalysisSession("ASTOR hissesi enerji sektörünün gerisinde mi?", db_path=tmp_path / "a.db")
    assert s.named == {"in_universe": [], "unknown": ["ASTOR"]} and s.blocked
    s.step("advance")
    r = s.step("select_universe", {"sector": "Enerji"})
    assert r["ok"] and "ASTOR" in r["detail"]
    assert s.legal_actions() == ["ANALYSIS_UNSAFE"]
    assert "cannot be analysed" in s.next_hint()


def test_a_named_stock_is_always_analysed_and_keeps_its_own_peer_group(tmp_path):
    """Observed: a question about EREGL -> select_universe(sector='Bankacılık'); EREGL was never analysed."""
    q = "2025 yılında dolar/TL ne kadar değişti ve EREGL'in haftalık getirileri kurdaki değişimle ilişkili mi?"
    s = AnalysisSession(q, db_path=tmp_path / "e.db")
    s.step("advance")
    r = s.step("select_universe", {"sector": "Bankacılık", "end": "2025-12-31"})
    assert r["ok"] and s.universe["tickers"] == ["EREGL"]
    uni = load_universe().set_index("ticker")["sector_group"]
    assert s.universe["sector_group"] == uni["EREGL"] and "EREGL" in s.universe["peers"]
    assert "does not contain" in r["detail"]


def test_named_stock_inside_the_chosen_sector_and_no_named_stock(tmp_path):
    s = AnalysisSession("THYAO sektörünün gerisinde mi?", db_path=tmp_path / "t.db")
    s.step("advance")
    s.step("select_universe", {"sector": "Havacilik_Lojistik"})
    assert s.universe["tickers"] == ["THYAO"] and s.universe["sector_group"] == "Havacilik_Lojistik"
    b = AnalysisSession("Bankacılık sektöründe geride kalan banka var mı?", db_path=tmp_path / "b.db")
    b.step("advance")
    b.step("select_universe", {"sector": "Bankacılık"})
    assert len(b.universe["tickers"]) > 1 and not b.blocked                       # unchanged: the sector's banks


def test_unanswerable_question_flow_offers_only_possible_moves_and_the_real_reason(tmp_path):
    """Observed: from START only RISK_GATE was offered (4 refused moves); the explanation then gave a wrong
    reason ('data after the analysis date') because the hint did not say why."""
    s = AnalysisSession("ASTOR hissesi enerji sektörünün gerisinde mi?", db_path=tmp_path / "f.db")
    assert s.legal_advance_targets() == ["SELECT_UNIVERSE"]
    s.step("advance")
    s.step("select_universe", {"sector": "Enerji"})
    assert s.legal_advance_targets() == ["RISK_GATE"]
    s.step("advance", {"to": "RISK_GATE", "reason": "unknown stock"})
    s.step("advance")
    assert s.state == "GENERATE_EXPLANATION" and "ASTOR" in s.next_hint()


def test_the_analysis_date_comes_from_the_question(tmp_path):
    """Observed: for an in-sample 2024-2025 / out-of-sample 2026 question the model selected end=2025-12-31 and
    the out-of-sample test was refused as look-ahead. The question's latest date is the analysis date."""
    q = ("THYAO'da 01.01.2024 – 31.12.2025 döneminde 'Pazartesi–Salı–Çarşamba düşüş' örüntüsü var mı? "
         "01.01.2026 – 10.09.2026 döneminde de devam ediyor mu?")
    s = AnalysisSession(q, db_path=tmp_path / "d.db")
    s.step("advance")
    s.step("select_universe", {"tickers": ["THYAO"], "end": "2025-12-31"})
    assert s.analysis_date == "2026-09-10"
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    r = s.call_tool("test_weekday_pattern", {"ticker": "THYAO", "pattern": "MON-,TUE-,WED- => THU+,FRI+",
                                             "in_sample_start": "2024-01-01", "in_sample_end": "2025-12-31",
                                             "out_sample_start": "2026-01-01", "out_sample_end": "2026-09-10"})
    assert r["code"] == "OK"
    # an 'as of' question keeps its date even when the model selects a later end
    a = AnalysisSession("Bankacılık sektöründe 31.03.2025 itibarıyla geride kalan banka var mıydı?",
                        db_path=tmp_path / "a.db")
    a.step("advance")
    r = a.step("select_universe", {"sector": "Bankacılık", "end": "2026-09-10"})
    assert a.analysis_date == "2025-03-31" and a.period["end"] == "2025-03-31" and "2025-03-31" in r["detail"]
