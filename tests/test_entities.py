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
    assert question_entities(q, UNI) == {"in_universe": [], "unknown": [], "indices": []}
    from bist_harness.indicators import DEFAULT_CONFIG
    # the vocabulary comes from the code's constants: a new indicator or data source is covered automatically
    assert {k.upper() for k in DEFAULT_CONFIG if k.isalpha()} <= known_terms()
    assert {"TCMB", "EVDS", "FRED", "TUIK", "FOMC", "BIST", "KAP"} <= known_terms()      # from config/glossary.csv


def test_unknown_stock_in_the_question_makes_the_analysis_unsafe(tmp_path):
    """Observed: 'ASTOR hissesi enerji sektörünün gerisinde mi?' -> the model selected only the sector and
    concluded WATCH about a stock without data."""
    s = AnalysisSession("ASTOR hissesi enerji sektörünün gerisinde mi?", db_path=tmp_path / "a.db")
    assert s.named == {"in_universe": [], "unknown": ["ASTOR"], "indices": []} and s.blocked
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
    r = s.step("select_universe", {"sector": "Bankacılık", "date_role": "DURING", "question_dates": [
        {"quote": "2025", "first_day": "2025-01-01", "last_day": "2025-12-31"}]})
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
    s.step("select_universe", {"tickers": ["THYAO"], "date_role": "DURING", "question_dates": [
        {"quote": "01.01.2024", "first_day": "2024-01-01", "last_day": "2024-01-01"},
        {"quote": "31.12.2025", "first_day": "2025-12-31", "last_day": "2025-12-31"},
        {"quote": "01.01.2026", "first_day": "2026-01-01", "last_day": "2026-01-01"},
        {"quote": "10.09.2026", "first_day": "2026-09-10", "last_day": "2026-09-10"}]})
    assert s.analysis_date == "2026-09-10"
    s.state = "RUN_PATTERN_AND_REVERSAL_ANALYSIS"
    r = s.call_tool("test_weekday_pattern", {"ticker": "THYAO", "pattern": "MON-,TUE-,WED- => THU+,FRI+",
                                             "in_sample_start": "2024-01-01", "in_sample_end": "2025-12-31",
                                             "out_sample_start": "2026-01-01", "out_sample_end": "2026-09-10"})
    assert r["code"] == "OK"
    # a single date has two readings (tests/test_dates.py); without a choice the as-of reading is used
    a = AnalysisSession("Bankacılık sektöründe 31.03.2025 itibarıyla geride kalan banka var mıydı?",
                        db_path=tmp_path / "a.db")
    a.step("advance")
    r = a.step("select_universe", {"sector": "Bankacılık", "date_role": "AS_OF", "question_dates": [
        {"quote": "31.03.2025", "first_day": "2025-03-31", "last_day": "2025-03-31"}]})
    assert a.analysis_date == "2025-03-31" and a.period["end"] == "2025-03-31" and "2025-03-31" in r["detail"]


def test_capital_words_that_are_not_listed_codes_are_not_stocks(tmp_path):
    """Observed: CBRT, SELL, OHLCV, VWAP, BDDK (and BANKA, ALIM in a question written in capitals) were taken for
    unknown stocks: every such question got HARD_BLOCK. A stock is a code listed on Borsa Istanbul."""
    for q in ["CBRT faiz kararından sonra THYAO nasıl tepki verdi?", "Should I BUY or SELL THYAO?",
              "OHLCV verisiyle VWAP üstünde mi ASELS?", "BDDK kararı sonrası AKBNK", "THYAO ALIM FIRSATI MI"]:
        e = question_entities(q, UNI)
        assert e["unknown"] == [] and e["in_universe"], (q, e)
        assert not AnalysisSession(q, db_path=tmp_path / "c.db").blocked, q
    # a listed stock outside the study universe is still caught (ASTOR, SASA's peers outside the 98)
    assert question_entities("ASTOR ve KONTR geride mi?", UNI)["unknown"] == ["ASTOR", "KONTR"]


def test_index_codes_are_indices_and_an_index_without_data_cannot_be_measured(tmp_path):
    """Observed: 'XBANK' was taken for an unknown stock; 'XU030' passed unnoticed and would have been answered with
    XU100 data. An index code is read as an index; only XU100 has data."""
    assert question_entities("XU100'e ve XU030'a göre THYAO, XBANK", UNI) ==         {"in_universe": ["THYAO"], "unknown": [], "indices": ["XU100", "XU030", "XBANK"]}
    ok = AnalysisSession("XU100'e göre THYAO geride mi?", db_path=tmp_path / "x1.db")
    assert not ok.blocked
    for q in ["XU030 endeksine göre THYAO geride mi?", "XBANK endeksine göre AKBNK nasıl performans gösterdi?"]:
        s = AnalysisSession(q, db_path=tmp_path / "x2.db")
        codes = {i["code"] for i in s.issues}
        assert s.blocked and codes == {"INDEX_NOT_IN_DATA"}, (q, codes)
        assert s.legal_actions() == ["ANALYSIS_UNSAFE"]


def test_no_listed_stock_code_looks_like_an_index_code():
    """The index rule relies on Borsa Istanbul's naming: index codes start with X, stock codes never do."""
    from bist_harness.harness.entities import listed_codes
    assert len(listed_codes()) > 300 and not [c for c in listed_codes() if c.startswith("X")]
    assert UNI <= listed_codes()


# ----------------------------------------------------------------------------- a sector outside the study universe
def test_a_sector_outside_the_universe_has_an_explicit_exit(tmp_path):
    """Observed: for 'Turizm sektörü' the closed sector list forced the model to pick an unrelated sector."""
    from bist_harness.harness.agent import offered_functions
    from bist_harness.harness.states import NOT_IN_UNIVERSE
    s = AnalysisSession("Turizm sektöründe geride kalan hisse var mı?", db_path=tmp_path / "t.db")
    s.step("advance")
    fns = {f["function"]["name"]: f for f in offered_functions(s)}
    assert NOT_IN_UNIVERSE in fns["select_universe"]["function"]["parameters"]["properties"]["sector"]["enum"]
    r = s.step("select_universe", {"sector": NOT_IN_UNIVERSE})
    assert r["ok"] and s.blocked and s.legal_actions() == ["ANALYSIS_UNSAFE"]
    assert {i["code"] for i in s.issues} == {"SECTOR_NOT_IN_UNIVERSE"}
    s.step("advance", {"to": "RISK_GATE", "reason": "sector not in the universe"})
    s.step("advance")
    assert s.state == "GENERATE_EXPLANATION" and "not in the study universe" in s.next_hint()
    assert s.step("conclude", {"action": "ANALYSIS_UNSAFE",
                               "explanation": "Turizm sektörü çalışma evreninde yok; veri olmadığı için analiz "
                                              "yapılamaz."})["ok"]


def test_the_exit_is_refused_when_the_question_names_a_universe_sector(tmp_path):
    from bist_harness.harness.states import NOT_IN_UNIVERSE
    from bist_harness.harness.agent import offered_functions
    s = AnalysisSession("Perakende sektöründe geride kalan hisse var mı?", db_path=tmp_path / "p.db")
    s.step("advance")
    fns = {f["function"]["name"]: f for f in offered_functions(s)}
    # not even offered: refused but offered, qwen2.5:7b repeated the identical call until the abort
    assert NOT_IN_UNIVERSE not in fns["select_universe"]["function"]["parameters"]["properties"]["sector"]["enum"]
    r = s.step("select_universe", {"sector": NOT_IN_UNIVERSE})
    assert r["code"] == "BAD_ARGUMENTS" and "Perakende" in r["detail"] and s.universe is None and not s.blocked


def test_the_exit_is_refused_when_the_question_names_a_universe_stock(tmp_path):
    """Observed with qwen2.5:7b: for stock-only questions (ASELS since 01.01.2025; THYAO weekday pattern) the model
    chose the exit and two answerable questions became ANALYSIS_UNSAFE. A question naming a universe stock has an
    analysable subject. Limitation: 'THYAO turizm sektörüne göre' is then compared with THYAO's own sector."""
    from bist_harness.harness.states import NOT_IN_UNIVERSE
    for q in ["01.01.2025'ten beri ASELS'te kaç kez alt Bollinger bandına dokunuldu?",
              "THYAO'da Pazartesi düşüşünden sonra Cuma yükselişi var mı?"]:
        s = AnalysisSession(q, db_path=tmp_path / "y.db")
        s.step("advance")
        r = s.step("select_universe", {"sector": NOT_IN_UNIVERSE})
        assert r["code"] == "BAD_ARGUMENTS" and "tickers" in r["detail"] and not s.blocked, q


def test_the_exit_is_only_in_select_universe(tmp_path):
    from bist_harness.tools import param_choices
    from bist_harness.harness.states import NOT_IN_UNIVERSE
    assert NOT_IN_UNIVERSE not in param_choices()["sector"]          # the tools' own sector lists are unchanged


def test_a_universe_wide_question_selects_the_study_stocks(tmp_path):
    from bist_harness.sector import ALL_SECTORS
    s = AnalysisSession("BIST 100'de güçlü bir sektörün gerisinde kalan hisseler hangileri?", db_path=tmp_path / "u.db")
    s.step("advance")
    r = s.step("select_universe", {"sector": ALL_SECTORS})
    assert r["ok"] and s.universe["sector_group"] == ALL_SECTORS
    assert set(s.universe["tickers"]) == set(load_universe("core")["ticker"]) and not s.blocked

