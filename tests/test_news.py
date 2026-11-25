"""News layer: KAP disclosures as timestamped company events (doc section 16)."""
import json

import pytest

from bist_harness import config, tools
from bist_harness.news import NEWS_PATH, classify, load_news

needs_news = pytest.mark.skipif(not NEWS_PATH.exists(), reason="news index not built")


@pytest.mark.parametrize("title,summary,cat", [
    ("Yeni İş İlişkisi", "Sözleşme İmzalanması", "CONTRACT_AWARD"),
    ("Kredi Derecelendirmesi", "", "CREDIT_RATING"),
    ("Değerleme Raporu ", "Yıl sonu değerleme", "ROUTINE"),                  # trailing space in the KAP title
    ("Pay Bazında Devre Kesici Bildirimi", "", "MARKET_NOTICE"),
    ("Özel Durum Açıklaması (Genel)", "EBRD ile imzalanan kredi sözleşmesi", "FINANCING"),      # not a contract award
    ("Özel Durum Açıklaması (Genel)", "Toplu İş Sözleşmesi Görüşmeleri", "LABOR"),
    ("Özel Durum Açıklaması (Genel)", "Yatırımcı İlişkileri Bölümü İletişim Bilgileri", "SPECIAL_SITUATION_OTHER"),
    ("Özel Durum Açıklaması (Genel)", "Peletleme Tesisi Yatırımındaki Gelişmeler", "INVESTMENT"),
    ("Özel Durum Açıklaması (Genel)", "Basında Yer Alan Haberler Hakkında", "RUMOR_RESPONSE"),
    ("Özel Durum Açıklaması (Genel)", "Hastane Satın Alınmasına İlişkin Açıklama", "M_AND_A"),
    ("Özel Durum Açıklaması (Genel)", "Bağlı Ortaklık Kredi Derecelendirmesi", "CREDIT_RATING"),
    # planned maintenance is not a disruption (team decision 2026-11-25), under either filing route
    ("Özel Durum Açıklaması (Genel)", "Fabrikalarımızda yıllık izin dönemi ve periyodik bakım hakkında açıklama",
     "PLANNED_MAINTENANCE"),
    ("Faaliyetlerin Kısmen veya Tamamen Durdurulması ya da İmkansız Hale Gelmesi",
     "İzmit fabrikasında planlı bakım çalışmaları nedeniyle üretim faaliyetinin geçici süreyle durdurulması",
     "PLANNED_MAINTENANCE"),
    ("Faaliyetlerin Kısmen veya Tamamen Durdurulması ya da İmkansız Hale Gelmesi",
     "İzmit fabrikasında üretim faaliyetinin geçici süreyle durdurulması", "OPERATIONS_DISRUPTION"),
    ("Özel Durum Açıklaması (Genel)", "İzmit Rafinerimizdeki Yangın Hakkında", "OPERATIONS_DISRUPTION"),
    ("Faaliyetlerin Kısmen veya Tamamen Durdurulması ya da İmkansız Hale Gelmesi", "Döner Fırın 1 'in Faaliyete Geçmesi",
     "OPERATIONS_RESUMED"),
    ("Özel Durum Açıklaması (Genel)", "Deprem Felaketine İlişkin Bağış Hakkında", "DONATION"),
    ("Özel Durum Açıklaması (Genel)", "Zorlu Enerji Kazakistan Şubesinin Tasfiye Edilmesi Hakkında",
     "SPECIAL_SITUATION_OTHER"),                                                # 'Kazakistan' is not 'kaza'
])
def test_classification(title, summary, cat):
    assert classify(title, summary) == cat


@needs_news
def test_index_covers_universe_and_aliases():
    df = load_news()
    assert df["ticker"].nunique() == 98 and "TRALT" in set(df["ticker"])      # renamed Koza codes mapped


@needs_news
def test_no_event_after_the_analysis_date():
    out = tools.get_news_events("THYAO", end="2026-12-31", limit=30)
    assert any(w.startswith("END_CLAMPED_TO_AS_OF") for w in out["warnings"])
    published = [r[0] for r in out["events"]["rows"]]
    assert published and max(published) <= config.AS_OF + " 23:59"
    earlier = tools.get_news_events("THYAO", start="2025-01-01", end="2025-06-30", limit=30)
    assert max(r[0] for r in earlier["events"]["rows"]) <= "2025-06-30 23:59"   # the question's date bounds it


@needs_news
def test_tool_output_is_compact_and_filtered():
    out = tools.get_news_events("ASELS", start="2026-07-01", end="2026-09-10")
    json.dumps(out)
    assert out["status"] == "OK" and "ROUTINE" not in out["counts_by_category"]
    assert len(json.dumps(out, ensure_ascii=False)) < 4000
    only = tools.get_news_events("ASELS", categories=["CONTRACT_AWARD"], limit=5)
    assert set(r[2] for r in only["events"]["rows"]) == {"CONTRACT_AWARD"}
    assert "error" in tools.get_news_events("ASELS", categories=["NOT_A_CATEGORY"])
    sparse = tools.get_news_events("MAVI", categories=["LABOR"])
    assert sparse["n_events"] == 0 and sparse["warnings"][0].startswith("NEWS_COVERAGE_SPARSE")


@needs_news
def test_news_is_committable_evidence_in_the_harness(tmp_path):
    from bist_harness.harness import AnalysisSession
    s = AnalysisSession("ASELS'in son dönem KAP açıklamaları neler?", db_path=tmp_path / "h.db")
    s.step("advance")
    s.step("select_universe", {"tickers": ["ASELS"], "end": "2026-09-10"})
    s.step("advance")
    s.step("get_stock_history", {"ticker": "ASELS"})
    s.step("advance")
    s.step("check_data_quality", {"tickers": ["ASELS"]})
    assert s.step("advance", {"to": "LOAD_NEWS_AND_SPEECH_CONTEXT", "reason": "news question"})["ok"]
    r = s.step("get_news_events", {"ticker": "ASELS", "start": "2026-07-01", "categories": ["CONTRACT_AWARD"]})
    assert r["ok"] and r["output"]["n_events"] >= 1
    kap_id = r["output"]["events"]["rows"][0][5]
    assert s.step("advance", {"to": "BUILD_EVIDENCE", "reason": "news only"})["ok"]
    c = s.step("commit_evidence", {"call_id": r["call_id"], "path": f"events[kap_id={kap_id}].summary"})
    assert c["ok"] and s.evidence["E1"]["value"] == "Sözleşme İmzalanması"
