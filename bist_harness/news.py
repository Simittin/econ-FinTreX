"""News layer: KAP disclosures as timestamped, legally accessible company event metadata (doc section 16).

Source: the user-collected KAP dump (official disclosure platform, public). Each disclosure becomes one event
per universe ticker it concerns, with the KAP publication time, an event category and the KAP link.

* Categories come from the KAP title; generic "Özel Durum Açıklaması (Genel)" items are classified by keywords
  of their summary. Administrative routine (circuit breakers, coupon payments, governance forms, prospectuses,
  ...) is category ROUTINE and left out unless asked for.
* Point-in-time: only disclosures published on or before the analysis date are returned.
* A disclosure is a company statement: context, not a verified fact, and never a price direction.
* Coverage: company disclosures only; macro / geopolitical news are not in this source.
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import pandas as pd

from . import config
from .data import load_universe
from .kap import TICKER_ALIASES

NEWS_DIR = config.DATA_DIR / "news"
NEWS_PATH = NEWS_DIR / "kap_news.parquet"
KAP_URL = "https://www.kap.org.tr/tr/Bildirim/{}"

# KAP title -> category (exact titles)
TITLE_CATEGORY = {
    "Finansal Rapor": "EARNINGS",
    "Finansal Tablo ve-veya Dipnot Değişikliği": "EARNINGS",
    "Geleceğe Dönük Değerlendirmeler": "GUIDANCE",
    "Yeni İş İlişkisi": "CONTRACT_AWARD",
    "İhale Süreci / Sonucu": "CONTRACT_AWARD",
    "Maddi Duran Varlık Alımı": "INVESTMENT",
    "Finansal Duran Varlık Edinimi": "INVESTMENT",
    "Maddi Duran Varlık Satımı": "DIVESTMENT",
    "Finansal Duran Varlık Satışı": "DIVESTMENT",
    "Birleşme İşlemlerine İlişkin Bildirim": "M_AND_A",
    "Bölünme İşlemlerine İlişkin Bildirim": "M_AND_A",
    "Pay Alım Teklifi Yoluyla Pay Toplanmasına İlişkin Bildirim": "M_AND_A",
    "Kar Payı Dağıtım İşlemlerine İlişkin Bildirim": "DIVIDEND",
    "Kar Dağıtım Politikası": "DIVIDEND",
    "Pay Mali Hak Kullanım İşlemi - Nakit Ödeme": "DIVIDEND",
    "Sermaye Artırımı - Azaltımı İşlemlerine İlişkin Bildirim": "CAPITAL_INCREASE",
    "Sermaye Artırımından Elde Edilecek - Edilen Fonun Kullanımına İlişkin Rapor": "CAPITAL_INCREASE",
    "Payların Geri Alınmasına İlişkin Bildirim": "SHARE_BUYBACK",
    "Pay Alım Satım Bildirimi": "INSIDER_OR_MAJOR_HOLDER_TRADE",
    "Toptan Alış Satış İşlemi Bildirimi": "INSIDER_OR_MAJOR_HOLDER_TRADE",
    "Halka Arz İşlemlerinde Sermaye Piyasası Aracının % 5 inden Fazlasını Satın Alanlara İlişkin Bildirim":
        "INSIDER_OR_MAJOR_HOLDER_TRADE",
    "Kredi Derecelendirmesi": "CREDIT_RATING",
    "Ortaklık Aleyhine Dava Açılması veya Davaya İlişkin Gelişmeler": "LITIGATION_REGULATION",
    "SPK İşlem Yasağı Nedeniyle Pay Duyurusu": "LITIGATION_REGULATION",
    "Faaliyetlerin Kısmen veya Tamamen Durdurulması ya da İmkansız Hale Gelmesi": "OPERATIONS_DISRUPTION",
    "Haber ve Söylentilere İlişkin Açıklama": "RUMOR_RESPONSE",
    "Olağan Dışı Fiyat ve Miktar Hareketleri": "MARKET_NOTICE",
    "Pay Bazında Devre Kesici Bildirimi": "MARKET_NOTICE",
    "Endeks Şirketlerinde Değişiklik": "INDEX_CHANGE",
    "BIST Pay Endeksleri": "INDEX_CHANGE",
    "Genel Kurul İşlemlerine İlişkin Bildirim": "GENERAL_MEETING",
    "İlişkili Taraf İşlemleri": "RELATED_PARTY",
    "Diğer Pay İhracı - İptaline İlişkin Bildirim": "CAPITAL_INCREASE",
    "Kar Payı Avansı Ödemesi İşlemlerine İlişkin Bildirim": "DIVIDEND",
    "Geri Alınan Payların Elden Çıkarılması": "SHARE_BUYBACK",
    "Pay Alım Teklifi Bilgi Formu": "M_AND_A",
    "Halka Arz Sonuçları": "CAPITAL_INCREASE",
    "Şirket Merkezi Değişikliği": "MANAGEMENT",
    "Ünvan Değişikliği": "MANAGEMENT",
}

# Keyword patterns (regex on normalised lower-case Turkish) for generic special-situation disclosures.
# Checked in order: the first match wins ("kredi sözleşmesi" is FINANCING, not a contract award;
# "toplu iş sözleşmesi" is LABOR). \b and negative look-aheads keep "yatırımcı" out of INVESTMENT.
KEYWORD_CATEGORY = [
    ("LABOR", (r"toplu is sozlesme", r"\bgrev", r"sendika")),
    ("PLANNED_MAINTENANCE", (r"planli bakim", r"periyodik bakim", r"yillik izin", r"envanter sayim")),
    ("CREDIT_RATING", (r"derecelendirme", r"kredi notu")),
    ("FINANCING", (r"\bkredi", r"sendikasyon", r"borclanma", r"tahvil", r"\bbono", r"eurobond", r"kira sertifika")),
    ("EARNINGS", (r"finansal tablo", r"finansal sonuc", r"finansal rapor", r"finansallar", r"bilanco")),
    ("RUMOR_RESPONSE", (r"medyada yer alan", r"basinda yer alan", r"haber(ler)? hakkinda", r"soylenti")),
    ("M_AND_A", (r"satin al", r"devral", r"birlesme", r"pay devi?r", r"hisse devi?r", r"ortaklik edin")),
    ("CONTRACT_AWARD", (r"siparis", r"ihale", r"sozlesme", r"is iliskisi", r"anlasma")),
    ("INVESTMENT", (r"\byatirim(?!ci)", r"fabrika", r"santral", r"kapasite", r"yeni hat", r"\bproje", r"\btesis")),
    ("LITIGATION_REGULATION", (r"\bdava", r"\bceza", r"sorusturma", r"rekabet kurul", r"\binceleme", r"spk karar")),
    ("OPERATIONS_DISRUPTION", (r"yangin", r"deprem", r"\bkaza\b", r"\bkazasi", r"\bariza", r"durdur", r"patlama")),
    ("DIVIDEND", (r"kar payi", r"temettu")),
    ("MANAGEMENT", (r"yonetim kurulu", r"genel mudur", r"ust yonetim", r"\batama", r"ust duzey yonetici",
                    r"gorev dagilimi", r"gorev degisikli", r"\batanma")),
    ("OPERATING_DATA", (r"yolcu istatistik", r"\btrafik", r"uretim verisi", r"satis adet")),
]

# Administrative routine: not news for this project (excluded by default)
ROUTINE_TITLES = {
    "Pay Dışında Sermaye Piyasası Aracı İşlemlerine İlişkin Bildirim (Faiz İçeren)",
    "Pay Dışında Sermaye Piyasası Aracı İşlemlerine İlişkin Bildirim (Faizsiz)",
    "Şirket Genel Bilgi Formu", "Sorumluluk Beyanı (Konsolide)", "Sorumluluk Beyanı (Konsolide Olmayan)",
    "Faaliyet Raporu (Konsolide)", "Faaliyet Raporu (Konsolide Olmayan)", "Faaliyet Raporu Sorumluluk Beyanı",
    "Yatırım Kuruluşu Varant - Sertifika - Senetlerine İlişkin Bildirim", "Değerleme Raporu ",
    "Bağımsız Denetim Kuruluşunun Belirlenmesi", "İhraç Tavanına İlişkin Bildirim",
    "Borçlanma Araçları, Yatırım Fonları ve Varant İtfa/Kupon/Getiri/ Nakdi Uzlaşı Ödeme İşlemleri",
    "Katılım Finansı İlkeleri Bilgi Formu ", "Borsada İşlem Gören Tipe Dönüşüm Duyurusu",
    "Piyasa Yapıcılığı Kapsamında Gerçekleştirilen İşlemler Bildirimi", "BISTECH Pay Piyasası Alım Satım Sistemi Duyurusu",
    "Kayıtlı Sermaye Tavanı İşlemlerine İlişkin Bildirim", "Borçlanma Araçlarının / Kira Sertifikalarının İşlem Görmeye Başlaması",
    "Finansal Takvim", "Kurumsal Yönetim İlkelerine Uyum Derecelendirmesi", "Kurumsal Yönetim Uyum Raporu",
    "Kurumsal Yönetim Bilgi Formu", "Sürdürülebilirlik Uyum Raporu", "Yönetim Kurulu Komiteleri",
    "Kurumsal Yönetim Bilgi Formu (Güncelleme) - Yönetim Kurulu-2",
    "Kurumsal Yönetim Bilgi Formu (Güncelleme) - Yönetim Kurulu-1", "Kamuyu Aydınlatma Platformu Duyurusu",
    "Tertip İhraç Belgesi", "İhraç Belgesi", "Esas Sözleşme Tadili", "Esas Sözleşme", "Sürdürülebilirlik Raporu",
    "Hak Kullanımı", "Herhangi Bir Otoriteye Mali Tablo Verilmesi", "Likidite Sağlayıcılık Kapsamındaki İşlemler",
    "TSRS Uyumlu Sürdürülebilirlik Raporu", "Merkezi Kayıt Kuruluşu A.Ş. Duyurusu", "VİOP İşlem İptali Duyuruları",
    "Entegre Rapor", "Varantların veya Sertifikaların İşlem Görmeye Başlaması",
    "Endekslerde Kullanılan Fiili Dolaşımdaki Pay Oranı Değişiklikleri", "Temerrüt İşlemi", "İşlem İptali",
    "Yeşil veya Sürdürülebilir Temalı Sermaye Piyasası Aracına İlişkin Bildirim", "Borsa İstanbul A.Ş. Duyurusu",
    "Tasarruf Sahiplerine Satış Duyurusu", "Fiyat Tespit Raporu", "Finansal Rapor Bildirimi",
    "Bilgilendirme Politikası", "Portföy Sınırlamalarına Uyumun Kontrolü", "Pay  Satış Bilgi Formu",
    "Hak Kullanım Süreç İptal Bildirimi", "Ayrılma Hakkı Kullanımına İlişkin Bildirim", "Yatırımcı Raporu",
    "İç Yönerge", "Yetki ve İzin Belgelerine İlişkin Bildirim",
}
ROUTINE_TITLES = {t.strip() for t in ROUTINE_TITLES}     # KAP titles sometimes carry a trailing space
_KEYWORD_RE = [(cat, re.compile("|".join(pats))) for cat, pats in KEYWORD_CATEGORY]

# Disclosures filed as an operations disruption that are not a risk event (team decision 2026-11-25:
# planned maintenance is not a disruption). Checked on the summary of every OPERATIONS_DISRUPTION item,
# whether it was classified by its KAP title or by keywords.
NOT_DISRUPTION = [
    ("PLANNED_MAINTENANCE", re.compile(r"planli bakim|periyodik bakim|bakim calisma|yillik izin|envanter|"
                                       r"\bsayim|stok planlama")),
    ("OPERATIONS_RESUMED", re.compile(r"devreye al|faaliyete gec|yeniden basla")),
    ("DONATION", re.compile(r"bagis|yardim|destek|protokol")),     # donations / support programmes
]

CATEGORIES = sorted(set(TITLE_CATEGORY.values()) | {c for c, _ in KEYWORD_CATEGORY} |
                    {"SPECIAL_SITUATION_OTHER", "OTHER", "ROUTINE", "PLANNED_MAINTENANCE", "OPERATIONS_RESUMED",
                     "DONATION"})

_TR = str.maketrans("ıİşŞğĞüÜöÖçÇâÂîÎ", "iissgguuoocc aaii".replace(" ", ""))


def normalise(s: str | None) -> str:
    return " ".join((s or "").translate(_TR).lower().split())


def classify(title: str | None, summary: str | None) -> str:
    cat = _classify(title, summary)
    if cat == "OPERATIONS_DISRUPTION":
        text = normalise(summary)
        for other, rx in NOT_DISRUPTION:
            if rx.search(text):
                return other
    return cat


def _classify(title: str | None, summary: str | None) -> str:
    t = (title or "").strip()
    if t in TITLE_CATEGORY:
        return TITLE_CATEGORY[t]
    if t in ROUTINE_TITLES or t.startswith("İzahname") or t.startswith("Kurumsal Yönetim") \
            or t.startswith("Fiyat Tespit Raporuna"):
        return "ROUTINE"
    if t.startswith("Özel Durum Açıklaması"):
        text = normalise(summary)
        for cat, rx in _KEYWORD_RE:
            if rx.search(text):
                return cat
        return "SPECIAL_SITUATION_OTHER"
    return "OTHER"


def _codes(text: str | None) -> list[str]:
    return [TICKER_ALIASES.get(c.strip(), c.strip()) for c in (text or "").split(",") if c.strip()]


def build_news_index(src_dir: str | Path) -> pd.DataFrame:
    """Scan the KAP JSONL dump once and write data/news/kap_news.parquet (no page text, metadata only)."""
    universe = set(load_universe()["ticker"])
    rows = []
    for path in sorted(glob.glob(str(Path(src_dir) / "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                primary = [c for c in _codes(r.get("stock_code")) if c in universe]
                related = [c for c in _codes(r.get("related_stocks")) if c in universe and c not in primary]
                if not primary and not related:
                    continue
                cat = classify(r.get("title"), r.get("summary"))
                for t, rel in [(c, "primary") for c in primary] + [(c, "related") for c in related]:
                    rows.append({"disclosure_index": r["disclosure_index"], "publish_ts": r["publish_date"],
                                 "ticker": t, "relation": rel, "company": r.get("company_title"),
                                 "title": (r.get("title") or "").strip(), "summary": (r.get("summary") or "").strip(),
                                 "category": cat, "is_correction": bool(r.get("is_changed")),
                                 "disclosure_class": r.get("disclosure_class")})
    df = pd.DataFrame(rows).drop_duplicates(["disclosure_index", "ticker"])
    df["publish_ts"] = pd.to_datetime(df["publish_ts"])
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    df.sort_values("publish_ts").to_parquet(NEWS_PATH, index=False)
    return df


_NEWS = None


def load_news() -> pd.DataFrame:
    global _NEWS
    if _NEWS is None:
        _NEWS = pd.read_parquet(NEWS_PATH)
    return _NEWS


def query_news(ticker: str | None = None, topic: str | None = None, start=None, end=None,
               categories: list[str] | None = None, include_routine: bool = False,
               include_related: bool = False, limit: int = 15) -> dict:
    """Events published in [start, end] (end <= analysis date), newest first, plus counts per category."""
    df = load_news()
    s = pd.Timestamp(start or config.ANALYSIS_START)
    e = min(pd.Timestamp(end or config.AS_OF), pd.Timestamp(config.AS_OF))
    d = df[(df["publish_ts"] >= s) & (df["publish_ts"] < e + pd.Timedelta(days=1))]
    if ticker:
        d = d[d["ticker"] == ticker.strip().upper().replace(".IS", "")]
    if not include_related:
        d = d[d["relation"] == "primary"]
    if not include_routine and not (categories and "ROUTINE" in categories):
        d = d[d["category"] != "ROUTINE"]
    if categories:
        bad = [c for c in categories if c not in CATEGORIES]
        if bad:
            raise ValueError(f"unknown categories {bad}. Allowed: {CATEGORIES}")
        d = d[d["category"].isin(categories)]
    if topic:
        q = normalise(topic)
        if q.upper() in CATEGORIES:
            d = d[d["category"] == q.upper()]
        else:
            text = (d["title"] + " " + d["summary"]).map(normalise)
            d = d[text.str.contains(q, regex=False)]
    counts = d["category"].value_counts().to_dict()
    d = d.sort_values("publish_ts", ascending=False)
    shown = d.head(limit)
    events = pd.DataFrame({
        "published": shown["publish_ts"].dt.strftime("%Y-%m-%d %H:%M"),
        "ticker": shown["ticker"], "category": shown["category"], "title": shown["title"],
        "summary": shown["summary"].str.slice(0, 120), "kap_id": shown["disclosure_index"],
        "correction": shown["is_correction"]})
    return {"source": "KAP (Kamuyu Aydınlatma Platformu) disclosures, official and public",
            "period": [str(s.date()), str(e.date())], "n_events": int(len(d)), "n_shown": int(len(shown)),
            "counts_by_category": counts, "events": events,
            "link_template": KAP_URL.format("<kap_id>"),
            "evidence_rule": "a disclosure is the company's own statement: context, not a verified fact; it does "
                             "not indicate a price direction"}
