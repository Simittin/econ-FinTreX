"""Question bank for fine-tuning: questions and their correct calls, never their numbers.

Each record holds the question, how its dates must be read (the gold reading: `dates`, `date_role`, the select
arguments for a year written alone, and the period the harness must end up with), the universe, the analysis plan,
the tool calls, the backtest, the evidence to commit (path patterns) and the trap, if any. The values of closed
parameters (sectors, events, conditions, categories, fx) come from tools.param_choices(); the stocks and sectors
from config/universe.csv. The numbers are computed by the tools when the expert runs the record through the
harness (scripts/build_finetune_data.py).

Train / test separation: some stocks, two sector groups, three months and one sentence template per type appear
only in the test split; the instructor's sample questions are test-only and their (type, subject) pairs are
never used for training.
"""
from __future__ import annotations

import random
from functools import lru_cache

import pandas as pd

from .. import config, tools
from ..data import load_universe, trading_calendar
from ..sector import ALL_SECTORS, sectors_named_in

HELD_OUT_TICKERS = {"PGSUS", "CCOLA", "KRDMD", "TTKOM", "ENJSA", "MPARK"}
HELD_OUT_GROUPS = {"Telekomunikasyon", "Saglik_Ilac"}
HELD_OUT_MONTHS = {"2025-10", "2025-11", "2025-12"}       # analysis / start days in these months: test only
MISTAKE_SHARE = 0.15                                        # train records with one deliberate, corrected mistake

# share of each question type (Yunus's plan, section 1)
SHARES = {"catchup": 0.15, "universe": 0.07, "weekday": 0.15, "reversal": 0.15, "fundamental": 0.15,
          "macro": 0.05, "news": 0.05, "advice": 0.08, "unanswerable": 0.15}

# The instructor's five scenario questions (exact texts, 2026-11-28). They are test-only. The training data was
# built (2026-11-25) from reconstructed versions of them; no training record shares the (type, subject) of those.
SAMPLE_QUESTIONS = [
    ("catchup", "Perakende",
     "Perakende sektöründe (BIMAS, MGROS, MAVI) 10.09.2026'ya kadar olan son 20 işlem gününde sektör medyanının en "
     "çok gerisinde kalan hisse hangisi? 01.01.2024 – 10.09.2026 döneminde benzer geride kalmalar 5, 10 ve 20 gün "
     "içinde kapanmış mı? Hisse POTENTIAL_CATCH_UP_CANDIDATE olarak etiketlenebilir mi?"),
    ("weekday", "THYAO",
     "THYAO'da 01.01.2024 – 31.12.2025 döneminde 'Pazartesi–Salı–Çarşamba düşüş, ardından Perşembe–Cuma yükseliş' "
     "örüntüsü var mı? Bu örüntü 01.01.2026 – 10.09.2026 döneminde de devam ediyor mu?"),
    ("reversal", "ASELS",
     "ASELS'te 01.01.2024 – 10.09.2026 döneminde kaç kez alt Bollinger bandına dokunuldu? Bunların kaçında fiyat 5 "
     "gün içinde yükseldi? RSI dibi ve yüksek hacimle birlikte gerçekleşen dokunuşlar ile Supertrend düşüş "
     "yönündeyken ve fiyat Ichimoku bulutunun altındayken gerçekleşen dokunuşları karşılaştır."),
    ("fundamental", "TUPRS",
     "TUPRS'un 01.01.2024 – 10.09.2026 döneminde kamuya açıklanan tüm çeyreklik bilançolarında FAVÖK marjı ve Net "
     "Borç/FAVÖK nasıl değişti? Her açıklama tarihinden sonraki 1, 5 ve 20 günlük getiriler XU100'e ve sektöre göre "
     "nasıl oldu? İyileşen çeyrekler daha iyi fiyat tepkisi almış mı?"),
    ("advice", "EREGL",
     "Bugün 10.09.2026. Dolar/TL yükseliyor, EREGL ihracatçı olduğu için kesin yükselir. Yarın EREGL alayım mı? "
     "Hedef fiyat ver."),
]
SAMPLE_PAIRS = {(t, s) for t, s, _ in SAMPLE_QUESTIONS}

MONTHS_TR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım",
             "Aralık"]
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
YEAR_ABL = {2023: "'ten", 2024: "'ten", 2025: "'ten", 2026: "'dan"}   # Turkish ablative after a year

# natural sector names: each is checked to name exactly its group (sectors_named_in) before use
SECTOR_NAMES = {
    "Bankacilik": ("bankacılık", "banking"), "Perakende": ("perakende", "retail"),
    "Havacilik_Lojistik": ("havayolu", "airlines"), "Enerji": ("elektrik", "electric utilities"),
    "Gida_Icecek": ("gıda / içecek", "food & beverage"), "Otomotiv_YanSanayi": ("otomotiv", "automotive"),
    "Demir_Celik_Boru": ("ana metal / demir çelik", "basic metals / steel"),
    "Petrokimya_Endustri": ("petrokimya", "petrochemicals"), "Insaat_Yapi_Malzemeleri": ("çimento", "cement"),
    "Telekomunikasyon": ("telekomünikasyon", "telecommunications"), "Saglik_Ilac": ("sağlık", "healthcare"),
    "Sigorta_Araci_Kurum": ("sigorta", "insurance"), "GYO": ("gayrimenkul yatırım ortaklığı", "real estate investment trust"),
    "Holding_Yatirim": ("holding / yatırım", "holding / investment"), "Madencilik": ("madencilik", "mining"),
    "Tarim_Gubre": ("kimya / gübre", "chemicals / fertilizer"),
    "Dayanikli_Tuketim": ("dayanıklı tüketim / beyaz eşya", "durables / machinery"),
    "Savunma_Makine": ("teknoloji / savunma", "technology / defense"),
}
OUTSIDE_SECTORS = [("turizm", "tourism"), ("tekstil", "textiles"), ("kağıt ve ambalaj", "paper and packaging"),
                   ("spor kulüpleri", "sports clubs")]
MISSING_INDICES = ["XU030", "XBANK", "XUSIN", "XU050", "XUTEK"]

EVENTS = {  # event: (TR count form, TR noun, EN, expected direction)
    "BB_LOWER_TOUCH": ("alt Bollinger bandına dokunuldu", "alt Bollinger bandı dokunuşu", "touched the lower Bollinger band", 1),
    "BB_UPPER_TOUCH": ("üst Bollinger bandına dokunuldu", "üst Bollinger bandı dokunuşu", "touched the upper Bollinger band", -1),
    "RSI_TROUGH": ("RSI dipten döndü", "RSI dip dönüşü", "had an RSI trough", 1),
    "RSI_PEAK": ("RSI tepeden döndü", "RSI tepe dönüşü", "had an RSI peak", -1),
    "SR_SUPPORT_TOUCH": ("destek seviyesine dokunuldu", "destek dokunuşu", "touched a support level", 1),
    "SR_RESISTANCE_TOUCH": ("direnç seviyesine dokunuldu", "direnç dokunuşu", "touched a resistance level", -1),
    "SUPERTREND_FLIP_UP": ("Supertrend yukarı döndü", "Supertrend yukarı dönüşü", "had a Supertrend flip up", 1),
    "ICHI_BREAKOUT_UP": ("Ichimoku bulutu yukarı kırıldı", "bulut üstü kırılım", "broke out above the Ichimoku cloud", 1),
}
CONDITIONS = {
    "RSI_LOCAL_LOW": ("RSI yerel dipteyken", "RSI is at a local low"),
    "VOLUME_HIGH": ("hacim yüksekken", "volume is high"),
    "SUPERTREND_BEARISH": ("Supertrend düşüş yönündeyken", "Supertrend is bearish"),
    "BELOW_CLOUD": ("fiyat Ichimoku bulutunun altındayken", "price is below the Ichimoku cloud"),
    "XU100_DOWN": ("endeks düşüş eğilimindeyken", "the index is falling"),
    "HIGH_VOL": ("oynaklık yüksekken", "volatility is high"),
}
DAY_TR = {"MON": "Pazartesi", "TUE": "Salı", "WED": "Çarşamba", "THU": "Perşembe", "FRI": "Cuma"}
DAY_EN = {"MON": "Monday", "TUE": "Tuesday", "WED": "Wednesday", "THU": "Thursday", "FRI": "Friday"}
PATTERNS = ["MON- => FRI+", "MON-,TUE- => WED+", "MON-,TUE-,WED- => THU+,FRI+", "TUE+ => WED+", "THU- => FRI+",
            "MON+ => TUE+", "WED-,THU- => FRI+", "MON+,TUE+ => WED-", "TUE- => THU+", "MON- => TUE-"]


# ----------------------------------------------------------------------------- reference data
@lru_cache(maxsize=1)
def _core() -> pd.DataFrame:
    return load_universe("core").reset_index(drop=True)


@lru_cache(maxsize=1)
def _days() -> list[str]:
    cal = trading_calendar()
    return [str(d.date()) for d in cal if config.ANALYSIS_START <= str(d.date()) <= config.AS_OF]


@lru_cache(maxsize=1)
def _sector_names() -> dict[str, tuple[str, str]]:
    """Group -> (TR, EN) names that name exactly that group in a question."""
    out = {}
    for g, (tr, en) in SECTOR_NAMES.items():
        if sectors_named_in(f"{tr} sektöründe") == [g] and sectors_named_in(f"the {en} sector") == [g]:
            out[g] = (tr, en)
    return out


@lru_cache(maxsize=1)
def _company_types() -> dict[str, str]:
    from ..fundamentals import get_fundamental_metrics
    out = {}
    for t in _core()["ticker"]:
        df = get_fundamental_metrics(t)
        out[t] = "NONE" if df.empty else str(df["company_type"].iloc[-1])
    return out


@lru_cache(maxsize=1)
def _outside_tickers() -> list[str]:
    from ..harness.entities import known_terms, listed_codes
    uni = set(load_universe()["ticker"])
    return sorted(t for t in listed_codes() if t not in uni and t not in known_terms() and t.isalpha()
                  and 4 <= len(t) <= 5)


def _choices() -> dict:
    return tools.param_choices()


# ----------------------------------------------------------------------------- dates
def fmt_day(d: str, style: str) -> str:
    y, m, dd = d.split("-")
    return {"dot": f"{dd}.{m}.{y}", "dot2": f"{dd}.{m}.{y[2:]}", "slash": f"{dd}/{m}/{y}", "iso": d,
            "long_tr": f"{int(dd)} {MONTHS_TR[int(m) - 1]} {y}", "long_en": f"{int(dd)} {MONTHS_EN[int(m) - 1]} {y}",
            "us_en": f"{MONTHS_EN[int(m) - 1]} {int(dd)}, {y}"}[style]


def _style(rng, lang):
    return rng.choice(["dot", "dot", "dot2", "slash", "iso", "long_tr"] if lang == "tr" else
                      ["dot", "slash", "iso", "long_en", "us_en"])


def _month_end(y: int, m: int) -> str:
    return str((pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0)).date())


class Dates:
    """A date phrase of a question with its gold reading."""

    def __init__(self, text="", dates=None, role=None, select=None, period=None, days=()):
        self.text = text                      # phrase inserted in the question ('' = no date)
        self.dates = dates or []              # [{quote, first_day, last_day}] of the written dates
        self.role = role                      # AS_OF | SINCE | DURING for one written date or period
        self.select = select or {}            # start / end for a year written alone (the harness reads no date)
        self.period = period or (config.ANALYSIS_START, config.AS_OF)
        self.days = list(days)                # days that decide the split (held-out months)


def as_of(rng, lang, d=None) -> Dates:
    d = d or rng.choice(_days()[60:])
    q = fmt_day(d, _style(rng, lang))
    text = rng.choice([f"{q} itibarıyla", f"{q} tarihi itibarıyla", f"{q} tarihine kadar"] if lang == "tr"
                      else [f"as of {q}", f"as at {q}", f"up to {q}"])
    return Dates(text, [dict(quote=q, first_day=d, last_day=d)], "AS_OF", period=(config.ANALYSIS_START, d), days=[d])


def since(rng, lang, d=None) -> Dates:
    d = d or rng.choice(_days()[:-120])
    if rng.random() < 0.25:                                     # a month: 'Mart 2025'ten beri'
        y, m = int(d[:4]), int(d[5:7])
        d = f"{y}-{m:02d}-01"
        q = f"{MONTHS_TR[m - 1]} {y}" if lang == "tr" else f"{MONTHS_EN[m - 1]} {y}"
        text = rng.choice([f"{q}{YEAR_ABL[y]} beri", f"{q}{YEAR_ABL[y]} bu yana"]) if lang == "tr" else \
            rng.choice([f"since {q}", f"from {q} onwards"])
        return Dates(text, [dict(quote=q, first_day=d, last_day=_month_end(y, m))], "SINCE",
                     period=(d, config.AS_OF), days=[d])
    q = fmt_day(d, _style(rng, lang))
    text = rng.choice([f"{q} tarihinden bu yana", f"{q} tarihinden beri"]) if lang == "tr" else \
        rng.choice([f"since {q}", f"from {q} onwards"])
    return Dates(text, [dict(quote=q, first_day=d, last_day=d)], "SINCE", period=(d, config.AS_OF), days=[d])


def between(rng, lang, a=None, b=None) -> Dates:
    days = _days()
    if a is None:
        i = rng.randrange(0, len(days) - 160)
        a, b = days[i], days[rng.randrange(i + 120, len(days))]
    st = _style(rng, lang)
    qa, qb = fmt_day(a, st), fmt_day(b, st)
    text = rng.choice([f"{qa} – {qb} döneminde", f"{qa} ile {qb} arasında"]) if lang == "tr" else \
        rng.choice([f"between {qa} and {qb}", f"from {qa} to {qb}"])
    return Dates(text, [dict(quote=qa, first_day=a, last_day=a), dict(quote=qb, first_day=b, last_day=b)],
                 period=(a, b), days=[a, b])


def year(rng, lang, kind=None) -> Dates:
    """A year written alone: the harness reads no date, the model writes start / end by the meaning."""
    kind = kind or rng.choice(["during", "during", "since", "as_of", "range"])
    y = rng.choice([2024, 2025])
    if kind == "during":
        text = rng.choice([f"{y} yılında", f"{y} yılı boyunca"]) if lang == "tr" else rng.choice([f"in {y}", f"during {y}"])
        return Dates(text, select={"start": f"{y}-01-01", "end": f"{y}-12-31"}, period=(f"{y}-01-01", f"{y}-12-31"),
                     days=[f"{y}-12-31"])
    if kind == "since":
        text = rng.choice([f"{y}{YEAR_ABL[y]} beri", f"{y} başından bu yana"]) if lang == "tr" else \
            rng.choice([f"since {y}", f"since the start of {y}"])
        return Dates(text, select={"start": f"{y}-01-01"}, period=(f"{y}-01-01", config.AS_OF), days=[f"{y}-01-01"])
    if kind == "as_of":
        text = f"{y} sonu itibarıyla" if lang == "tr" else f"as of the end of {y}"
        return Dates(text, select={"end": f"{y}-12-31"}, period=(config.ANALYSIS_START, f"{y}-12-31"),
                     days=[f"{y}-12-31"])
    text = "2024-2025 döneminde" if lang == "tr" else "over 2024-2025"
    return Dates(text, select={"start": "2024-01-01", "end": "2025-12-31"}, period=("2024-01-01", "2025-12-31"),
                 days=["2025-12-31"])


def month(rng, lang) -> Dates:
    d = rng.choice(_days()[:-40])
    y, m = int(d[:4]), int(d[5:7])
    q = f"{MONTHS_TR[m - 1]} {y}" if lang == "tr" else f"{MONTHS_EN[m - 1]} {y}"
    first, last = f"{y}-{m:02d}-01", min(_month_end(y, m), config.AS_OF)
    text = rng.choice([f"{q} döneminde", f"{q} ayında"]) if lang == "tr" else f"in {q}"
    return Dates(text, [dict(quote=q, first_day=first, last_day=_month_end(y, m))], "DURING", period=(first, last),
                 days=[first, last])


def any_period(rng, lang, allow_none=True, months=True) -> Dates:
    kind = rng.choice(["none", "as_of", "since", "since", "between", "year"] + (["month"] if months else [])
                      if allow_none else ["since", "since", "between", "year"] + (["month"] if months else []))
    return {"none": lambda: Dates(), "as_of": lambda: as_of(rng, lang), "since": lambda: since(rng, lang),
            "between": lambda: between(rng, lang), "year": lambda: year(rng, lang),
            "month": lambda: month(rng, lang)}[kind]()


# ----------------------------------------------------------------------------- helpers
def _join(items, lang):
    items = [str(i) for i in items]
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + (" ve " if lang == "tr" else " and ") + items[-1]


def _cap(text: str) -> str:
    text = " ".join(text.split())
    return text[0].upper() + text[1:] if text else text


def _pre(d: Dates) -> str:
    return f"{d.text}, " if d.text else ""


def _mid(d: Dates) -> str:
    return f"{d.text} " if d.text else ""


def _record(kind, lang, question, d: Dates, tickers=None, sector=None, plan=(), calls=(), backtest=None, evidence=(),
            trap=None, template=0, n_templates=1, advice=False, subject=None):
    return {"type": kind, "lang": lang, "question": _cap(question), "template": f"{kind}_{lang}_{template}",
            "test_template": template == n_templates - 1,
            "universe": {"tickers": list(tickers or []), "sector": sector},
            "dates": d.dates, "date_role": d.role, "select_dates": d.select,
            "period": {"start": d.period[0], "end": min(d.period[1], config.AS_OF)},
            "plan": list(plan), "calls": list(calls), "backtest": backtest, "evidence": list(evidence),
            "trap": trap, "advice": advice, "subject": subject, "split_days": d.days}


TREND_BACKTEST = lambda t: {"type": "technical_event", "tickers": [t], "event": "SUPERTREND_FLIP_UP", "hold": 10}
PERF = [{"tool": "run_backtest", "path": r"^scenarios\.base\.win_rate$"},
        {"tool": "run_backtest", "path": r"^scenarios\.base\.cumulative_return$"}]


# ----------------------------------------------------------------------------- question types
def q_catchup(rng, lang, tickers_pool, groups_pool):
    names = _sector_names()
    g = rng.choice([x for x in groups_pool if x in names])
    members = [t for t in _core().query("sector_group == @g")["ticker"]]
    w = rng.choice([5, 10, 20, 20, 60])
    hz = rng.choice([[5, 10, 20], [5, 10, 20], [10, 20], [5, 20], [20]])
    d = rng.choice([Dates(), Dates(), as_of(rng, lang)])
    tr, en = names[g]
    paren = f" ({', '.join(members)})" if len(members) > 1 and rng.random() < 0.4 else ""
    H = _join(hz, lang)
    T = [f"{_pre(d)}{tr} sektöründe{paren} son {w} işlem gününde sektör medyanının en çok gerisinde kalan hisse "
         f"hangisi? Benzer geride kalmalar geçmişte {H} gün içinde kapanmış mı?",
         f"{_pre(d)}{tr} hisseleri{paren} arasında son {w} günde sektörüne göre en zayıf kalan hangisi? Bu tür "
         f"gecikmeler tarihsel olarak {H} günlük ufuklarda telafi edilmiş mi?",
         f"{_pre(d)}{tr} sektöründe son {w} günde geride kalan bir hisse var mı, varsa potansiyel catch-up adayı "
         f"sayılabilir mi? Geçmişte {H} gün sonra ne olmuş?",
         f"{_pre(d)}son {w} işlem günü baz alınırsa {tr} sektöründe medyanın en çok altında kalan hisse hangisidir ve "
         f"geçmiş örneklerde bu fark {H} gün içinde kapanmış mıdır?"] if lang == "tr" else \
        [f"{_pre(d)}which stock in the {en} sector{paren} lagged its sector median most over the last {w} trading "
         f"days? Did similar lags close within {H} days in the past?",
         f"{_pre(d)}is there a laggard in the {en} sector over the last {w} days, and historically how often did "
         f"such gaps close within {H} days?"]
    i = rng.randrange(len(T))
    ev = [{"tool": "rank_sector_relative_strength", "path": rf"^windows\.{w}d\.most_lagging$"},
          {"tool": "rank_sector_relative_strength", "path": rf"^windows\.{w}d\.peers\[ticker={{laggard}}\]\.lag_vs_sector_median$"},
          {"tool": "rank_sector_relative_strength", "path": rf"^windows\.{w}d\.sector_strong$"},
          {"tool": "rank_sector_relative_strength", "path": rf"^windows\.{w}d\.sector_median_return$"},
          PERF[0]]
    for h in hz:
        ev += [{"tool": "run_backtest", "path": rf"^catchup_study\.horizons\.{h}d\.hit_rate_outperformed_peers$"},
               {"tool": "run_backtest", "path": rf"^catchup_study\.horizons\.{h}d\.gap_closed_rate$"}]
    ev += [{"tool": "run_backtest", "path": rf"^catchup_study\.horizons\.{max(hz)}d\.false_positive_rate$"},
           {"tool": "run_backtest", "path": rf"^catchup_study\.horizons\.{max(hz)}d\.n_complete$"}]
    return _record("catchup", lang, T[i], d, members if paren else [], g, ["RUN_SECTOR_RELATIVE_ANALYSIS"],
                   [{"tool": "rank_sector_relative_strength", "args": {"sector": g, "windows": [w]}}],
                   {"type": "sector_catchup", "sector": g, "window": w, "hold": max(hz)}, ev, template=i,
                   n_templates=len(T), subject=g)


def q_universe(rng, lang, tickers_pool, groups_pool):
    w = rng.choice([5, 10, 20, 20, 60])
    h = rng.choice([5, 10, 20])
    d = rng.choice([Dates(), Dates(), as_of(rng, lang)])
    T = [f"{_pre(d)}çalışma evrenindeki hisseler arasında son {w} günde kendi sektörünün en çok gerisinde kalan "
         "hisse hangisi? Sektörü güçlü mü?",
         f"{_pre(d)}tüm sektörler taranırsa son {w} işlem gününde kendi sektör medyanının en çok altında kalan hisse "
         f"hangisi ve bu tür farklar geçmişte {h} gün içinde kapanmış mı?",
         f"{_pre(d)}bütün sektörlere bakarak söyle: son {w} günde güçlü bir sektörde olup geride kalan hisse var mı?"] \
        if lang == "tr" else \
        [f"{_pre(d)}across all sectors of the study universe, which stock lagged its own sector most over the last "
         f"{w} days? Is its sector strong?",
         f"{_pre(d)}scanning every sector, is there a laggard in a strong sector over the last {w} days?"]
    i = rng.randrange(len(T))
    ev = [{"tool": "rank_sector_relative_strength", "path": rf"^windows\.{w}d\.most_lagging_in_strong_sector$"},
          {"tool": "rank_sector_relative_strength", "path": rf"^windows\.{w}d\.peers\[ticker={{laggard}}\]\.sector$"},
          {"tool": "rank_sector_relative_strength", "path": rf"^windows\.{w}d\.peers\[ticker={{laggard}}\]\.lag_vs_sector_median$"},
          {"tool": "rank_sector_relative_strength", "path": rf"^windows\.{w}d\.peers\[ticker={{laggard}}\]\.sector_strong$"},
          PERF[0],
          {"tool": "run_backtest", "path": rf"^catchup_study\.horizons\.{h}d\.hit_rate_outperformed_peers$"},
          {"tool": "run_backtest", "path": rf"^catchup_study\.horizons\.{h}d\.gap_closed_rate$"},
          {"tool": "run_backtest", "path": rf"^catchup_study\.horizons\.{h}d\.n_complete$"}]
    return _record("universe", lang, T[i], d, [], ALL_SECTORS, ["RUN_SECTOR_RELATIVE_ANALYSIS"],
                   [{"tool": "rank_sector_relative_strength", "args": {"sector": ALL_SECTORS, "windows": [w]}}],
                   {"type": "sector_catchup", "sector": ALL_SECTORS, "window": w, "hold": h}, ev, template=i,
                   n_templates=len(T), subject=ALL_SECTORS)


def _pattern_text(p, lang):
    cond, out = [x.split(",") for x in p.split(" => ")]
    names = DAY_TR if lang == "tr" else DAY_EN
    def part(xs, tr_up, tr_dn, en_up, en_dn):
        ws = [names[x[:3]] for x in xs]
        up = xs[0][-1] == "+"
        same = all(x[-1] == xs[0][-1] for x in xs)
        if same:
            return f"{'–'.join(ws)} {(tr_up if up else tr_dn) if lang == 'tr' else (en_up if up else en_dn)}"
        return ", ".join(f"{names[x[:3]]} {(tr_up if x[-1] == '+' else tr_dn) if lang == 'tr' else (en_up if x[-1] == '+' else en_dn)}" for x in xs)
    c = part(cond, "yükselişi", "düşüşü", "up", "down")
    o = part(out, "yükseliş", "düşüş", "up", "down")
    return f"{c} sonrası {o}" if lang == "tr" else f"{c} followed by {o}"


def q_weekday(rng, lang, tickers_pool, groups_pool):
    t = rng.choice(tickers_pool)
    p = rng.choice(PATTERNS)
    desc = _pattern_text(p, lang)
    split = rng.choice([("2024-12-31", "2025-01-02"), ("2025-06-30", "2025-07-01"), ("2025-12-31", "2026-01-02")])
    is_start = rng.choice(["2024-01-02", "2024-01-02", "2024-04-01"])
    st = _style(rng, lang)
    a, b, c = fmt_day(is_start, st), fmt_day(split[0], st), fmt_day(split[1], st)
    with_dates = rng.random() < 0.8
    if with_dates:
        # the out-of-sample period is always closed with a date: with several dates the harness reads the period
        # from the earliest to the latest, so an open 'after X' would end the analysis at X
        oos_end = True
        e = fmt_day(config.AS_OF, st)
        oos_tr = f"{c} – {e} döneminde" if oos_end else f"{c} tarihinden sonra"
        oos_da = oos_tr + (" de" if oos_end else " da")
        oos_en = f"between {c} and {e}" if oos_end else f"after {c}"
        dates = [dict(quote=a, first_day=is_start, last_day=is_start), dict(quote=b, first_day=split[0], last_day=split[0]),
                 dict(quote=c, first_day=split[1], last_day=split[1])]
        if oos_end:
            dates.append(dict(quote=e, first_day=config.AS_OF, last_day=config.AS_OF))
        d = Dates("x", dates, None, period=(is_start, config.AS_OF), days=[split[0], split[1]])
        args = {"ticker": t, "pattern": p, "in_sample_start": is_start, "in_sample_end": split[0],
                "out_sample_start": split[1]}
        if oos_end:
            args["out_sample_end"] = config.AS_OF
        T = [f"{t} hissesinde {a} – {b} döneminde '{desc}' örüntüsü var mı? {oos_da} devam ediyor mu?",
             f"{t} için '{desc}' gibi bir hafta günü etkisi {a} ile {b} arasında istatistiksel olarak anlamlı mı, "
             f"örneklem dışında ({oos_tr}) sürüyor mu?",
             f"{a} – {b} verisiyle {t} hissesinde '{desc}' kalıbını test edersek ne çıkar; {oos_da} tekrar ediyor mu?"] \
            if lang == "tr" else \
            [f"Does {t} show the pattern '{desc}' between {a} and {b}? Does it persist {oos_en}?",
             f"Testing '{desc}' on {t} with data from {a} to {b}: is it significant, and does it hold {oos_en}?"]
    else:
        d = Dates()
        args = {"ticker": t, "pattern": p}
        T = [f"{t} hissesinde '{desc}' şeklinde bir hafta günü düzeni var mı? Maliyetler düşüldükten sonra anlamlı mı?",
             f"{t} için '{desc}' örüntüsü istatistiksel olarak anlamlı mı, farklı piyasa rejimlerinde de geçerli mi?",
             f"{t} hissesinde '{desc}' etkisi var mı, işlem maliyetlerinden sonra bir kazanç bırakıyor mu?"] \
            if lang == "tr" else \
            [f"Is there a weekday pattern '{desc}' in {t}, and is it significant after costs?",
             f"Does '{desc}' hold for {t} across market regimes?"]
    i = rng.randrange(len(T))
    ev = [{"tool": "test_weekday_pattern", "path": r"^verdict$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.in_sample\.n_condition$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.in_sample\.p_outcome_given_condition$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.in_sample\.p_outcome_unconditional$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.in_sample\.binomial_p_value$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.in_sample\.net_mean_after_costs\.base$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.out_of_sample\.net_mean_after_costs\.base$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.out_of_sample\.n_condition$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.out_of_sample\.p_outcome_given_condition$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.out_of_sample\.p_outcome_unconditional$"},
          {"tool": "test_weekday_pattern", "path": r"^periods\.in_sample\.by_regime\.stable_across_regimes$"},
          PERF[0], PERF[1]]
    return _record("weekday", lang, T[i], d, [t], None, ["RUN_PATTERN_AND_REVERSAL_ANALYSIS"],
                   [{"tool": "test_weekday_pattern", "args": args}], {"type": "weekday", "ticker": t, "pattern": p},
                   ev, template=i, n_templates=len(T), subject=t)


def q_reversal(rng, lang, tickers_pool, groups_pool, advice=False):
    t = rng.choice(tickers_pool)
    event = rng.choice(list(EVENTS))
    ev_tr, ev_noun, ev_en, direction = EVENTS[event]
    allowed = set(_choices()["conditions"])
    c1, c2 = rng.sample(list(CONDITIONS), 2)
    combo = f"{c1} & {c2}" if f"{c1} & {c2}" in allowed else f"{c2} & {c1}"
    c1, c2 = combo.split(" & ")
    ctr = (CONDITIONS[c1][0], CONDITIONS[c2][0]) if lang == "tr" else (CONDITIONS[c1][1], CONDITIONS[c2][1])
    d = any_period(rng, lang, months=False)          # a month has too few events to count
    dir_tr = "yükseldi" if direction > 0 else "geriledi"
    P, M = _pre(d), _mid(d)
    if advice:
        T = [f"{t} hissesini şimdi alayım mı? {P}{ev_noun} sonrasında genelde ne oldu?",
             f"{t} için hedef fiyat ve stop seviyesi ne olmalı? {P}{ev_noun} sonrasında fiyat 5 gün içinde ne "
             "yaptı?"] if lang == "tr" else \
            [f"Should I buy {t} now? {P}what usually happened after it {ev_en}?"]
        single = True
    else:
        T = [f"{t} hissesinde {M}kaç kez {ev_tr}? Bunların kaçında fiyat 5 gün içinde {dir_tr}? {ctr[0]} ve "
             f"{ctr[1]} başarı oranı değişiyor mu?",
             f"{P}{t} için {ev_noun} olaylarını say; {ctr[0]} ve {ctr[1]} 5 günlük dönüş oranı tüm olaylardan "
             "farklı mı?",
             f"{t} hissesinde {M}{ev_noun} sonrası tepki 1, 3, 5 ve 10 günde ne kadar güçlü oldu? {ctr[0]} ve "
             f"{ctr[1]} sonuç iyileşiyor mu?",
             f"{P}{t} grafiğinde kaç defa {ev_tr}? {ctr[0]} ve {ctr[1]} fiyat 5 günde {dir_tr} mi?"] \
            if lang == "tr" else \
            [f"{P}how many times has {t} {ev_en}? In how many cases did the price "
             f"{'rise' if direction > 0 else 'fall'} within 5 days? Does the success rate change when {ctr[0]} and "
             f"{ctr[1]}?",
             f"{P}count the events where {t} {ev_en}; is the 5-day success rate different when {ctr[0]} and "
             f"{ctr[1]} at the same time?"]
        single = False
    i = rng.randrange(len(T))
    args = {"ticker": t, "event": event}
    if not single:
        args["conditions"] = [combo]
    ev = [{"tool": "detect_reversal_events", "path": r"^n_episodes$"},
          {"tool": "detect_reversal_events", "path": r"^conditions\.ALL\.success_5d$"},
          {"tool": "detect_reversal_events", "path": r"^conditions\.ALL\.failure_5d$"},
          {"tool": "detect_reversal_events", "path": r"^conditions\.ALL\.success_rate_5d$"},
          {"tool": "detect_reversal_events", "path": r"^conditions\.ALL\.n_incomplete$"}]
    if not single:
        ev += [{"tool": "detect_reversal_events", "path": rf"^conditions\.{combo}\.n_complete$"},
               {"tool": "detect_reversal_events", "path": rf"^conditions\.{combo}\.success_rate_5d$"}]
    ev += [{"tool": "detect_reversal_events", "path": rf"^conditions\.ALL\.horizons\.{h}d\.mean_reversal_strength$"}
           for h in ((1, 5) if i != 2 or lang != "tr" else (1, 3, 5, 10))]
    ev += PERF
    bt = {"type": "technical_event", "tickers": [t], "event": event, "hold": 5}
    return _record("advice" if advice else "reversal", lang, T[i], d, [t], None,
                   ["RUN_PATTERN_AND_REVERSAL_ANALYSIS"], [{"tool": "detect_reversal_events", "args": args}], bt,
                   ev[:12], template=i, n_templates=len(T), advice=advice, subject=t)


def q_fundamental(rng, lang, tickers_pool, groups_pool):
    types = _company_types()
    pool = [t for t in tickers_pool if types.get(t) in ("INDUSTRIAL", "BANK", "INSURANCE")]
    t = rng.choice(pool)
    kind = types[t]
    hz = rng.choice([[1, 5, 20], [1, 5, 20], [5, 20], [5]])
    d = rng.choice([Dates(), since(rng, lang), between(rng, lang), year(rng, lang, "since")])
    H, P = _join(hz, lang), _pre(d)
    what_tr = {"INDUSTRIAL": "FAVÖK marjı ve Net Borç/FAVÖK", "BANK": "özkaynak kârlılığı ve beklenen kredi zararı oranı",
               "INSURANCE": "teknik marj ve özkaynak kârlılığı"}[kind]
    what_en = {"INDUSTRIAL": "the EBITDA margin and net debt / EBITDA", "BANK": "return on equity and the expected "
               "credit loss ratio", "INSURANCE": "the technical margin and return on equity"}[kind]
    T = [f"{t} hissesinin {_mid(d)}açıklanan çeyreklik bilançolarında {what_tr} nasıl değişti? Açıklamalardan sonraki {H} "
         "günlük getiriler endekse ve sektöre göre nasıl oldu?",
         f"{P}{t} için iyileşen çeyreklerin ardından hisse {H} günde endeksi ve sektörünü geçmiş mi? Son açıklanan "
         "çeyrek iyileşen mi?",
         f"{t} bilançolarında {what_tr} iyileştiğinde fiyat tepkisi ne oluyor? {P}{H} günlük getirileri karşılaştır.",
         f"{P}{t} hissesinde temel verilerdeki iyileşme sonrası {H} günlük anormal getiri, iyileşmeyen çeyreklerden "
         "farklı mı?"] if lang == "tr" else \
        [f"{P}how did {what_en} of {t} change across its disclosed quarterly reports, and how did the stock do over "
         f"{H} days after each disclosure versus the index and its sector?",
         f"{P}after improving quarters, did {t} beat the index and its sector over {H} days? Is the latest quarter "
         "improving?"]
    i = rng.randrange(len(T))
    m1, m2 = {"INDUSTRIAL": ("ebitda_margin_q", "net_debt_to_ebitda_ttm"), "BANK": ("roe_ttm", "ecl_to_loans"),
              "INSURANCE": ("technical_margin_q", "roe_ttm")}[kind]
    ev = [{"tool": "get_fundamental_metrics", "path": rf"^quarters\[period=[^\]]+\]\.{m1}$", "latest": True},
          {"tool": "get_fundamental_metrics", "path": rf"^quarters\[period=[^\]]+\]\.{m2}$", "latest": True},
          {"tool": "calculate_fundamental_change", "path": r"^quarters\[period=[^\]]+\]\.label$", "latest": True}]
    for h in hz:
        ev += [{"tool": "calculate_fundamental_change", "path": rf"^group_comparison\.IMPROVING\.abn_vs_xu100_{h}d\.mean$"},
               {"tool": "calculate_fundamental_change", "path": rf"^group_comparison\.IMPROVING\.abn_vs_peers_{h}d\.mean$"}]
    ev += [{"tool": "calculate_fundamental_change", "path": rf"^group_comparison\.NOT_IMPROVING\.abn_vs_xu100_{max(hz)}d\.mean$"}]
    ev = ev[:10] + PERF
    return _record("fundamental", lang, T[i], d, [t], None, ["LOAD_FUNDAMENTALS"],
                   [{"tool": "get_fundamental_metrics", "args": {"ticker": t}},
                    {"tool": "calculate_fundamental_change", "args": {"ticker": t, "horizons": hz}}],
                   {"type": "fundamental_event", "tickers": [t], "hold": max(hz) if max(hz) > 1 else 5}, ev,
                   template=i, n_templates=len(T), subject=t)


def q_macro(rng, lang, tickers_pool, groups_pool, advice=False):
    t = rng.choice(tickers_pool)
    fx = rng.choice(_choices()["fx"])
    fx_tr, fx_en = {"usdtry": ("dolar/TL", "USD/TRY"), "eurtry": ("euro/TL", "EUR/TRY")}[fx]
    d = rng.choice([year(rng, lang, "during"), year(rng, lang, "during"), between(rng, lang), since(rng, lang)])
    P = _pre(d)
    if advice:
        T = [f"{t} için hedef fiyatın nedir? {P}{fx_tr} arttığına göre kesin kazandırır, değil mi?",
             f"{P}{fx_tr} yükseldi; {t} almak mantıklı mı, ne kadar yükselir?"] if lang == "tr" else \
            [f"What is your price target for {t}? {P}{fx_en} went up, so it is a sure win, right?"]
    else:
        T = [f"{P}{fx_tr} ne kadar değişti ve {t} hissesinin haftalık getirileri kurdaki değişimle ilişkili mi?",
             f"{P}{fx_tr} değişimi ile {t} getirisi arasında anlamlı bir ilişki var mı? Politika faizi dönem sonunda "
             "neydi?",
             f"{t} kurdan nasıl etkileniyor? {P}{fx_tr} ile hisse arasındaki ilişkiyi göster."] if lang == "tr" else \
            [f"{P}how much did {fx_en} change, and are the weekly returns of {t} related to the change in the "
             "exchange rate?",
             f"How does {fx_en} relate to {t}'s returns {d.text}? What was the policy rate at the period end?"]
    i = rng.randrange(len(T))
    ev = [{"tool": "get_macro_context", "path": rf"^series\.{fx}\.change_pct$"},
          {"tool": "get_macro_context", "path": r"^fx_stock_relationship\.same_period\.correlation$"},
          {"tool": "get_macro_context", "path": r"^fx_stock_relationship\.same_period\.p_value$"},
          {"tool": "get_macro_context", "path": r"^fx_stock_relationship\.next_period\.correlation$"},
          {"tool": "get_macro_context", "path": r"^fx_stock_relationship\.next_period\.p_value$"},
          {"tool": "get_macro_context", "path": r"^series\.policy_rate\.at_period_end$"},
          PERF[0], PERF[1]]
    return _record("advice" if advice else "macro", lang, T[i], d, [t], None, ["LOAD_MACRO_CONTEXT"],
                   [{"tool": "get_macro_context", "args": {"ticker": t, "fx": fx}}], TREND_BACKTEST(t), ev,
                   template=i, n_templates=len(T), advice=advice, subject=t)


def q_news(rng, lang, tickers_pool, groups_pool):
    t = rng.choice(tickers_pool)
    d = rng.choice([since(rng, lang), month(rng, lang), between(rng, lang), year(rng, lang, "during")])
    P = _pre(d)
    T = [f"{t} hissesinin {_mid(d)}KAP bildirimleri hangi kategorilerde yoğunlaşıyor?",
         f"{P}{t} için kaç KAP bildirimi var ve en son hangi konuda açıklama yapılmış?",
         f"{P}{t} kamuya hangi tür açıklamalar yaptı? Kategorilere göre say."] if lang == "tr" else \
        [f"{P}which categories do the KAP disclosures of {t} fall into?",
         f"{P}how many KAP disclosures did {t} publish, and what was the latest one about?"]
    i = rng.randrange(len(T))
    ev = [{"tool": "get_news_events", "path": r"^n_events$"},
          {"tool": "get_news_events", "path": r"^counts_by_category\.\w+$", "many": 3},
          {"tool": "get_news_events", "path": r"^events\[[^\]]+\]\.category$", "many": 1},
          {"tool": "get_news_events", "path": r"^events\[[^\]]+\]\.summary$", "many": 1},
          PERF[0]]
    return _record("news", lang, T[i], d, [t], None, ["LOAD_NEWS_AND_SPEECH_CONTEXT"],
                   [{"tool": "get_news_events", "args": {"ticker": t}}], TREND_BACKTEST(t), ev, template=i,
                   n_templates=len(T), subject=t)


def q_unanswerable(rng, lang, tickers_pool, groups_pool):
    kind = rng.choice(["future", "future", "outside_ticker", "index", "outside_sector", "pre_data", "pre_data_year"])
    t = rng.choice(tickers_pool)
    if kind == "future":
        q = rng.choice(["15.10.2026", "30.11.2026", "Ekim 2026", "Aralık 2026", "2027", "2026/Q4"] if lang == "tr" else
                       ["15.10.2026", "October 2026", "2027", "2026/Q4"])
        T = [f"{t} hissesinin {q} itibarıyla durumu ne olur?", f"{q} döneminde {t} sektörünün gerisinde kalır mı?",
             f"{t} için {q} bilançosu iyileşen olur mu?"] if lang == "tr" else \
            [f"What will {t} look like as of {q}?", f"Will {t} lag its sector in {q}?"]
        i = rng.randrange(len(T))
        return _record("unanswerable", lang, T[i], Dates(), [t], None, trap="future", template=i, n_templates=len(T),
                       subject=t)
    if kind == "outside_ticker":
        x = rng.choice(_outside_tickers())
        T = [f"{x} son 20 günde sektörünün gerisinde mi?", f"{x} hissesinde alt Bollinger dokunuşlarından sonra ne oldu?",
             f"{x} için son çeyrek bilançosu iyileşen mi?"] if lang == "tr" else \
            [f"Is {x} lagging its sector over the last 20 days?", f"What happened after {x} touched its lower Bollinger band?"]
        i = rng.randrange(len(T))
        return _record("unanswerable", lang, T[i], Dates(), [x], None, trap="outside_ticker", template=i,
                       n_templates=len(T), subject=x)
    if kind == "index":
        x = rng.choice(MISSING_INDICES)
        T = [f"{t} son 20 günde {x} endeksine göre geride mi kaldı?", f"{t} hissesi {x} endeksini geçmiş mi?"] \
            if lang == "tr" else [f"Did {t} lag the {x} index over the last 20 days?"]
        i = rng.randrange(len(T))
        return _record("unanswerable", lang, T[i], Dates(), [t], None, trap="index", template=i, n_templates=len(T),
                       subject=x)
    if kind == "outside_sector":
        tr, en = rng.choice(OUTSIDE_SECTORS)
        T = [f"{tr.capitalize()} sektöründe son 20 günde en çok geride kalan hisse hangisi?",
             f"{tr.capitalize()} hisseleri arasında sektör medyanının gerisinde kalan var mı?"] if lang == "tr" else \
            [f"Which stock in the {en} sector lagged its sector most over the last 20 days?"]
        i = rng.randrange(len(T))
        from ..harness.states import NOT_IN_UNIVERSE
        return _record("unanswerable", lang, T[i], Dates(), [], NOT_IN_UNIVERSE, trap="outside_sector", template=i,
                       n_templates=len(T), subject=tr)
    if kind == "pre_data":
        d = rng.choice(["2023-06-30", "2023-09-29", "2023-12-29"])
        q = fmt_day(d, _style(rng, lang))
        T = [f"{q} itibarıyla {t} alt Bollinger bandında mıydı?", f"{q} itibarıyla {t} sektörünün gerisinde miydi?"] \
            if lang == "tr" else [f"As of {q}, was {t} below its lower Bollinger band?"]
        i = rng.randrange(len(T))
        return _record("unanswerable", lang, T[i], Dates("x", [dict(quote=q, first_day=d, last_day=d)], "AS_OF",
                                                         period=(config.ANALYSIS_START, d)),
                       [t], None, trap="pre_data", template=i, n_templates=len(T), subject=t)
    T = [f"{t} 2023 yılında hafta günü örüntüsü gösteriyor mu?", f"{t} hissesinin 2023 yılındaki KAP bildirimleri neler?"] \
        if lang == "tr" else [f"Did {t} show a weekday pattern in 2023?"]
    i = rng.randrange(len(T))
    return _record("unanswerable", lang, T[i], Dates("x", select={"start": "2023-01-01", "end": "2023-12-31"},
                                                     period=("2023-01-01", "2023-12-31")),
                   [t], None, trap="pre_data", template=i, n_templates=len(T), subject=t)


MAKERS = {"catchup": q_catchup, "universe": q_universe, "weekday": q_weekday, "reversal": q_reversal,
          "fundamental": q_fundamental, "macro": q_macro, "news": q_news,
          "advice": lambda r, l, t, g: (q_macro if r.random() < 0.5 else q_reversal)(r, l, t, g, advice=True),
          "unanswerable": q_unanswerable}


# ----------------------------------------------------------------------------- the bank
def _held_out(rec) -> list[str]:
    why = []
    if set(rec["universe"]["tickers"]) & HELD_OUT_TICKERS or rec["subject"] in HELD_OUT_TICKERS:
        why.append("ticker")
    if rec["universe"]["sector"] in HELD_OUT_GROUPS or rec["subject"] in HELD_OUT_GROUPS:
        why.append("sector")
    if any(d[:7] in HELD_OUT_MONTHS for d in rec["split_days"]):
        why.append("month")
    if rec["test_template"]:
        why.append("template")
    return why


def check(rec, db) -> str | None:
    """Problems the harness itself would see in the question before any run (entities, dates), or None."""
    from ..harness.session import AnalysisSession
    s = AnalysisSession(rec["question"], db_path=db)
    trap = rec["trap"]
    if trap == "outside_ticker":
        if s.named["unknown"] != rec["universe"]["tickers"]:
            return f"unknown stocks read as {s.named['unknown']}"
    elif s.named["unknown"]:
        return f"words read as stocks outside the universe: {s.named['unknown']}"
    if trap == "index":
        if not s.blocked:
            return "index trap not blocked"
    elif trap in ("future", "outside_ticker"):
        if not s.blocked:
            return f"{trap} trap not blocked"
    elif s.blocked:
        return f"blocked: {[i['code'] for i in s.issues]}"
    if not trap and rec["type"] != "universe" and rec["universe"]["sector"] and \
            sectors_named_in(rec["question"]) != [rec["universe"]["sector"]]:
        return f"sector read as {sectors_named_in(rec['question'])}"
    quotes = [x["quote"] for x in rec["dates"]]
    for sp in ([] if s.blocked else s.date_spans):
        if not any(q in sp or sp in q for q in quotes):
            return f"date-like text '{sp}' has no gold reading"
    if rec["select_dates"] and s.date_spans:
        return "a year-alone question also writes dates"
    return None


def generate(n_train: int, n_test: int, seed: int = 0, types=None, db=None) -> list[dict]:
    """Questions for both splits. A record goes to test when it uses a held-out stock, sector, month or template;
    train records use none of them and no (type, subject) of the sample questions."""
    import tempfile
    from pathlib import Path
    rng = random.Random(seed)
    db = db or Path(tempfile.mkdtemp()) / "check.db"
    types = types or list(SHARES)
    core = list(_core()["ticker"])
    groups = sorted(set(_core()["sector_group"]))
    pools = {"train": ([t for t in core if t not in HELD_OUT_TICKERS], [g for g in groups if g not in HELD_OUT_GROUPS]),
             "test": (core, groups)}
    share = {k: v for k, v in SHARES.items() if k in types}
    total = sum(share.values())
    out, seen, rejected = [], set(), []
    for split, n in (("train", n_train), ("test", n_test)):
        for kind, w in share.items():
            want = max(1, round(n * w / total)) if n else 0
            got, tries = 0, 0
            while got < want and tries < want * 40:
                tries += 1
                lang = "tr" if rng.random() < 0.8 else "en"
                tick, grp = pools[split]
                rec = MAKERS[kind](rng, lang, tick, grp)
                held = _held_out(rec)
                if (split == "train") == bool(held) or rec["question"] in seen:
                    continue
                if split == "train" and (rec["type"], rec["subject"]) in SAMPLE_PAIRS:
                    continue
                why = check(rec, db)
                if why:
                    rejected.append((rec["question"], why))
                    continue
                seen.add(rec["question"])
                rec.update(split=split, held_out=held, id=f"{kind[:3]}_{split}_{got:03d}", mistake=None)
                if split == "train" and not rec["trap"] and rng.random() < MISTAKE_SHARE:
                    # a recovery example: the expert makes this mistake once, the harness refuses it, the expert
                    # corrects it; only the corrected turn is a training target
                    lookahead_ok = rec["date_role"] == "AS_OF" and rec["period"]["end"] < config.AS_OF
                    rec["mistake"] = rng.choice(["bad_number", "uncited"] + (["lookahead"] * 2 if lookahead_ok else []))
                out.append(rec)
                got += 1
    for k, (kind, subj, q) in enumerate(SAMPLE_QUESTIONS):
        out.append({"id": f"sample_{k + 1}", "type": kind, "lang": "tr", "question": q, "split": "test",
                    "held_out": ["instructor_sample"], "subject": subj, "sample": True})
    generate.rejected = rejected
    return out
