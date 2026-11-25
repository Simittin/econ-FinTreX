"""What does the QUESTION name? Stocks and indices, read from the question like its dates (grounding the analysis
subject in the question, not in the model's choice).

Observed with qwen2.5:7b: for "ASTOR hissesi enerji sektörünün gerisinde mi?" the model selected the sector
only, so the unknown stock never reached the gate and the run ended with a statement about a stock that has no
data; for a question about EREGL it selected the banking sector and never analysed EREGL.

A word of the question is read as
* an INDEX code if it follows Borsa Istanbul's naming of indices: 'X' and 2-5 capital letters or digits
  (XU100, XU030, XBANK, XUSIN, XTRZM). No listed stock code starts with X (config/bist_listed.csv), so the two
  never collide. An index without data in the system (only the benchmark XU100 has) cannot be measured:
  the session marks the question ANALYSIS_UNSAFE instead of silently measuring XU100 (observed: 'XU030'
  passed unnoticed and would have been answered with XU100 data).
* a STOCK code if it is written like a ticker (4-5 ASCII capital letters, optionally a Turkish suffix after an
  apostrophe: THYAO'yu) AND is a code listed on Borsa Istanbul (config/bist_listed.csv, frozen from KAP by
  scripts/fetch_bist_listed.py):
    - in the study universe            -> it must be analysed (select_universe keeps it in the focus);
    - listed but outside the universe  -> ANALYSIS_UNSAFE (no data; safe failure).
  A capital word that is not a listed code is not a stock: abbreviations (CBRT, BDDK, OHLCV, VWAP), English
  words (SELL) and words written in capitals (BANKA, ALIM) no longer block a question (observed: each of them
  was taken for an unknown stock and the question became unanswerable).
  Terms of the project (config/glossary.csv) and names the code uses (indicators, events, sectors, states,
  actions) are never stocks, even when a listed code is spelled the same (BEYAZ: 'Beyaz Eşya' sector).
Limitations: a code written in lower case ('astor') and a company name ('Aselsan') are not recognised. The list
is a snapshot taken after AS_OF: it is used only to recognise codes, never as market information.
This is the ONE definition of a stock code; the explanation check (evidence.check_entities) uses it too.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from .. import config

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)          # letters only; digits split words (XU100 -> XU)
_SPLIT = re.compile(r"[^A-Za-z0-9]+")


def _fold(s: str) -> str:
    """ASCII upper case: 'TÜİK' -> 'TUIK'."""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()


def _tokens(*texts) -> set[str]:
    out = set()
    for t in texts:
        out |= {w for w in _SPLIT.split(_fold(t)) if w}
    return out


@lru_cache(maxsize=1)
def glossary_terms() -> tuple[str, ...]:
    """The project glossary (config/glossary.csv): names of data sources, indices and currencies."""
    import pandas as pd
    if not config.GLOSSARY_PATH.exists():
        return ()
    return tuple(str(t) for t in pd.read_csv(config.GLOSSARY_PATH)["term"].dropna())


@lru_cache(maxsize=1)
def known_terms() -> frozenset[str]:
    """Upper-case words of the project that are not stocks: the glossary and the code's constants."""
    from ..events import DEFAULT_CONDITIONS, EVENT_FAMILIES
    from ..fundamentals import DEFAULT_CHANGE_METRICS, LEVEL_METRICS
    from ..indicators import DEFAULT_CONFIG
    from ..sector import _group_aliases
    from .states import ACTIONS, STATES
    names, _ = _group_aliases()
    words = _tokens(config.INDEX_SYMBOL, *glossary_terms(),
                    *DEFAULT_CONFIG, *EVENT_FAMILIES, *DEFAULT_CONDITIONS, *LEVEL_METRICS, *DEFAULT_CHANGE_METRICS,
                    *names, *ACTIONS, *STATES)
    return frozenset(words)


def ticker_like_words(question: str) -> list[str]:
    """Words of the question written like a BIST ticker, in order of appearance."""
    out = []
    for w in _WORD.findall(re.sub(r"['’][^\W\d_]*", " ", question)):   # drop Turkish suffixes: THYAO'yu
        if w.isascii() and w.isupper() and 4 <= len(w) <= 5 and w not in out:
            out.append(w)
    return out


_INDEX = re.compile(r"(?<![A-Za-z0-9])X[A-Z0-9]{2,5}(?![A-Za-z0-9])")


def index_codes(question: str) -> list[str]:
    """Borsa Istanbul index codes written in the question (XU100, XU030, XBANK), in order of appearance."""
    return list(dict.fromkeys(_INDEX.findall(question)))


@lru_cache(maxsize=1)
def listed_codes() -> frozenset[str]:
    """Stock codes listed on Borsa Istanbul (config/bist_listed.csv)."""
    import pandas as pd
    return frozenset(pd.read_csv(config.LISTED_PATH)["ticker"].astype(str).str.upper())


def question_entities(question: str, universe: set[str]) -> dict[str, list[str]]:
    """{'in_universe': study-universe stocks the question names, 'unknown': listed stocks outside the universe,
    'indices': index codes} (see the module docstring)."""
    indices = index_codes(question)
    words = [w for w in ticker_like_words(question) if w not in indices]
    listed, terms = listed_codes(), known_terms()
    return {"in_universe": [w for w in words if w in universe],
            "unknown": [w for w in words if w not in universe and w in listed and w not in terms],
            "indices": indices}
