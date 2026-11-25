"""Which stocks does the QUESTION name? (grounding the analysis subject in the question, not in the model's choice)

Observed with qwen2.5:7b: for "ASTOR hissesi enerji sektörünün gerisinde mi?" the model selected the sector
only, so the unknown stock never reached the gate and the run ended with a statement about a stock that has no
data; for a question about EREGL it selected the banking sector and never analysed EREGL. The harness already
reads dates from the question (evidence.future_mentions); this module does the same for stock codes.

A stock code is written as a BIST ticker: 4-5 ASCII capital letters (THYAO, SASA, ASTOR), optionally followed
by a Turkish suffix after an apostrophe (THYAO'yu). Such a word is
* a study-universe stock      -> it must be analysed (select_universe keeps it in the focus);
* a term the system itself uses (data sources such as TCMB/EVDS/TÜİK, indicator, event, condition, metric,
  sector, state and action names, the benchmark index)  -> not a stock;
* anything else               -> a stock outside the study universe -> ANALYSIS_UNSAFE (safe failure).
The vocabulary is read from the code's own constants, so a new indicator or data source is covered without
editing a list here. Limitation: a code written in lower case ('astor') is not recognised.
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
def known_terms() -> frozenset[str]:
    """Upper-case words the system itself uses that are not stocks (built from the code's constants)."""
    from .. import macro
    from ..events import DEFAULT_CONDITIONS, EVENT_FAMILIES
    from ..fundamentals import DEFAULT_CHANGE_METRICS, LEVEL_METRICS
    from ..indicators import DEFAULT_CONFIG
    from ..sector import _group_aliases
    from .states import ACTIONS, STATES
    names, _ = _group_aliases()
    words = _tokens(config.INDEX_SYMBOL, config.INDEX_NAME, *macro.SOURCES, *macro.SOURCES.values(),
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


def question_entities(question: str, universe: set[str]) -> dict[str, list[str]]:
    """{'in_universe': study-universe stocks the question names, 'unknown': names that look like stocks but are
    neither in the universe nor terms of the system}."""
    words = ticker_like_words(question)
    terms = known_terms()
    return {"in_universe": [w for w in words if w in universe],
            "unknown": [w for w in words if w not in universe and w not in terms]}
