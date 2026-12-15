"""Committed evidence and the explanation check (doc section 25).

* resolve(): the VALUE of an evidence item is read by the harness from the tool output, at a path the
  model points to. The model never types an evidence value, so no invented number can become evidence.
* check_explanation(): every number and date in the explanation must be supported by the committed
  evidence (its values, the inputs of the calls they come from, their paths) or by the question itself.
  Numbers derived by the model (e.g. 15/24 written as 62.5%) are rejected: tools calculate, the LLM explains.
"""
from __future__ import annotations

import contextlib
import json
import re
from functools import lru_cache

from .. import config
from . import dates as D

_SEG = re.compile(r"([^.\[\]]+)|\[([^\]]+)\]")


def resolve(output: dict, path: str):
    """Value at `path` in a tool output.

    Path syntax: keys joined by '.', list index '[3]', selection '[key=value]' on a list of dicts or on a
    compact table {"columns": [...], "rows": [...]}. Examples:
      windows.20d.peers[ticker=AKBNK].lag_vs_sector_median
      quarters[period=2026/Q2].ebitda_margin_q
      conditions.ALL.success_rate_5d
      walk_forward.folds[0].vs_xu100
    """
    cur = output
    walked = []
    for raw_key, raw_sel in _SEG.findall(path.strip()):
        key, sel = raw_key.strip(), raw_sel.strip()
        if not key and not sel:
            continue
        if key:
            if isinstance(cur, dict) and _is_table(cur) and key not in cur:
                raise KeyError(f"'{'.'.join(walked)}' is a table: select a row first, e.g. [period=...] or [0]")
            if not isinstance(cur, dict) or key not in cur:
                avail = sorted(cur)[:25] if isinstance(cur, dict) else type(cur).__name__
                raise KeyError(f"no key '{key}' at '{'.'.join(walked) or '<root>'}'; available: {avail}")
            cur = cur[key]
            walked.append(key)
            continue
        cur = _select(cur, sel, ".".join(walked))
        walked.append(f"[{sel}]")
    return cur


def _is_table(x) -> bool:
    return isinstance(x, dict) and set(x) == {"columns", "rows"}


def _select(cur, sel: str, where: str):
    rows = cur
    if _is_table(cur):
        rows = [dict(zip(cur["columns"], r, strict=False)) for r in cur["rows"]]
    if not isinstance(rows, list):
        raise KeyError(f"'{where}' is not a list or table, cannot apply [{sel}]")
    if "=" not in sel:
        i = int(sel)
        if not -len(rows) <= i < len(rows):
            raise KeyError(f"index {i} out of range at '{where}' ({len(rows)} items)")
        return rows[i]
    k, v = [s.strip().strip("'\"") for s in sel.split("=", 1)]
    hits = [r for r in rows if isinstance(r, dict) and str(r.get(k)) == v]
    if len(hits) != 1:
        options = sorted({str(r.get(k)) for r in rows if isinstance(r, dict)})[:25]
        raise KeyError(f"[{sel}] matches {len(hits)} items at '{where}'; values of '{k}': {options}")
    return hits[0]


# ----------------------------------------------------------------------------- numbers and dates
# Dates are found by harness/dates.py (no formats or month names written here); quarter labels ('2026/Q2') are
# tool vocabulary.
_PERIOD = D.PERIOD
_IDS = re.compile(r"\b[EC]\d+\b")
_LIST_MARK = re.compile(r"(?m)^\s*\d+[.)]\s")
# Number scale words: 651.157.000 may be written '651,16 milyon'.
SCALES = {"bin": 1e3, "thousand": 1e3, "milyon": 1e6, "million": 1e6, "mn": 1e6, "milyar": 1e9, "billion": 1e9,
          "mlr": 1e9, "bn": 1e9, "trilyon": 1e12, "trillion": 1e12}
_S = "|".join(sorted(SCALES, key=len, reverse=True))
# A percent sign before the number (Turkish: '%20') or after it ('20%') is part of the written number.
# Scientific notation is how small tool values are shown to the model ('-4e-05'), so it is a written number too
# (observed: '-4e-05' copied from the evidence was read as '-4' and refused three times).
_NUM = re.compile(rf"(?<![\w.,])(?:%\s?)?[-+−]?\d+(?:[.,]\d+)*(?:[eE][-+]?\d+(?![\w]))?(?:\s?%|\s(?:{_S})(?![^\W\d_]))?",
                  re.IGNORECASE)
_SCALE_END = re.compile(rf"\s({_S})$", re.IGNORECASE)
_YEAR = re.compile(r"^(19|20)\d{2}$")




def _dates_in(text: str) -> list[str]:
    """Every day-precise reading of every date in the text (dates.day_dates), in order, without repeats."""
    return D.day_dates(text)


def collect(obj, numbers: list[float], dates: set[str], texts: list[str]) -> None:
    """All numbers (as floats), ISO dates and strings inside a JSON-like object."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        numbers.append(float(obj))
    elif isinstance(obj, str):
        texts.append(obj)
        found = _dates_in(obj)
        dates.update(found)
        numbers.extend(float(d[:4]) for d in found)                       # '2025-06-30' supports '2025'
        for y, q in _PERIOD.findall(obj):                                  # '2026/Q2' supports '2026', '2'
            numbers.extend([float(y), float(q)])
        numbers.extend(v for tok in _tokens(obj) for v in _readings(tok))
        # a threshold inside an identifier ('RSI_BELOW_30') is an input of the call: 'RSI 30'un altında' quotes
        # it. Observed: refused 3 times as an unsupported number, the explanation was forced.
        numbers.extend(float(n) for n in re.findall(r"(?<=_)\d+(?:\.\d+)?\b", obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            collect(str(k), numbers, dates, texts)
            collect(v, numbers, dates, texts)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect(v, numbers, dates, texts)


@lru_cache(maxsize=1)
def _named_numbers() -> re.Pattern | None:
    """Names that contain a number ('BIST 100'): the number is part of a name, not a claim. Read from the
    project glossary, the same vocabulary that tells stock codes from other words (entities.py). A Turkish
    suffix may follow ('BIST 100'e', 'BIST 100ün'); another digit may not ('BIST 1000' is not the name)."""
    from .entities import glossary_terms
    names = sorted((t for t in glossary_terms() if re.search(r"\d", t)), key=len, reverse=True)
    if not names:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in names) + r")(?!\d)",
                      re.IGNORECASE)


# The tools' language for a horizon or window in a key: '5d', 'abn_vs_xu100_20d' (one definition, also used to
# rank what the model is shown: agent.path_preview).
DAY_HORIZON = re.compile(r"(?:^|_)(\d+)d$")


def path_day_counts(path: str) -> set[int]:
    """Day counts that name a part of an evidence path: 'catchup_study.horizons.5d.hit_rate' -> {5},
    'windows.20d.most_lagging' -> {20}. The path says WHAT the value is (the 5-day horizon, the 20-day window),
    so an explanation may name the day count (observed: '5 günlük isabet' refused although the committed path
    was horizons.5d). A day count is a count: it supports a plain whole number only ('20 gün'), never a
    percentage or a decimal ('%20' stays unsupported)."""
    return {int(d) for key, _ in _SEG.findall(path) for d in DAY_HORIZON.findall(key.strip())}


def _scripts(text: str) -> dict[str, int]:
    """Letters of a text by writing system (LATIN, CJK, CYRILLIC, ARABIC, ...), from the Unicode names."""
    import unicodedata
    out: dict[str, int] = {}
    for ch in text:
        if ch.isalpha():
            script = unicodedata.name(ch, "UNKNOWN").split()[0]
            out[script] = out.get(script, 0) + 1
    return out


def check_script(text: str, question: str) -> list[str]:
    """The explanation is written in the language of the question; what the harness can check without a word
    list is the writing system (observed: qwen2.5:7b answered a Turkish question in Chinese). A few letters of
    another script (a symbol, a quoted name) are tolerated."""
    q, t = _scripts(question), _scripts(text)
    if not q or not t:
        return []
    foreign = {s: n for s, n in t.items() if s not in q}
    if sum(foreign.values()) > max(3, 0.05 * sum(t.values())):
        return [f"LANGUAGE_MISMATCH: the explanation is written in {sorted(foreign)} letters; write it in the "
                f"language of the question ({sorted(q)} letters)"]
    return []


def _strip(text: str) -> str:
    named = _named_numbers()
    if named is not None:
        text = named.sub(" ", text)
    # dates (not their years: a written year is checked as a year) and quarter labels are not numbers
    for sp in sorted((x for x in D.date_spans(text) if x.kind != "year"), key=lambda x: -x.start):
        text = text[:sp.start] + " " * (sp.end - sp.start) + text[sp.end:]
    text = _PERIOD.sub(" ", text)
    text = _IDS.sub(" ", text)
    return _LIST_MARK.sub(" ", text)


def _tokens(text: str) -> list[str]:
    return [t.strip() for t in _NUM.findall(_strip(text))]


def _readings(token: str) -> list[float]:
    """Every plausible value of a written number: '12,5' -> 12.5; '1.234,5' -> 1234.5; '12.345' -> 12.345
    or 12345 (thousands separator)."""
    t = token.replace("%", "").replace("−", "-").replace(" ", "")
    sign = -1.0 if t.startswith("-") else 1.0
    t = t.lstrip("+-")
    out = set()
    for dec in (".", ","):
        thou = "," if dec == "." else "."
        s = t.replace(thou, "")
        if s.count(dec) <= 1:
            with contextlib.suppress(ValueError):
                out.add(sign * float(s.replace(dec, ".")))
    return sorted(out)


def _decimals(token: str) -> int:
    """Decimal places the number is written with; '4e-05' has 5 (its precision is 0.00001, not 1)."""
    t = token.replace("%", "").strip()
    t, _, exp = t.lower().partition("e")
    m = re.search(r"[.,](\d+)$", t)
    return (len(m.group(1)) if m else 0) + (max(0, -int(exp)) if exp.lstrip("+-").isdigit() else 0)


def _same(a: float, c: float, d: int) -> bool:
    """`c` written with `d` decimals is `a` rounded (±half a unit) or truncated to `d` decimals.
    Magnitudes are compared: the direction is carried by words ('behind', 'geride', 'düşüş')."""
    a, c = abs(a), abs(c)
    unit = 10.0 ** (-d)
    return abs(a - c) <= unit / 2 + 1e-9 or abs(int(a / unit + 1e-9) * unit - c) <= 1e-9


def number_supported(token: str, allowed: list[float]) -> bool:
    """A written number matches an allowed value as written, or as a percentage of a fraction (0.125 ->
    12.5%), or in a scale ('651,16 milyon' = 651157000 rounded to 0.01 million), at the precision it was
    written with. '24' does not match 23: integers are exact."""
    m = _SCALE_END.search(token)
    factor = SCALES[m.group(1).lower()] if m else 1.0
    num = token[:m.start()] if m else token
    d = _decimals(num)
    for c in _readings(num):
        for a in allowed:
            if _same(a / factor, c, d) or (not m and _same(a * 100, c, d)):
                return True
    return False




_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def check_citations(text: str, evidence: dict, question: str, supported_somewhere,
                    notes: dict[str, list[str]] | None = None) -> list[str]:
    """A sentence that cites evidence states numbers OF that evidence: each of its numbers must be a value, a
    call argument or a path day count of an item cited in the same sentence. A sentence without a citation may
    only repeat numbers of the question. Observed: 'dokunuş sayısı 5'tir (E9)' with E9 = 4 passed, because 5
    was the value of another item (and a number of the question). Numbers supported by no evidence at all are
    reported by check_explanation (UNSUPPORTED_NUMBER); `supported_somewhere(token)` tells them apart.
    notes = {eid: warnings and result notes of the call behind that item}: shown to the model, they may be
    quoted (observed: 'fewer than 10 trades in folds starting 2025-08-12', quoted from a shown warning, was
    refused): in a sentence citing an item of that call, or in a sentence without a citation."""
    notes = notes or {}

    def note_numbers(eids):
        nn, nd, nt = [], set(), []
        collect([t for e in eids for t in notes.get(e, [])], nn, nd, nt)
        return nn
    q_nums, q_dates, q_texts = [], set(), []
    collect(question, q_nums, q_dates, q_texts)
    problems = []
    for sent in _SENTENCE_END.split(text):
        toks = [t for t in _tokens(sent + " ") if not _YEAR.match(t)]
        if not toks:
            continue
        cited = [c for c in dict.fromkeys(re.findall(r"\bE\d+\b", sent)) if c in evidence]
        nums, dates, texts = [], set(), []
        collect([[evidence[c]["value"], evidence[c]["path"], evidence[c].get("args", {})] for c in cited],
                nums, dates, texts)
        days = {d for c in cited for d in path_day_counts(evidence[c]["path"])}
        note_nums = note_numbers(cited or list(notes))
        for tok in toks:
            if not supported_somewhere(tok) and not number_supported(tok, q_nums):
                continue                                          # reported as UNSUPPORTED_NUMBER
            if number_supported(tok, note_nums):
                continue                                          # quoted from a warning or note
            if cited and ((re.fullmatch(r"\d+", tok) and int(tok) in days) or number_supported(tok, nums)):
                continue
            if not cited and number_supported(tok, q_nums):
                continue                                          # a sentence repeating the question
            where = f"the evidence cited in this sentence ({', '.join(cited)})" if cited else \
                "this sentence, which cites no evidence"
            problems.append(f"CITATION_MISMATCH: {tok} is not a value of {where}; cite the evidence the number "
                            f"comes from in the same sentence: '{sent.strip()[:80]}'")
    return problems


_COUNT_LEAF = re.compile(r"(^|\.)(n_complete|n_events|n_episodes|n_event_days|n_condition|n_trades|n_signals)$")
_OUTCOME_WORDS = re.compile(r"beklenen yönde hareket e(den|tmeyen)|başarılı|başarısız|başarı sayısı|"
                            r"yükselen olay|gerileyen olay|düşen olay|moved in the expected direction|"
                            r"successful|failed", re.IGNORECASE)


_BASE_RATE_LEAF = re.compile(r"(^|\.)base_rate(_\d+d)?$")
_COST_WORDS = re.compile(r"maliyet|\bcost", re.IGNORECASE)


def check_labels(text: str, evidence: dict) -> list[str]:
    """A sentence must describe its cited value as what the value IS. Observed: the event count of a condition
    subset (n_complete) was written as its number of successes, so the subset looked larger than the whole set
    it belongs to; and a base rate was written as a cost. Checked on sentences citing one item: a count of
    events may not be called a count of successes or failures, and a base rate may not be called a cost."""
    problems = []
    for sent in _SENTENCE_END.split(text):
        cited = [c for c in dict.fromkeys(re.findall(r"\bE\d+\b", sent)) if c in evidence]
        if len(cited) != 1:
            continue
        path = evidence[cited[0]]["path"]
        if _COUNT_LEAF.search(path) and _OUTCOME_WORDS.search(sent):
            group = path.rsplit(".", 1)[0] if "." in path else path
            problems.append(f"LABEL_MISMATCH: {cited[0]} is {path}, the NUMBER OF EVENTS of that group, not a "
                            f"count of successes or failures; write it as the event count, and for successes "
                            f"commit {group}.success_5d: '{sent.strip()[:80]}'")
        elif _BASE_RATE_LEAF.search(path) and _COST_WORDS.search(sent):
            # observed: 'Tüm olaylarda 1 günde baz maliyet: %52,61 (E8)' for the 1-day base RATE
            problems.append(f"LABEL_MISMATCH: {cited[0]} is {path}, the unconditional BASE RATE (share of all "
                            f"days followed by a move in the event's direction), not a cost; write it as 'temel "
                            f"oran': '{sent.strip()[:80]}'")
    return problems


def check_entities(text: str, known: set[str], support_texts: list[str]) -> list[str]:
    """Every known stock code named in the explanation must be supported: it appears in a committed evidence
    value or path, is the single subject (`ticker`) of a call behind the evidence, or is in the question.
    A list of tickers passed to a call does NOT support a claim about one of them (otherwise 'SOKM lags',
    when the evidence is about MAVI, would pass)."""
    haystack = " ".join(support_texts).upper()
    from .entities import ticker_like_words                     # the one definition of a stock code
    bad = [t for t in sorted(set(ticker_like_words(text)) & known) if not re.search(rf"\b{t}\b", haystack)]
    if not bad:
        return []
    allowed = sorted(t for t in known if re.search(rf"\b{t}\b", haystack))
    return [f"UNSUPPORTED_ENTITY: {t} is not in the committed evidence or the question; do not name it. Stocks you "
            f"may name: {allowed or 'none'}" for t in bad]


def check_explanation(text: str, allowed_numbers: list[float], allowed_dates: set[str],
                      evidence_ids: set[str], require_citation: bool = True,
                      quoted_future: set[str] | frozenset = frozenset(), as_of: str | None = None,
                      day_counts: set[int] | frozenset = frozenset()) -> list[str]:
    """Problems that make an explanation unacceptable (empty list = OK).

    day_counts = the day counts of the committed evidence paths (path_day_counts): plain whole numbers only.

    as_of = the analysis date of the question (default: the data cut-off AS_OF).
    require_citation=False and quoted_future are only used for an ANALYSIS_UNSAFE conclusion of a question
    that is unanswerable from the start: it may have no evidence, and it may quote the future date the
    question asked about (quoting it is not using information from after the analysis date)."""
    as_of = as_of or config.AS_OF
    problems = []
    cited = set(re.findall(r"\bE\d+\b", text))
    if not cited and require_citation:
        problems.append("NO_EVIDENCE_CITED: cite the committed evidence ids you rely on (E1, E2, ...)")
    unknown = sorted(cited - evidence_ids)
    if unknown:
        problems.append(f"UNKNOWN_EVIDENCE_ID: {unknown} were not committed")
    for sp in D.date_spans(text):
        if sp.kind == "year":
            continue                                   # a written year is checked with the numbers below
        if sp.days:
            past = [r for r in sp.days if r <= as_of]
            if not past:                               # after the analysis date in every reading
                if not set(sp.days) & set(quoted_future) and sp.text not in quoted_future:
                    problems.append(f"LOOKAHEAD_DATE: {' / '.join(sp.days)} is after the analysis date {as_of}")
            elif not set(past) & allowed_dates:
                problems.append(f"UNSUPPORTED_DATE: {' / '.join(past)} is not in the committed evidence or the "
                                "question")
        elif sp.readings and all(a > as_of for a, _ in sp.readings) and sp.text not in quoted_future:
            problems.append(f"LOOKAHEAD_DATE: '{sp.text}' is after the analysis date {as_of}")
    for y, q in _PERIOD.findall(text):
        label = f"{y}/Q{q}"
        if f"{y}-{int(q) * 3:02d}-30" > as_of and label not in quoted_future:
            problems.append(f"LOOKAHEAD_DATE: '{label}' is after the analysis date {as_of}")
    allowed_years = {str(int(a)) for a in allowed_numbers if a == int(a)}
    quoted_years = {q[:4] for q in quoted_future if re.match(r"^\d{4}", q)} | \
        {q for q in quoted_future if re.fullmatch(r"\d{4}", q)}
    quoted_text = " ".join(quoted_future)
    for tok in _tokens(text + " "):
        if _YEAR.match(tok):
            if tok > as_of[:4] and tok not in quoted_years:
                problems.append(f"LOOKAHEAD_DATE: '{tok}' is after the analysis date {as_of}")
            elif tok < as_of[:4] and tok not in allowed_years:
                problems.append(f"UNSUPPORTED_NUMBER: {tok}")
            continue
        if quoted_future and (tok in quoted_years or re.search(rf"\b{re.escape(tok)}\b", quoted_text)):
            continue                                              # part of the quoted future date
        if re.fullmatch(r"\d+", tok) and int(tok) in day_counts:
            continue                                              # '20 gün' of a committed 20d path
        if not number_supported(tok, allowed_numbers):
            problems.append(f"UNSUPPORTED_NUMBER: {tok} is not in the committed evidence (tools calculate; "
                            "do not derive or round differently)")
    return problems


def describe(tool: str, args: dict, path: str) -> str:
    """Readable meaning of an evidence item, built by the harness from the call and the path, e.g.
    'rank_sector_relative_strength(sector=Perakende): windows / 20d / peers / MAVI / lag vs sector median'.
    At conclusion time the model sees what each value is, not only a number and a path."""
    who = {k: v for k, v in args.items() if k in ("ticker", "tickers", "sector", "event", "pattern", "index")}
    strat = args.get("strategy")
    if isinstance(strat, dict):
        who.update({k: strat[k] for k in ("type", "sector", "tickers", "ticker", "event", "pattern") if k in strat})
    segs = []
    for raw_key, raw_sel in _SEG.findall(path):
        key, sel = raw_key.strip(), raw_sel.strip()
        if key:
            segs.append(key.replace("_", " "))
        elif sel:
            segs.append(sel.split("=", 1)[1].strip().strip("'\"") if "=" in sel else f"#{sel}")
    head = ", ".join(f"{k}={v}" for k, v in who.items())
    return f"{tool}({head}): " + " / ".join(segs)


def compact(value, limit: int) -> str | None:
    """Error text when an evidence value is too large to be a focused piece of evidence."""
    s = json.dumps(value, ensure_ascii=False, default=str)
    if len(s) > limit:
        return f"value at this path is {len(s)} characters; commit a narrower path (limit {limit})"
    return None
