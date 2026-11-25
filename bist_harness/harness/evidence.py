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

from .. import config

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
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\b")
_TR_DATE = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b")
# Full month names only (Turkish with and without diacritics, English): abbreviations such as 'mar' or
# 'dec' would also match ordinary words ('market 2026', 'decline 2026').
MONTHS = {m: i + 1 for i, names in enumerate([
    ("ocak", "january"), ("şubat", "subat", "february"), ("mart", "march"), ("nisan", "april"),
    ("mayıs", "mayis", "may"), ("haziran", "june"), ("temmuz", "july"), ("ağustos", "agustos", "august"),
    ("eylül", "eylul", "september"), ("ekim", "october"), ("kasım", "kasim", "november"),
    ("aralık", "aralik", "december"),
]) for m in names}
_M = "|".join(sorted(MONTHS, key=len, reverse=True))
_SUFFIX = r"(?:'?[a-zıüşöçğ]{0,4})"                                       # Ekim'de, Ekimde, Ağustos'ta
_DAY_MONTH_YEAR = re.compile(rf"\b(\d{{1,2}})\s+({_M}){_SUFFIX}\s+(\d{{4}})\b", re.IGNORECASE)   # 15 Ekim 2026
_MONTH_DAY_YEAR = re.compile(rf"\b({_M})\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.IGNORECASE)          # October 15, 2026
_MONTH_YEAR = re.compile(rf"\b({_M}){_SUFFIX}\s+(\d{{4}})\b", re.IGNORECASE)                     # Ekim 2026
_PERIOD = re.compile(r"\b(\d{4})\s*/?\s*(?:Q|Ç)\s*([1-4])\b", re.IGNORECASE)
_IDS = re.compile(r"\b[EC]\d+\b")
_LIST_MARK = re.compile(r"(?m)^\s*\d+[.)]\s")
# Number scale words, like the month names above: 651.157.000 may be written '651,16 milyon'.
SCALES = {"bin": 1e3, "thousand": 1e3, "milyon": 1e6, "million": 1e6, "mn": 1e6, "milyar": 1e9, "billion": 1e9,
          "mlr": 1e9, "bn": 1e9, "trilyon": 1e12, "trillion": 1e12}
_S = "|".join(sorted(SCALES, key=len, reverse=True))
_NUM = re.compile(rf"(?<![\w.,])[-+−]?\d+(?:[.,]\d+)*(?:\s?%|\s(?:{_S})(?![^\W\d_]))?", re.IGNORECASE)
_SCALE_END = re.compile(rf"\s({_S})$", re.IGNORECASE)
_YEAR = re.compile(r"^(19|20)\d{2}$")


def _dates_in(text: str) -> list[str]:
    """Day-precise dates in any of: 2026-08-05, 05.08.2026, 5/8/2026, 5 Ağustos 2026, August 5, 2026."""
    out = [f"{y}-{m}-{d}" for y, m, d in _ISO.findall(text)]
    out += [f"{y}-{int(m):02d}-{int(d):02d}" for d, m, y in _TR_DATE.findall(text)]
    out += [f"{y}-{MONTHS[m.lower()]:02d}-{int(d):02d}" for d, m, y in _DAY_MONTH_YEAR.findall(text)]
    out += [f"{y}-{MONTHS[m.lower()]:02d}-{int(d):02d}" for m, d, y in _MONTH_DAY_YEAR.findall(text)]
    return out


def future_mentions(text: str, as_of: str | None = None) -> list[str]:
    """Anything in free text that points after `as_of` (default AS_OF): a date, a month ('Ekim 2026'), a quarter
    or a year."""
    as_of = as_of or config.AS_OF
    found = [d for d in _dates_in(text) if d > as_of]
    found += [f"{m} {y}" for m, y in _MONTH_YEAR.findall(text) if f"{y}-{MONTHS[m.lower()]:02d}" > as_of[:7]]
    for y, q in _PERIOD.findall(text):
        # a quarter ending after AS_OF cannot have been reported by AS_OF (2026/Q3 ends 30 September)
        if f"{y}-{int(q) * 3:02d}-30" > as_of:
            found.append(f"{y}/Q{q}")
    found += [y for y in re.findall(r"\b(20\d{2})\b", _ISO.sub(" ", text)) if y > as_of[:4]]
    return list(dict.fromkeys(found))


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
    elif isinstance(obj, dict):
        for k, v in obj.items():
            collect(str(k), numbers, dates, texts)
            collect(v, numbers, dates, texts)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect(v, numbers, dates, texts)


def _strip(text: str) -> str:
    text = _ISO.sub(" ", text)
    text = _TR_DATE.sub(" ", text)
    text = _DAY_MONTH_YEAR.sub(" ", text)
    text = _MONTH_DAY_YEAR.sub(" ", text)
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
    t = token.replace("%", "").strip()
    m = re.search(r"[.,](\d+)$", t)
    return len(m.group(1)) if m else 0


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
                      quoted_future: set[str] | frozenset = frozenset(), as_of: str | None = None) -> list[str]:
    """Problems that make an explanation unacceptable (empty list = OK).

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
    for d in _dates_in(text):
        if d > as_of:
            if d not in quoted_future:
                problems.append(f"LOOKAHEAD_DATE: {d} is after the analysis date {as_of}")
        elif d not in allowed_dates:
            problems.append(f"UNSUPPORTED_DATE: {d} is not in the committed evidence or the question")
    allowed_years = {str(int(a)) for a in allowed_numbers if a == int(a)}
    for m in future_mentions(text, as_of):
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", m) and m not in quoted_future:   # exact dates: see above
            problems.append(f"LOOKAHEAD_DATE: '{m}' is after the analysis date {as_of}")
    quoted_years = {q[:4] for q in quoted_future if re.match(r"^\d{4}", q)} | \
        {q for q in quoted_future if re.fullmatch(r"\d{4}", q)}
    quoted_text = " ".join(quoted_future)
    for tok in _tokens(text + " "):
        if _YEAR.match(tok):
            if tok <= as_of[:4] and tok not in allowed_years and tok != as_of[:4]:
                problems.append(f"UNSUPPORTED_NUMBER: {tok}")
            continue
        if quoted_future and (tok in quoted_years or re.search(rf"\b{re.escape(tok)}\b", quoted_text)):
            continue                                              # part of the quoted future date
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
