"""Dates in free text, without a list of formats written by hand.

The QUESTION's dates are read by the model (they are language: 'Haziran 2025 itibarıyla', '31.03.25'); the
harness VERIFIES what the model declares (session.select_universe), the way it verifies the numbers of an
explanation. What the harness can check without understanding the language:

* where a text holds a date by its form (date_spans):
    - three numbers joined by one separator ('31.03.25', '2024-01-01', '9/10/2026');
    - a month name next to a number or to another month name ('Haziran 2025', '5 Ağustos', 'Ocak–Haziran 2025');
  a 4-digit number alone is NOT a date by its form ('2025 yılında' or '2000 TL': only the words tell), so it
  is left to the model, except that one which would be a year after the data end makes the question one about
  the future (future_years: the safe side); quarter labels such as '2026/Q2' are the name of a report;
* what such a span can mean (its readings): the calendar days or months its numbers and month names allow.

Month names and the order of day, month and year come from the Unicode CLDR data (babel), for the locales the
questions are written in (config.TEXT_LOCALES): no names or formats are listed here. A separator used by a
locale's own short date pattern ('d.MM.y' in Turkish) fixes the order; a separator no locale uses ('-' in
'05-03-2025') leaves every valid order open, and the model chooses.
"""
from __future__ import annotations

import datetime
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from .. import config

# tool vocabulary: a quarter label ('2026/Q2', '2026 Q2', '2026/Ç2') names a report, it is not a date
PERIOD = re.compile(r"\b(\d{4})\s*/?\s*(?:Q|Ç)\s*([1-4])\b", re.IGNORECASE)
# a date ends where its digits end: a suffix may follow without apostrophe ('01.01.2025ten beri')
_TRIPLE = re.compile(r"(?<![\w])(?<!\d[^\w\s])(\d{1,4})([^\w\s])(\d{1,2})\2(\d{1,4})(?!\d)(?![^\w\s]\d)")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_TOKEN = re.compile(r"\d+|[^\W\d_]+")
_SUFFIX_MAX = 4                    # letters a language may add to a month name ('Haziranda', 'Ekim'de')


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).casefold()


@lru_cache(maxsize=1)
def _cldr() -> tuple[dict[str, int], dict[str, int], dict[str, list[str]]]:
    """(wide month names, abbreviated month names, separator -> orders such as 'DMY') of config.TEXT_LOCALES."""
    from babel.dates import get_date_format, get_month_names
    wide, abbr, orders = {}, {}, {}
    for loc in config.TEXT_LOCALES:
        for ctx in ("format", "stand-alone"):
            for m, name in get_month_names("wide", context=ctx, locale=loc).items():
                wide[_fold(name)] = m
            for m, name in get_month_names("abbreviated", context=ctx, locale=loc).items():
                abbr[_fold(name).rstrip(".")] = m
        pattern = get_date_format("short", locale=loc).pattern                # 'd.MM.y', 'M/d/yy'
        letters = "".join(dict.fromkeys(c for c in pattern if c in "dMy")).upper()
        sep = next((c for c in pattern if not c.isalpha()), None)
        if sep and len(letters) == 3:
            orders.setdefault(sep, [])
            if letters not in orders[sep]:
                orders[sep].append(letters)
    return wide, abbr, orders


def month_of(word: str, near_number: bool) -> int | None:
    """Month number of a word: a wide CLDR name, possibly with a short suffix ('Haziranda'), or an abbreviated
    name ('Haz', 'Sep') only next to a number (alone, 'mar' or 'may' are ordinary words)."""
    wide, abbr, _ = _cldr()
    w = _fold(word)
    if w in wide:
        return wide[w]
    for name, m in wide.items():
        if len(name) >= 4 and w.startswith(name) and len(w) - len(name) <= _SUFFIX_MAX:
            return m
    return abbr.get(w) if near_number else None


def _day(y: int, m: int, d: int) -> str | None:
    try:
        return datetime.date(y, m, d).isoformat()
    except ValueError:
        return None


def _month_bounds(y: int, m: int) -> tuple[str, str]:
    nxt = datetime.date(y + (m == 12), m % 12 + 1, 1)
    return datetime.date(y, m, 1).isoformat(), (nxt - datetime.timedelta(days=1)).isoformat()


def _year(s: str) -> int | None:
    return int(s) if len(s) == 4 else 2000 + int(s) if len(s) == 2 else None


def triple_readings(a: str, sep: str, b: str, c: str) -> list[str]:
    """Calendar days three numbers can name. Year first (4 digits): year-month-day, the only year-first order
    (ISO 8601 and every year-first CLDR pattern). Year last (4 or 2 digits): day and month in either order, unless
    a locale whose short date pattern uses this separator fixes it."""
    cand = {}
    if len(a) == 4:
        cand = {"YMD": (int(a), int(b), int(c))}
    elif _year(c):
        cand = {"DMY": (_year(c), int(b), int(a)), "MDY": (_year(c), int(a), int(b))}
    valid = {o: d for o, (y, m, dd) in cand.items() if (d := _day(y, m, dd))}
    preferred = [valid[o] for o in _cldr()[2].get(sep, []) if o in valid]
    return list(dict.fromkeys(preferred or valid.values()))


@dataclass
class Span:
    start: int
    end: int
    text: str
    kind: str                                            # 'triple' | 'month' | 'year'
    readings: list[tuple[str, str]] = field(default_factory=list)    # (first day, last day) per reading
    years: set[int] = field(default_factory=set)
    months: set[int] = field(default_factory=set)

    @property
    def days(self) -> list[str]:
        """Day-precise readings (first day == last day)."""
        return [a for a, b in self.readings if a == b]


def date_spans(text: str) -> list[Span]:
    """Date-like spans of a text, in order (see the module docstring)."""
    taken: list[tuple[int, int]] = [m.span() for m in PERIOD.finditer(text)]

    def free(a, b):
        return all(b <= x or a >= y for x, y in taken)
    spans: list[Span] = []
    for m in _TRIPLE.finditer(text):
        a, sep, b, c = m.groups()
        days = triple_readings(a, sep, b, c)
        if days and free(*m.span()):
            ys = {int(d[:4]) for d in days}
            spans.append(Span(m.start(), m.end(), m.group(0), "triple", [(d, d) for d in days], ys,
                              {int(d[5:7]) for d in days}))
            taken.append(m.span())
    toks = [(t.start(), t.end(), t.group(0)) for t in _TOKEN.finditer(text) if free(t.start(), t.end())]

    def joined(i, j):                    # only spaces / punctuation between token i and token j (adjacent)
        return j < len(toks) and i >= 0 and not text[toks[i][1]:toks[j][0]].strip(" \t,.-–—/'’")[:1]
    i = 0
    while i < len(toks):
        s, e, w = toks[i]
        near = (joined(i - 1, i) and toks[i - 1][2].isdigit()) or (joined(i, i + 1) and toks[i + 1][2].isdigit())
        mo = None if w.isdigit() else month_of(w, near)
        if mo is None or not (near or (joined(i, i + 1) and not toks[i + 1][2].isdigit()
                                       and month_of(toks[i + 1][2], True))):
            i += 1
            continue
        # a month group: [day] month [–month] [day][,] [year]
        lo, hi, months, nums = i, i, [mo], []
        if joined(i - 1, i) and toks[i - 1][2].isdigit() and len(toks[i - 1][2]) <= 2:
            lo = i - 1
            nums.append(toks[i - 1][2])
        j = i + 1
        while joined(j - 1, j):
            w2 = toks[j][2]
            m2 = None if w2.isdigit() else month_of(w2, True)
            if m2 is not None and not nums[1 if lo < i else 0:]:
                months.append(m2)
            elif w2.isdigit() and (len(w2) == 4 or (len(w2) <= 2 and int(w2) <= 31)):
                nums.append(w2)
                if len(w2) == 4:
                    hi = j
                    break
            else:
                break
            hi = j
            j += 1
        years = [int(n) for n in nums if len(n) == 4]
        dd = [int(n) for n in nums if len(n) <= 2]
        readings = []
        for y in years[:1]:
            if dd and len(months) == 1:
                readings = [(d, d) for d in [_day(y, months[0], dd[0])] if d]
            else:
                readings = [(_month_bounds(y, min(months))[0], _month_bounds(y, max(months))[1])]
        a, b = toks[lo][0], toks[hi][1]
        spans.append(Span(a, b, text[a:b], "month", readings, set(years), set(months)))
        taken.append((a, b))
        i = hi + 1
    return sorted(spans, key=lambda x: x.start)


def future_years(text: str, as_of: str | None = None) -> list[str]:
    """4-digit numbers standing alone that would be a year after `as_of` ('2027 hedefi'). A number alone is not
    a date: '2025 yılında' and '2000 TL' differ only in their words, so it is never read as a period (the model
    reads it). Only the safe side is taken: a number that could be a year after the data end makes the question
    one about the future (observed: '2000 TL' read as the year 2000 moved the analysis to a period without data)."""
    as_of = as_of or config.AS_OF
    taken = [m.span() for m in PERIOD.finditer(text)] + [(s.start, s.end) for s in date_spans(text)]
    return [m.group(1) for m in _YEAR.finditer(text)
            if m.group(1) > as_of[:4] and all(m.end() <= a or m.start() >= b for a, b in taken)]


def day_dates(text: str) -> list[str]:
    """Every day-precise reading of every span, in order, without repeats."""
    return list(dict.fromkeys(d for s in date_spans(text) for d in s.days))


def future_spans(text: str, as_of: str | None = None) -> list[str]:
    """Dates that lie after `as_of` in EVERY reading (a day, a month), numbers that would be a year after it
    (future_years), and quarter labels ending after it (a report for a quarter that is not over cannot be
    published by `as_of`)."""
    as_of = as_of or config.AS_OF
    out = [s.text for s in date_spans(text) if s.readings and all(a > as_of for a, _ in s.readings)]
    out += future_years(text, as_of)
    for y, q in PERIOD.findall(text):
        if f"{y}-{int(q) * 3:02d}-30" > as_of:
            out.append(f"{y}/Q{q}")
    return list(dict.fromkeys(out))


def check_declaration(question: str, quote: str, first: str | None, last: str | None) -> str | None:
    """Why the model's reading of one date expression of the question is not acceptable, or None.

    The quote must be written in the question. Each date-like span inside it must agree with the declared
    first/last day: a day reading equal to one of them, its months and years being theirs; the years of the
    declared days must be written in the quote when it writes any year. first = last = None declares 'not a
    date': only for a quote whose spans cannot name a day of the data period."""
    if not isinstance(quote, str) or not quote.strip() or quote not in question:
        return f"'{quote}' is not written in the question: quote it exactly"
    spans = date_spans(quote)
    if first is None and last is None:
        lo, hi = config.WARMUP_START, config.AS_OF
        if any(a <= hi and b >= lo for s in spans for a, b in s.readings):
            return f"'{quote}' can name a day of the data period: give its first_day and last_day"
        return None
    try:
        f, la = datetime.date.fromisoformat(first), datetime.date.fromisoformat(last)
    except (TypeError, ValueError):
        return f"'{quote}': first_day and last_day must be YYYY-MM-DD dates (or both null: not a date)"
    if f > la:
        return f"'{quote}': first_day {first} is after last_day {last}"
    # A quote that writes days names exactly those days: one day ('01.01.2024') is first_day = last_day = that
    # day; two days ('01.01.2024 – 10.09.2026') are its first and its last day (observed: '01.01.2024' declared
    # as 2024-01-01..2026-09-10 and '31.12.2025' as the whole of December). The message gives the right reading.
    day_spans = [s for s in spans if s.days]
    if day_spans and len(day_spans) == len(spans):
        firsts, lasts = day_spans[0].days, day_spans[-1].days
        if first not in firsts or last not in lasts or (len(day_spans) == 1 and first != last):
            if len(day_spans) == 1:
                right = " or ".join(f"first_day = last_day = {d}" for d in firsts)
                return f"'{quote}' is one day: {right}"
            return (f"'{quote}' runs from its first to its last day: first_day = {' or '.join(firsts)}, "
                    f"last_day = {' or '.join(lasts)}")
        return None
    ends = {first, last}
    for s in spans:
        if s.kind == "triple":                    # its readings are the check (one order of its numbers)
            if not ends & set(s.days):
                return f"'{s.text}' reads as {s.days}, not {sorted(ends)}"
            continue
        if s.months and not s.months <= {f.month, la.month}:
            return f"'{s.text}' names month(s) {sorted(s.months)}, but {first}..{last} has {sorted({f.month, la.month})}"
        if s.kind == "month" and s.days and not ends & set(s.days):
            return f"'{s.text}' reads as {s.days}, not {sorted(ends)}"
        if s.years and not s.years <= {f.year, la.year}:
            return f"'{s.text}' writes the year(s) {sorted(s.years)}, but {first}..{last} lies in {sorted({f.year, la.year})}"
    written = {y for s in spans for y in s.years if s.kind != "triple"} | \
        {int(d[:4]) for s in spans if s.kind == "triple" for d in s.days if d in ends}
    if written and not {f.year, la.year} <= written:
        return f"'{quote}' writes the year(s) {sorted(written)}: {first}..{last} uses another year"
    return None
