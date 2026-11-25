"""Data quality and risk gate (project doc section 26).

check_data_quality() inspects the tickers / period of an analysis and the tool outputs collected
for it (the "bundle") and returns one gate status:

    PASS < PASS_WITH_WARNINGS < INVESTIGATE < ANALYSIS_UNSAFE < HARD_BLOCK

Every finding is an issue {code, severity, detail}. SEVERITY below is the single place where an
issue code is mapped to a gate level.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config
from .data import get_stock_history, load_universe, trading_calendar

LEVELS = ["PASS", "PASS_WITH_WARNINGS", "INVESTIGATE", "ANALYSIS_UNSAFE", "HARD_BLOCK"]

SEVERITY = {
    # hard blocks (doc: look-ahead, wrong ticker / broken history, period mismatch, unavailable info)
    "LOOKAHEAD_DATE_AFTER_AS_OF": "HARD_BLOCK",
    "UNKNOWN_TICKER_OR_NO_PRICES": "HARD_BLOCK",
    "NONPOSITIVE_PRICE": "HARD_BLOCK",
    "BROKEN_PRICE_HISTORY": "HARD_BLOCK",
    "FUNDAMENTAL_PUBLISHED_AFTER_AS_OF": "HARD_BLOCK",
    "PRICE_FUNDAMENTAL_PERIOD_MISMATCH": "HARD_BLOCK",
    # data missing for the question that was asked
    "NO_FUNDAMENTAL_DATA": "ANALYSIS_UNSAFE",
    "PERIOD_NOT_COVERED": "ANALYSIS_UNSAFE",
    "PERIOD_BEFORE_DATA": "ANALYSIS_UNSAFE",
    "MANY_MISSING_SESSIONS": "ANALYSIS_UNSAFE",
    "INDEX_NOT_IN_DATA": "ANALYSIS_UNSAFE",
    "SECTOR_NOT_IN_UNIVERSE": "ANALYSIS_UNSAFE",
    # evidence too thin to conclude
    "VERY_SMALL_SAMPLE": "INVESTIGATE",
    # soft warnings
    "SMALL_SAMPLE": "PASS_WITH_WARNINGS",
    "FEW_TRADES": "PASS_WITH_WARNINGS",
    "SMALL_GROUP": "PASS_WITH_WARNINGS",
    "SMALL_PEER_GROUP": "PASS_WITH_WARNINGS",
    "OUTLIER_DOMINATES": "PASS_WITH_WARNINGS",
    "INCOMPLETE_FORWARD_WINDOW": "PASS_WITH_WARNINGS",
    "INCOMPLETE_TRADES": "PASS_WITH_WARNINGS",
    "INCOMPLETE_HORIZONS": "PASS_WITH_WARNINGS",
    "SOME_MISSING_SESSIONS": "PASS_WITH_WARNINGS",
    "PRICE_MOVE_BEYOND_DAILY_LIMIT": "PASS_WITH_WARNINGS",
    "PRICE_ADJUSTED_FOR_CAPITAL_INCREASE": "PASS_WITH_WARNINGS",
    "STALE_FUNDAMENTALS": "PASS_WITH_WARNINGS",
    "MACRO_GAP": "PASS_WITH_WARNINGS",
    "CPI_RELEASE_DATE_APPROXIMATED": "PASS_WITH_WARNINGS",
    "AS_OF_NOT_TRADING_DAY": "PASS_WITH_WARNINGS",
    "NEWS_COVERAGE_SPARSE": "PASS_WITH_WARNINGS",
    "TOOL_WARNING": "PASS_WITH_WARNINGS",
}

THRESHOLDS = {
    "very_small_sample": 5,          # fewer complete observations -> INVESTIGATE
    "missing_sessions_unsafe": 0.05,  # share of trading days without a bar
    "jump_broken": 0.25,             # single-stock |daily return| above this, not market-wide -> broken
    "jump_limit": 0.11,              # above the +-10% BIST daily limit -> warning
    "holiday_gap_days": 4,           # calendar days between bars after which 2-session moves are allowed
    "market_wide_share": 0.30,       # share of the universe moving > 8% the same day -> market-wide day
    "stale_fundamentals_days": 200,  # latest disclosed period end older than this at as_of
    "macro_gap_days": 7,
}

DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")


def _issue(code: str, detail: str, **extra) -> dict:
    return {"code": code, "severity": SEVERITY.get(code, "PASS_WITH_WARNINGS"), "detail": detail, **extra}


@lru_cache(maxsize=1)
def market_wide_days() -> frozenset:
    """Days on which a large share of the universe moved > 8% (e.g. 15.02.2023 reopening after the earthquake)."""
    moves = {}
    for t in load_universe()["ticker"]:
        r = get_stock_history(t, warmup=True)["close"].pct_change(fill_method=None)
        for d in r.index[r.abs() > 0.08]:
            moves[d] = moves.get(d, 0) + 1
    n = len(load_universe())
    return frozenset(d for d, c in moves.items() if c / n >= THRESHOLDS["market_wide_share"])


def check_price_history(ticker: str, start=None, end=None) -> list[dict]:
    s = pd.Timestamp(start or config.ANALYSIS_START)
    e = min(pd.Timestamp(end or config.AS_OF), pd.Timestamp(config.AS_OF))
    try:
        full = get_stock_history(ticker, warmup=True)
    except Exception as ex:   # unknown ticker: Yahoo returns nothing
        return [_issue("UNKNOWN_TICKER_OR_NO_PRICES", f"{ticker}: {ex}", ticker=ticker)]
    issues = []
    df = full[(full.index >= s) & (full.index <= e)]
    if df.empty:
        return [_issue("UNKNOWN_TICKER_OR_NO_PRICES", f"{ticker}: no bars in {s.date()}..{e.date()}", ticker=ticker)]
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        issues.append(_issue("NONPOSITIVE_PRICE", f"{ticker}: non-positive price in period", ticker=ticker))
    cal = trading_calendar()
    cal = cal[(cal >= s) & (cal <= e)]
    if df.index.min() > cal.min() + pd.Timedelta(days=10) or df.index.max() < cal.max() - pd.Timedelta(days=10):
        issues.append(_issue("PERIOD_NOT_COVERED", f"{ticker}: bars cover {df.index.min().date()}..{df.index.max().date()}, "
                             f"requested {s.date()}..{e.date()}", ticker=ticker))
    missing = cal.difference(df.index)
    share = len(missing) / max(1, len(cal))
    if share > THRESHOLDS["missing_sessions_unsafe"]:
        issues.append(_issue("MANY_MISSING_SESSIONS", f"{ticker}: {len(missing)} of {len(cal)} sessions missing", ticker=ticker))
    elif len(missing):
        issues.append(_issue("SOME_MISSING_SESSIONS", f"{ticker}: {len(missing)} session(s) missing: "
                             f"{[d.strftime('%Y-%m-%d') for d in missing[:5]]}", ticker=ticker))
    r = full["close"].pct_change(fill_method=None)
    gap = full.index.to_series().diff().dt.days
    wide = market_wide_days()
    for d in r.index[(r.index >= s) & (r.index <= e) & (r.abs() > THRESHOLDS["jump_limit"]).to_numpy()]:
        if d in wide:
            continue
        after_holiday = gap.get(d, 1) > THRESHOLDS["holiday_gap_days"]
        if abs(r[d]) > THRESHOLDS["jump_broken"] and not after_holiday:
            issues.append(_issue("BROKEN_PRICE_HISTORY", f"{ticker}: unexplained {r[d]:+.1%} move on {d.date()} "
                                 "(likely an unadjusted corporate action)", ticker=ticker, date=str(d.date())))
        elif not after_holiday:
            issues.append(_issue("PRICE_MOVE_BEYOND_DAILY_LIMIT", f"{ticker}: {r[d]:+.1%} on {d.date()}",
                                 ticker=ticker, date=str(d.date())))
    for a in full.attrs["meta"].get("corporate_action_adjustments", []):
        if pd.Timestamp(a["break_date"]) > s:   # some bars in the window were rescaled
            issues.append(_issue("PRICE_ADJUSTED_FOR_CAPITAL_INCREASE",
                                 f"{ticker}: prices before {a['break_date']} divided by {a['factor']} "
                                 f"({a['action']}, KAP capital ratio {a['capital_ratio']})", ticker=ticker))
    return issues


def check_fundamentals(ticker: str, as_of=None, required: bool = True) -> list[dict]:
    from .kap import load_report_calendar
    as_of = min(pd.Timestamp(as_of or config.AS_OF), pd.Timestamp(config.AS_OF))
    cal = load_report_calendar(ticker, as_of)
    if cal.empty:
        return [_issue("NO_FUNDAMENTAL_DATA" if required else "TOOL_WARNING",
                       f"{ticker}: no KAP financial report published by {as_of.date()}", ticker=ticker)]
    issues = []
    if (cal["publish_ts"] >= as_of + pd.Timedelta(days=1)).any():
        issues.append(_issue("FUNDAMENTAL_PUBLISHED_AFTER_AS_OF", f"{ticker}: report published after as_of", ticker=ticker))
    if (cal["publish_ts"].dt.normalize() < cal["period_end"]).any():
        issues.append(_issue("PRICE_FUNDAMENTAL_PERIOD_MISMATCH", f"{ticker}: report published before its period end",
                             ticker=ticker))
    px = get_stock_history(ticker, warmup=True)
    uncovered = [str(d.date()) for d in cal["event_day"].dropna() if d not in px.index and d <= px.index.max()]
    if uncovered:
        issues.append(_issue("PRICE_FUNDAMENTAL_PERIOD_MISMATCH", f"{ticker}: event days without a price bar {uncovered}",
                             ticker=ticker))
    age = (as_of - cal["period_end"].max()).days
    if age > THRESHOLDS["stale_fundamentals_days"]:
        issues.append(_issue("STALE_FUNDAMENTALS", f"{ticker}: latest disclosed period ended {age} days before as_of",
                             ticker=ticker))
    return issues


def check_macro(start=None, end=None) -> list[dict]:
    from .macro import load_series
    s = pd.Timestamp(start or config.ANALYSIS_START)
    e = min(pd.Timestamp(end or config.AS_OF), pd.Timestamp(config.AS_OF))
    issues = [_issue("CPI_RELEASE_DATE_APPROXIMATED", "CPI publication dated by the '3rd of next month' rule")]
    for name in ("usdtry", "eurtry"):
        d = load_series(name)
        d = d[(d["date"] >= s) & (d["date"] <= e)]["date"]
        gaps = d.diff().dt.days
        if d.empty or gaps.max() > THRESHOLDS["macro_gap_days"]:
            issues.append(_issue("MACRO_GAP", f"{name}: longest gap {gaps.max()} days in period"))
    return issues


def scan_lookahead(obj, as_of=None, path: str = "bundle") -> list[dict]:
    """Recursively flag any date (string, Timestamp or date index) later than as_of."""
    as_of = min(pd.Timestamp(as_of or config.AS_OF), pd.Timestamp(config.AS_OF))
    found = []

    def visit(x, p):
        if isinstance(x, dict):
            for k, v in x.items():
                visit(v, f"{p}.{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                visit(v, f"{p}[{i}]")
        elif isinstance(x, pd.DataFrame):
            if isinstance(x.index, pd.DatetimeIndex) and len(x) and x.index.max() > as_of:
                found.append(_issue("LOOKAHEAD_DATE_AFTER_AS_OF", f"{p}: index reaches {x.index.max().date()}", path=p))
            for c in x.columns:
                if pd.api.types.is_datetime64_any_dtype(x[c]) and x[c].max() > as_of + pd.Timedelta(days=1):
                    found.append(_issue("LOOKAHEAD_DATE_AFTER_AS_OF", f"{p}.{c}: reaches {x[c].max()}", path=p))
        elif isinstance(x, (pd.Timestamp, np.datetime64)):
            if pd.Timestamp(x).normalize() > as_of:
                found.append(_issue("LOOKAHEAD_DATE_AFTER_AS_OF", f"{p}: {pd.Timestamp(x).date()}", path=p))
        elif isinstance(x, str):
            m = DATE_RE.match(x)
            if m and len(x) <= 19:
                try:
                    if pd.Timestamp(m.group(1)) > as_of:
                        found.append(_issue("LOOKAHEAD_DATE_AFTER_AS_OF", f"{p}: {x}", path=p))
                except ValueError:
                    pass
        elif hasattr(x, "isoformat") and not isinstance(x, (int, float)):
            try:
                if pd.Timestamp(x) > as_of:
                    found.append(_issue("LOOKAHEAD_DATE_AFTER_AS_OF", f"{p}: {x}", path=p))
            except (TypeError, ValueError):
                pass

    visit(obj, path)
    return found


def _is_subset(path: str, text: str) -> bool:
    """Condition sub-groups and out-of-sample checks are secondary evidence (user decision 2026-11-23):
    a very small count there is only a warning; it escalates to INVESTIGATE only in the primary statistic."""
    sub_condition = ".conditions." in path and not path.endswith(".conditions.ALL")
    return sub_condition or "OUT_OF_SAMPLE" in text


def collect_tool_warnings(obj, path: str = "bundle") -> list[dict]:
    """Turn the 'warnings' lists and NO_DATA statuses inside tool outputs into gate issues."""
    issues = []

    def visit(x, p):
        if isinstance(x, dict):
            if x.get("status") == "NO_DATA":
                issues.append(_issue("NO_FUNDAMENTAL_DATA", f"{p}: tool returned NO_DATA", path=p))
            for k, v in x.items():
                if k == "warnings" and isinstance(v, list):
                    for w in v:
                        code = str(w).split(":")[0].strip()
                        if code.startswith("SMALL_SAMPLE"):
                            code = "SMALL_SAMPLE"
                        n = re.search(r"only (\d+)", str(w))
                        if (code in ("SMALL_SAMPLE", "FEW_TRADES") and n and not _is_subset(p, str(w))
                                and int(n.group(1)) < THRESHOLDS["very_small_sample"]):
                            code = "VERY_SMALL_SAMPLE"
                        issues.append(_issue(code if code in SEVERITY else "TOOL_WARNING", f"{p}: {w}", path=p))
                else:
                    visit(v, f"{p}.{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                visit(v, f"{p}[{i}]")

    visit(obj, path)
    return issues


def check_data_quality(bundle: dict | None = None, tickers=(), start=None, end=None, as_of=None,
                       needs_fundamentals: bool = False, needs_macro: bool = False) -> dict:
    """Run every applicable check and return the gate status with all issues."""
    issues, checks = [], []
    for t in tickers:
        issues += check_price_history(t, start, end)
        checks.append(f"price_history:{t}")
        if needs_fundamentals:
            issues += check_fundamentals(t, as_of)
            checks.append(f"fundamentals:{t}")
    if needs_macro:
        issues += check_macro(start, end)
        checks.append("macro")
    if bundle is not None:
        issues += scan_lookahead(bundle, as_of)
        issues += collect_tool_warnings(bundle)
        checks += ["lookahead_scan", "tool_warnings"]
    # de-duplicate identical findings
    seen, unique = set(), []
    for i in issues:
        key = (i["code"], i["detail"])
        if key not in seen:
            seen.add(key)
            unique.append(i)
    level = max((LEVELS.index(i["severity"]) for i in unique), default=0)
    by = {lvl: [i for i in unique if i["severity"] == lvl] for lvl in LEVELS[1:]}
    return {"gate": LEVELS[level], "as_of": str(min(pd.Timestamp(as_of or config.AS_OF), pd.Timestamp(config.AS_OF)).date()),
            "checks_run": checks, "n_issues": len(unique),
            "hard_blocks": by["HARD_BLOCK"], "unsafe": by["ANALYSIS_UNSAFE"],
            "investigate": by["INVESTIGATE"], "warnings": by["PASS_WITH_WARNINGS"]}
