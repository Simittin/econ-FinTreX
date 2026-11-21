"""KAP financial-report index: disclosure timestamps and original XBRL values.

Source: user-collected KAP JSONL dump (one disclosure per line). Only 'Finansal Rapor'
disclosures of universe tickers are kept. The values are the ORIGINAL figures as
published on KAP (not later restatements), so they are point-in-time by construction.

Event-day rule (user-approved): a report published on a trading day before 18:00
(Europe/Istanbul) has event day = that day; otherwise the next trading day.
Returns are measured from the last close BEFORE publication.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

from . import config
from .data import get_index_history, load_universe

FUND_DIR = config.DATA_DIR / "fundamentals"
REPORTS_PATH = FUND_DIR / "kap_reports.parquet"
ITEMS_PATH = FUND_DIR / "kap_items.parquet"
MARKET_CLOSE = "18:00:00"
TERM_END = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}


def _unit(currency: str | None) -> float:
    """'1.000 TL' -> 1000, 'TL' -> 1, '1.000.000 TL' -> 1e6."""
    if not currency:
        return 1.0
    head = currency.split()[0]
    return float(head.replace(".", "")) if head.replace(".", "").isdigit() else 1.0


# Renamed tickers (Koza group, 2025): older disclosures may carry the former code.
TICKER_ALIASES = {"KOZAL": "TRALT", "KOZAA": "TRMET", "IPEKE": "TRENJ"}


def _match_tickers(stock_code: str | None, universe: set[str]) -> list[str]:
    if not stock_code:
        return []
    codes = [TICKER_ALIASES.get(c.strip(), c.strip()) for c in stock_code.split(",")]
    return list(dict.fromkeys(c for c in codes if c in universe))


def build_kap_index(src_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan the JSONL dump once; write report metadata and XBRL items to data/fundamentals/."""
    universe = set(load_universe()["ticker"])
    reports, items = [], []
    for path in sorted(glob.glob(str(Path(src_dir) / "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"Finansal Rapor"' not in line:
                    continue
                r = json.loads(line)
                if r.get("disclosure_class") != "FR" or r.get("title") != "Finansal Rapor":
                    continue
                tickers = _match_tickers(r.get("stock_code"), universe)
                if not tickers:
                    continue
                fs = r.get("financial_statements") or []
                consolidation = next((s.get("consolidation") for s in fs if s.get("consolidation")), None)
                for t in tickers:
                    reports.append({
                        "ticker": t, "disclosure_index": r["disclosure_index"],
                        "publish_ts": r["publish_date"], "year": r.get("year"), "term": r.get("term"),
                        "consolidation": consolidation, "is_late": r.get("is_late"),
                        "is_changed": r.get("is_changed"), "url": r.get("url"),
                    })
                for s in fs:
                    unit = _unit(s.get("currency"))
                    for it in s.get("items") or []:
                        v = it.get("value")
                        if not isinstance(v, (int, float)):
                            continue
                        items.append({
                            "disclosure_index": r["disclosure_index"], "statement": s.get("statement"),
                            "consolidation": s.get("consolidation"), "concept": it.get("concept"),
                            "label": it.get("label"), "member": it.get("member"),
                            "period_start": it.get("period_start"), "period_end": it.get("period_end"),
                            "period_label": it.get("period_label"), "value": float(v) * unit,
                        })
    rep = pd.DataFrame(reports)
    rep["publish_ts"] = pd.to_datetime(rep["publish_ts"])
    rep = rep.dropna(subset=["year", "term"]).astype({"year": int, "term": int})
    it = pd.DataFrame(items).drop_duplicates()
    # period end = reported balance-sheet date (handles non-calendar fiscal years, e.g. MAVI Feb-Jan);
    # falls back to the calendar quarter end implied by (year, term)
    bs_end = (it[(it["concept"] == "ifrs-full_Assets") & (it["period_label"] == "Cari Dönem")]
              .groupby("disclosure_index")["period_end"].first())
    calendar_end = pd.to_datetime(rep["year"].astype(str) + "-" + rep["term"].map(TERM_END))
    rep["period_end"] = pd.to_datetime(rep["disclosure_index"].map(bs_end)).fillna(calendar_end)
    FUND_DIR.mkdir(parents=True, exist_ok=True)
    rep.to_parquet(REPORTS_PATH, index=False)
    it.to_parquet(ITEMS_PATH, index=False)
    return rep, it


def event_day(publish_ts: pd.Timestamp, calendar: pd.DatetimeIndex) -> pd.Timestamp | None:
    """First trading day whose close comes after publication."""
    d = publish_ts.normalize()
    same_day_ok = publish_ts.strftime("%H:%M:%S") < MARKET_CLOSE
    later = calendar[(calendar > d) | ((calendar == d) & same_day_ok)]
    return later[0] if len(later) else None


def load_report_calendar(ticker: str | None = None, as_of=None) -> pd.DataFrame:
    """One row per (ticker, fiscal period): FIRST publication, its event day, and point-in-time flags.

    Only reports published on or before AS_OF are returned. Consolidated statements are
    preferred; non-consolidated are used when a company publishes no consolidated report.
    """
    rep = pd.read_parquet(REPORTS_PATH)
    as_of_ts = min(pd.Timestamp(as_of or config.AS_OF), pd.Timestamp(config.AS_OF)) + pd.Timedelta(days=1)
    if ticker:
        rep = rep[rep["ticker"] == ticker.upper()]
    rep = rep[rep["publish_ts"] < as_of_ts]
    rep = rep.assign(_cons=(rep["consolidation"] != "Konsolide").astype(int))
    rep = rep.sort_values(["ticker", "year", "term", "_cons", "publish_ts"])
    versions = rep.groupby(["ticker", "year", "term"]).size().rename("n_versions")
    first = rep.groupby(["ticker", "year", "term"]).head(1).drop(columns="_cons")
    first = first.join(versions, on=["ticker", "year", "term"])
    cal = get_index_history(warmup=True).index
    first["event_day"] = [event_day(ts, cal) for ts in first["publish_ts"]]
    first["base_day"] = [cal[cal < ed][-1] if ed is not None and (cal < ed).any() else None
                         for ed in first["event_day"]]
    first["published_after_close"] = first["publish_ts"].dt.strftime("%H:%M:%S") >= MARKET_CLOSE
    return first.reset_index(drop=True)


def load_report_items(disclosure_index: int) -> pd.DataFrame:
    it = pd.read_parquet(ITEMS_PATH, filters=[("disclosure_index", "==", int(disclosure_index))])
    return it
