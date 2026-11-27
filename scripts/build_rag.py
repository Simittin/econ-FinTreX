"""Build the RAG file of the submission: knowledge-base documents with their source metadata (JSON).

    python scripts/build_rag.py                     # -> submission/rag/

The knowledge the system works from, as documents: every document has an id, a type, a title, a text and a
`source_id` pointing to its entry in `sources` (publisher, URL, retrieval, point-in-time rule, files with SHA-256).
Nothing published after the analysis date (config.AS_OF) is included.

  knowledge_base.json   sources; documents of the datasets ("datalar"), the 15 deterministic tools and the harness
                        actions ("tool açıklamaları"), the MCP server and its functions ("mcp açıklamaları"), and
                        the project glossary
  news.json             KAP disclosures ("haberler"): one document per disclosure and stock, non-routine categories
  company_events.json   company events ("şirket olayları"): financial report publications (KAP) and the capital
                        increases applied to the price data (config/corporate_actions.csv)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from bist_harness import config, macro, tools  # noqa: E402
from bist_harness.harness import mcp_api  # noqa: E402
from bist_harness.harness.agent import ACTION_DOCS, function_schema  # noqa: E402
from bist_harness.harness.session import AnalysisSession  # noqa: E402

AS_OF_END = pd.Timestamp(config.AS_OF) + pd.Timedelta(days=1)       # published on or before the analysis date
CONSOLIDATION = {"Konsolide": "consolidated", "Konsolide Olmayan": "unconsolidated"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_entry(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}


def doc(id_: str, type_: str, title: str, text: str, source_id: str, **meta) -> dict:
    return {"id": id_, "type": type_, "title": title, "text": " ".join(text.split()), "source_id": source_id,
            "metadata": {k: v for k, v in meta.items() if v is not None}}


def day(ts) -> str | None:
    return None if pd.isna(ts) else pd.Timestamp(ts).strftime("%Y-%m-%d")


def sources() -> dict[str, dict]:
    raw = sorted(config.RAW_DIR.glob("*.parquet"))
    pit = f"nothing published after the analysis date {config.AS_OF} is used"
    return {
        "yahoo_prices": {
            "name": "Daily prices of the study universe and the BIST 100 index", "publisher": "Yahoo Finance",
            "url": "https://finance.yahoo.com", "access": "yfinance (bist_harness/data.py), frozen snapshot",
            "notes": "OHLC, adjusted close, volume; capital increases Yahoo left unadjusted are adjusted with "
                     "config/corporate_actions.csv; 2023 used only to warm up indicators",
            "point_in_time": pit, "files": [file_entry(p) for p in raw]},
        "tcmb_evds": {
            "name": "Exchange rates and CPI", "publisher": "TCMB EVDS (CPI by TÜİK)", "url": macro.EVDS_URL,
            "series": {k: v for k, v in macro.EVDS_SERIES.items()},
            "point_in_time": "each observation has a publish_date (FX same day, CPI month M on the 3rd of M+1); "
                             + pit,
            "files": [file_entry(config.DATA_DIR / "macro" / f"{k}.parquet") for k in ("usdtry", "eurtry",
                                                                                     "cpi_index")]},
        "tcmb_policy_rate": {
            "name": "TCMB one-week repo rate", "publisher": "TCMB", "url": macro.TCMB_REPO_URL,
            "point_in_time": "dated by the effective date; " + pit,
            "files": [file_entry(config.DATA_DIR / "macro" / "policy_rate.parquet")]},
        "fred_fed": {
            "name": "Federal Reserve target range", "publisher": "FRED (St. Louis Fed)",
            "url": "https://fred.stlouisfed.org/series/DFEDTARU", "series": {"fed_upper": "DFEDTARU",
                                                                            "fed_lower": "DFEDTARL"},
            "point_in_time": "dated by the effective date; " + pit,
            "files": [file_entry(config.DATA_DIR / "macro" / f"{k}.parquet") for k in ("fed_upper", "fed_lower")]},
        "kap_financial_reports": {
            "name": "Financial statements (XBRL) of the listed companies", "publisher": "KAP (Kamuyu Aydınlatma "
            "Platformu)", "url": "https://www.kap.org.tr", "access": "user-collected KAP dump (bist_harness/kap.py)",
            "point_in_time": "a quarter is usable from the publication time of its KAP report; " + pit,
            "files": [file_entry(config.DATA_DIR / "fundamentals" / f) for f in ("kap_reports.parquet",
                                                                                 "kap_items.parquet")]},
        "kap_disclosures": {
            "name": "KAP disclosures as company event metadata", "publisher": "KAP", "url": "https://www.kap.org.tr",
            "access": "user-collected KAP dump (bist_harness/news.py)",
            "notes": "a disclosure is the company's own statement: context, not a verified fact and not a price "
                     "direction; macro news is not in this source",
            "point_in_time": pit, "files": [file_entry(config.DATA_DIR / "news" / "kap_news.parquet")]},
        "project_config": {
            "name": "Study universe, listed companies, corporate actions, glossary", "publisher": "this project",
            "notes": "universe.csv: 30 core stocks and their sector peers; bist_listed.csv from KAP 'BIST Şirketleri'",
            "files": [file_entry(p) for p in sorted(config.CONFIG_DIR.glob("*.csv"))]},
        "project_code": {
            "name": "Deterministic tools, harness and MCP server", "publisher": "this project",
            "files": [file_entry(ROOT / p) for p in ("bist_harness/tools.py", "bist_harness/harness/agent.py",
                                                     "bist_harness/harness/mcp_api.py", "mcp_server.py")]},
    }


def dataset_docs(universe: pd.DataFrame) -> list[dict]:
    out = []
    names = universe.set_index("ticker")
    for p in sorted(config.RAW_DIR.glob("*.parquet")):
        d = pd.read_parquet(p)
        tkr = p.name.replace(".IS.parquet", "").replace(".parquet", "")
        row = names.loc[tkr] if tkr in names.index else None
        what = "BIST 100 index" if tkr.startswith("XU100") else f"{tkr} ({row['sector_tr']}, {row['role']})" \
            if row is not None else tkr
        out.append(doc(f"data:prices:{tkr}", "dataset", f"Daily prices: {what}",
                       f"Daily open, high, low, close, adjusted close and volume of {what} from {day(d.index.min())} "
                       f"to {day(d.index.max())}, {len(d)} trading days. Read by get_stock_history / "
                       f"get_index_history and every price-based tool.", "yahoo_prices",
                       ticker=tkr, sector_group=None if row is None else row["sector_group"],
                       start=day(d.index.min()), end=day(d.index.max()), rows=len(d),
                       file=f"data/raw/{p.name}"))
    for k, src in macro.SOURCES.items():
        d = pd.read_parquet(config.DATA_DIR / "macro" / f"{k}.parquet")
        d = d[pd.to_datetime(d["publish_date"]) < AS_OF_END]
        sid = "tcmb_evds" if k in macro.EVDS_SERIES else "tcmb_policy_rate" if k == "policy_rate" else "fred_fed"
        out.append(doc(f"data:macro:{k}", "dataset", f"Macro series: {k}",
                       f"{src}. {len(d)} observations from {day(d['date'].min())} to {day(d['date'].max())}, each "
                       f"with its publication date. Read by get_macro_context.", sid,
                       series=k, start=day(d["date"].min()), end=day(d["date"].max()), rows=len(d),
                       file=f"data/macro/{k}.parquet"))
    rep = pd.read_parquet(config.DATA_DIR / "fundamentals" / "kap_reports.parquet")
    out.append(doc("data:fundamentals", "dataset", "Quarterly financial statements (KAP XBRL)",
                   f"{len(rep)} financial reports of {rep['ticker'].nunique()} companies with their KAP publication "
                   "time and the XBRL items (balance sheet, income statement, cash flow). EBITDA = gross profit - "
                   "general administrative - marketing - R&D expenses + depreciation. Read by "
                   "get_fundamental_metrics and calculate_fundamental_change.", "kap_financial_reports",
                   reports=len(rep), companies=int(rep["ticker"].nunique()),
                   files=["data/fundamentals/kap_reports.parquet", "data/fundamentals/kap_items.parquet"]))
    news = pd.read_parquet(config.DATA_DIR / "news" / "kap_news.parquet")
    out.append(doc("data:news", "dataset", "KAP disclosures (company event metadata)",
                   f"{len(news)} disclosure-stock pairs with publication time, KAP id, title, summary and an event "
                   "category from the KAP title or keywords. Read by get_news_events and the news risk veto of the "
                   "harness.", "kap_disclosures", rows=len(news), file="data/news/kap_news.parquet"))
    out.append(doc("data:universe", "dataset", "Study universe",
                   f"{(universe['role'] == 'core').sum()} core stocks analysed and {(universe['role'] != 'core').sum()} "
                   f"sector peers used only as reference, in {universe['sector_group'].nunique()} sector groups.",
                   "project_config", file="config/universe.csv",
                   core=sorted(universe.loc[universe["role"] == "core", "ticker"])))
    return out


def tool_docs() -> list[dict]:
    out = []
    for name, fn in tools.REGISTRY.items():
        schema = function_schema(name, fn, fn.__doc__ or name, enforce=False, doc_chars=100_000)["function"]
        out.append(doc(f"tool:{name}", "tool", name, schema["description"], "project_code",
                       signature=f"{name}{inspect.signature(fn)}", parameters=schema["parameters"],
                       harness_fills_arguments=name in tools.HARNESS_FILLED, module="bist_harness/tools.py"))
    for name, text in ACTION_DOCS.items():
        fn = getattr(AnalysisSession, name, None)
        params = function_schema(name, fn, text, enforce=False, doc_chars=100_000)["function"]["parameters"] \
            if fn else None
        out.append(doc(f"harness_action:{name}", "harness_action", name, text, "project_code", parameters=params,
                       module="bist_harness/harness/session.py"))
    return out


def mcp_docs() -> list[dict]:
    src = (ROOT / "mcp_server.py").read_text(encoding="utf-8")
    out = [doc("mcp:server", "mcp_server", "MCP server bist-harness (stdio, offline)",
               (src.split('"""')[1]), "project_code", run="python mcp_server.py",
               dev_mode="python mcp_server.py --raw-tools (the 15 raw tools, development only)", file="mcp_server.py")]
    for name, fn in mcp_api.HARNESS_API.items():
        out.append(doc(f"mcp:{name}", "mcp_function", name, fn.__doc__ or name, "project_code",
                       signature=f"{name}{inspect.signature(fn)}", module="bist_harness/harness/mcp_api.py"))
    return out


def glossary_docs() -> list[dict]:
    with open(config.GLOSSARY_PATH, encoding="utf-8") as f:
        return [doc(f"glossary:{r['term']}", "glossary", r["term"], r["meaning"], "project_config", kind=r["kind"])
                for r in csv.DictReader(f)]


def news_docs() -> list[dict]:
    d = pd.read_parquet(config.DATA_DIR / "news" / "kap_news.parquet")
    d = d[(d["publish_ts"] < AS_OF_END) & (d["category"] != "ROUTINE")].sort_values("publish_ts")
    return [doc(f"kap:{r.disclosure_index}:{r.ticker}", "news", r.title,
                f"{r.company}: {r.title}. {r.summary or ''}", "kap_disclosures",
                ticker=r.ticker, relation=r.relation, published=pd.Timestamp(r.publish_ts).isoformat(sep=" "),
                category=r.category, is_correction=bool(r.is_correction), kap_id=int(r.disclosure_index),
                url=f"https://www.kap.org.tr/tr/Bildirim/{r.disclosure_index}")
            for r in d.itertuples(index=False)]


def event_docs() -> list[dict]:
    rep = pd.read_parquet(config.DATA_DIR / "fundamentals" / "kap_reports.parquet")
    rep = rep[rep["publish_ts"] < AS_OF_END].sort_values("publish_ts")
    out = [doc(f"report:{r.disclosure_index}", "financial_report",
               f"{r.ticker} {r.year}/Q{r.term} financial report",
               f"{r.ticker} published its {CONSOLIDATION.get(r.consolidation, r.consolidation)} financial report "
               f"for the period ending {day(r.period_end)} (fiscal {r.year}, {3 * int(r.term)} months cumulative) "
               f"on KAP at "
               f"{pd.Timestamp(r.publish_ts).isoformat(sep=' ')}{' (late)' if r.is_late else ''}.",
               "kap_financial_reports", ticker=r.ticker, year=int(r.year), term=int(r.term),
               period_end=day(r.period_end), published=pd.Timestamp(r.publish_ts).isoformat(sep=" "),
               consolidation=r.consolidation, kap_id=int(r.disclosure_index), url=r.url)
           for r in rep.itertuples(index=False)]
    with open(config.CONFIG_DIR / "corporate_actions.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append(doc(f"corporate_action:{r['ticker']}:{r['break_date']}", "corporate_action",
                           f"{r['ticker']} {r['action']} capital increase on {r['break_date']}",
                           f"{r['ticker']}: {r['action']} capital increase, ratio {r['capital_ratio']}"
                           f"{', subscription price ' + r['subscription_price'] + ' TL' if r['subscription_price'] else ''}"
                           f", effective {r['break_date']}. Evidence: {r['kap_evidence']}. Prices before this date "
                           "are adjusted.", "project_config", ticker=r["ticker"], date=r["break_date"],
                           action=r["action"], capital_ratio=float(r["capital_ratio"])))
    return out


def write(path: Path, payload: dict) -> dict:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return {"file": path.name, "documents": len(payload["documents"]), "bytes": path.stat().st_size,
            "sha256": sha256(path)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="submission/rag")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"project": "FinTreX BIST 100 harness", "as_of": config.AS_OF, "analysis_start": config.ANALYSIS_START,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code_commit": commit,
            "point_in_time": f"only information published on or before {config.AS_OF}"}
    universe = pd.read_csv(config.CONFIG_DIR / "universe.csv")
    srcs = sources()
    files = [write(out / "knowledge_base.json",
                   {"meta": meta, "sources": srcs,
                    "documents": dataset_docs(universe) + tool_docs() + mcp_docs() + glossary_docs()}),
             write(out / "news.json", {"meta": {**meta, "note": "ROUTINE disclosures are left out (as in "
                                                "get_news_events by default)"}, "documents": news_docs()}),
             write(out / "company_events.json", {"meta": meta, "documents": event_docs()})]
    print(json.dumps(files, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
