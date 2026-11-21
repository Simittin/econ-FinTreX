"""Fetch KAP 'Finansal Rapor' disclosures for a few tickers with the user's kapscrapper modules.

Used once (2026-11-21) to add TRALT/TRMET/TRENJ, which the original collection missed because they were
not in kapscrapper/companies.txt. Only financial-report pages are fetched (no attachments), so the output
records have the same layout as the rest of the KAP dump and are picked up by bist_harness.kap.

Run with the scraper's own virtual environment:
    C:\\Users\\Melih\\Desktop\\kapscrapper\\.venv\\Scripts\\python.exe scripts/fetch_kap_financial_reports.py ^
        --scraper C:\\Users\\Melih\\Desktop\\kapscrapper --out C:\\Users\\Melih\\Desktop\\kapdata\\koza_fr.jsonl ^
        --start 01.12.2022 --end 19.10.2026 TRALT TRMET TRENJ KOZAL KOZAA IPEKE
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scraper", required=True, help="kapscrapper folder")
    ap.add_argument("--out", required=True, help="output JSONL (appended; already written disclosures are skipped)")
    ap.add_argument("--start", required=True, help="DD.MM.YYYY")
    ap.add_argument("--end", required=True, help="DD.MM.YYYY")
    ap.add_argument("codes", nargs="+", help="stock codes (current and former)")
    args = ap.parse_args()

    sys.path.insert(0, args.scraper)
    import httpx
    import kap_details
    import kap_disclosures as kd
    import kap_financials
    from kap_http import connection_options
    from kap_output import as_json, disclosure_record

    kd.WATCHLIST.clear()
    kd.WATCHLIST.update(args.codes)          # fetch_list filters on this module-level set
    start = datetime.strptime(args.start, kd.DATE_FORMAT).date()
    end = datetime.strptime(args.end, kd.DATE_FORMAT).date()
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["disclosure_index"] for line in out.open(encoding="utf-8")}

    log = lambda m: print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)
    found = []
    with httpx.Client(headers=kd.HEADERS, timeout=60, **connection_options(None)) as client:
        for first, last in kd.months(start, end):
            month = kd.fetch_list(client, first, last)
            fr = [d for d in month if d.disclosureClass == "FR" and d.title == "Finansal Rapor"]
            log(f"{first:%m.%Y}: {len(month)} disclosures of {sorted(args.codes)}, {len(fr)} financial reports")
            found += fr
        todo = [d for d in found if d.disclosureIndex not in done]
        log(f"{len(found)} financial reports listed, {len(todo)} to fetch")
        for i, d in enumerate(sorted(todo, key=lambda d: d.published), 1):
            page = kap_details.parse_page(kap_details.fetch_page(client, d.disclosureIndex))
            items = kap_financials.parse_financials(page["html"]) if "financial-table" in page["html"] else []
            record = disclosure_record(kd.list_fields(d), page, items, {})
            with out.open("a", encoding="utf-8", errors="replace") as f:
                f.write(as_json(record) + "\n")
            log(f"  [{i}/{len(todo)}] {d.stockCode} {d.year}/{d.donem} published {d.publishDate}: {len(items)} items")
    print("summary:", Counter((d.stockCode, d.year, d.donem) for d in found).most_common())


if __name__ == "__main__":
    main()
