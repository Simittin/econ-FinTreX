"""Freeze the list of companies listed on Borsa Istanbul (stock codes and KAP titles) into config/bist_listed.csv.

    python scripts/fetch_bist_listed.py                 # download from KAP
    python scripts/fetch_bist_listed.py --html page.html # parse a saved copy of the page

Source: KAP (Kamuyu Aydinlatma Platformu), public page "BIST Şirketleri" (https://www.kap.org.tr/tr/bist-sirketler).
The harness uses the list to tell a stock code in a question from other upper-case words (CBRT, SELL, OHLCV):
a word is a stock only if it is a listed code (bist_harness/harness/entities.py). The system stays offline: the
list is a frozen file like the price snapshot, refreshed only by running this script.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import urllib.request
from datetime import date
from pathlib import Path

URL = "https://www.kap.org.tr/tr/bist-sirketler"
OUT = Path(__file__).resolve().parents[1] / "config" / "bist_listed.csv"
_ENTRY = re.compile(r'"kapMemberTitle":"([^"]*)"[^{}]*?"stockCode":"([^"]*)"')


def parse(html: str) -> list[tuple[str, str]]:
    """(stock code, company title) pairs; an entry with several codes ('ALBRK, ALK') gives one pair per code."""
    text = html.replace('\\"', '"')
    out = {}
    for title, codes in _ENTRY.findall(text):
        for code in (c.strip().upper() for c in codes.split(",")):
            if code:
                out.setdefault(code, title.strip())
    return sorted(out.items())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--html", help="a saved copy of the KAP page instead of downloading it")
    a = ap.parse_args(argv)
    if a.html:
        html = Path(a.html).read_text(encoding="utf-8")
    else:
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (research data snapshot)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            html = r.read().decode("utf-8")
    rows = parse(html)
    if len(rows) < 300:
        print(f"only {len(rows)} codes parsed: the page layout may have changed; nothing written", file=sys.stderr)
        return 1
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "company", "source", "retrieved"])
        for code, title in rows:
            w.writerow([code, title, "KAP bist-sirketler", date.today().isoformat()])
    print(f"{len(rows)} listed codes -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
