"""Point-in-time fundamental metrics from ORIGINAL KAP XBRL figures.

Each row = one fiscal period, as known on its first publication (see kap.py).
Units: TL, in the purchasing power of THAT report (TMS 29 era). Rules:
* YoY growth uses the same report's prior-year comparative -> both sides in the
  same unit (real growth under inflation accounting).
* TTM(X) = YTD_cur + k * FY_prev - YTD_prev_comparative, where FY_prev comes from
  the previous annual report and k = (prior year-end total assets restated in the
  current report) / (the same figure originally reported). k == 1 before TMS 29.
* Quarter values: '3 Aylık' column when reported; Q1 = YTD; otherwise YTD minus the
  previous report's YTD (mixed units under TMS 29 -> flagged).
* EBITDA (user-approved core definition) = Gross profit - G&A - Marketing - R&D + D&A.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import get_stock_history
from .kap import ITEMS_PATH, load_report_calendar

CUR, PREV, CUR_Q, PREV_Q = "Cari Dönem", "Önceki Dönem", "Cari Dönem 3 Aylık", "Önceki Dönem 3 Aylık"

C = {
    "revenue": ["ifrs-full_Revenue"],
    "gross_profit": ["ifrs-full_GrossProfit"],
    "admin": ["ifrs-full_AdministrativeExpense"],
    "marketing": ["kap-fr_MarketingExpense", "ifrs-full_SellingExpense", "ifrs-full_DistributionCosts"],
    "rnd": ["ifrs-full_ResearchAndDevelopmentExpense"],
    "operating_profit": ["ifrs-full_ProfitLossFromOperatingActivities"],
    "net_profit_parent": ["ifrs-full_ProfitLossAttributableToOwnersOfParent"],
    "net_profit": ["ifrs-full_ProfitLoss"],
    "da": ["ifrs-full_AdjustmentsForDepreciationAndAmortisationExpense"],
    "cash": ["ifrs-full_CashAndCashEquivalents"],
    "st_fin_inv": ["kap-fr_CurrentFinancialInvestments"],
    "st_borrowings": ["kap-fr_CurrentBorowings", "kap-fr_CurrentBorrowings", "ifrs-full_ShorttermBorrowings"],
    "st_portion_lt": ["kap-fr_CurrentPortionOfNoncurrentBorrowings"],
    "lt_borrowings": ["ifrs-full_LongtermBorrowings"],
    "current_assets": ["ifrs-full_CurrentAssets"],
    "inventories": ["ifrs-full_Inventories"],
    "current_liabilities": ["ifrs-full_CurrentLiabilities"],
    "total_assets": ["ifrs-full_Assets"],
    "equity_parent": ["ifrs-full_EquityAttributableToOwnersOfParent", "ifrs-full_Equity"],
    "equity_total": ["ifrs-full_Equity"],
    "minority": ["ifrs-full_NoncontrollingInterests"],
    "issued_capital": ["ifrs-full_IssuedCapital"],
    "ocf": ["ifrs-full_CashFlowsFromUsedInOperatingActivities"],
    "capex": ["kap-fr_PurchaseOfPropertyPlantEquipmentAndIntangibleAssetsClassifiedAsInvestingActivities"],
    # banks (doc: banks must not be analysed with industrial ratios)
    "nii": ["kap-fr_InterestIncomeOrExpense"],
    "net_fee": ["kap-fr_FeeAndCommissionIncomeOrExpenses"],
    "loans": ["kap-fr_Loans"],
    "ecl": ["kap-fr_AllowanceForExpectedCreditLosses"],
    "deposits": ["kap-fr_Deposits"],
    # insurers
    "gwp": ["kap-fr_GrossWrittenPremiumsClassifiedAsNonlifeTechnicalIncome"],
    "earned_premiums": ["kap-fr_EarnedPremiumsClassifiedAsNonlifeTechnicalIncomeNetOfReinsurerShare"],
    "technical_balance": ["kap-fr_TechnicalPartBalance"],
}
FLOW = {"revenue", "gross_profit", "admin", "marketing", "rnd", "operating_profit",
        "net_profit_parent", "net_profit", "da", "ocf", "capex",
        "nii", "net_fee", "gwp", "earned_premiums", "technical_balance"}


def sector_type(x: dict) -> str:
    if x.get("deposits") is not None:
        return "BANK"
    if x.get("technical_balance") is not None:
        return "INSURANCE"
    return "INDUSTRIAL"


def _pick(items: pd.DataFrame, key: str, label: str) -> float | None:
    sub = items[items["period_label"] == label]
    for concept in C[key]:
        v = sub.loc[sub["concept"] == concept, "value"]
        if len(v):
            return float(v.iloc[0])
    return None


def _extract(items: pd.DataFrame) -> dict:
    items = items[items["member"].isna()]
    out = {}
    for key in C:
        out[key] = _pick(items, key, CUR)
        out[key + "__prev"] = _pick(items, key, PREV)
        if key in FLOW:
            out[key + "__q"] = _pick(items, key, CUR_Q)
            out[key + "__prev_q"] = _pick(items, key, PREV_Q)
    return out


def _nz(*vals) -> float:
    return float(sum(v for v in vals if v is not None))


def _div(a, b):
    return None if a is None or b in (None, 0) or (isinstance(b, float) and np.isnan(b)) else a / b


def _ebitda(x: dict, sfx: str):
    gp = x.get("gross_profit" + sfx)
    if gp is None or x.get("da" + sfx) is None:
        return None
    return gp + _nz(x.get("admin" + sfx), x.get("marketing" + sfx), x.get("rnd" + sfx)) + x["da" + sfx]


def _raw_reports(ticker: str, as_of=None) -> list[tuple[pd.Series, dict]]:
    cal = load_report_calendar(ticker, as_of)
    if cal.empty:
        return []
    idx = cal["disclosure_index"].astype(int).tolist()
    items = pd.read_parquet(ITEMS_PATH, filters=[("disclosure_index", "in", idx)])
    out = []
    for row in cal.itertuples(index=False):
        it = items[items["disclosure_index"] == row.disclosure_index]
        if row.consolidation:
            it = it[it["consolidation"] == row.consolidation]
        out.append((pd.Series(row._asdict()), _extract(it)))
    return out


def get_fundamental_metrics(ticker: str, as_of=None, start=None, end=None) -> pd.DataFrame:
    """Point-in-time metrics per fiscal period (only reports published <= as_of <= AS_OF)."""
    reps = _raw_reports(ticker, as_of)
    if not reps:
        df = pd.DataFrame()
        df.attrs["meta"] = {"ticker": ticker.upper(), "status": "NO_DATA",
                            "reason": "no KAP financial reports available for this ticker"}
        return df
    by_period = {(r["year"], r["term"]): (r, x) for r, x in reps}
    px = get_stock_history(ticker, warmup=True)
    rows = []
    for (year, term), (r, x) in sorted(by_period.items()):
        flags = []
        prev_rep = by_period.get((year, term - 1)) if term > 1 else None
        fy_prev = by_period.get((year - 1, 4))
        # restatement factor k (TMS 29) for previous annual figures
        k = None
        if fy_prev is not None:
            k = _div(x.get("total_assets__prev"), fy_prev[1].get("total_assets"))
        def ttm(key):
            if term == 4:
                return x.get(key)
            if fy_prev is None or k is None or x.get(key) is None or x.get(key + "__prev") is None \
                    or fy_prev[1].get(key) is None:
                return None
            return x[key] + k * fy_prev[1][key] - x[key + "__prev"]
        def quarter(key):
            if x.get(key + "__q") is not None:
                return x[key + "__q"]
            if term == 1:
                return x.get(key)
            if prev_rep is not None and x.get(key) is not None and prev_rep[1].get(key) is not None:
                flags.append(f"Q_DERIVED_{key.upper()}")
                return x[key] - prev_rep[1][key]
            return None
        stype = sector_type(x)
        q = {key: quarter(key) for key in ("revenue", "gross_profit", "admin", "marketing", "rnd",
                                            "net_profit_parent", "da", "operating_profit")}
        if stype == "BANK":
            q.update({key: quarter(key) for key in ("nii", "net_fee")})
        elif stype == "INSURANCE":
            q.update({key: quarter(key) for key in ("gwp", "earned_premiums", "technical_balance")})
        ebitda_q = None if q["gross_profit"] is None or q["da"] is None else \
            q["gross_profit"] + _nz(q["admin"], q["marketing"], q["rnd"]) + q["da"]
        ebitda_ytd = _ebitda(x, "")
        ebitda_prev_ytd = _ebitda(x, "__prev")
        if term == 4:
            ebitda_ttm = ebitda_ytd
        elif fy_prev is not None and k is not None and None not in (ebitda_ytd, ebitda_prev_ytd):
            fy_e = _ebitda(fy_prev[1], "")
            ebitda_ttm = None if fy_e is None else ebitda_ytd + k * fy_e - ebitda_prev_ytd
        else:
            ebitda_ttm = None
        debt = _nz(x.get("st_borrowings"), x.get("st_portion_lt"), x.get("lt_borrowings"))
        net_debt = debt - _nz(x.get("cash"), x.get("st_fin_inv"))
        np_ttm = ttm("net_profit_parent")
        rev_ttm = ttm("revenue")
        eq_avg = None
        if x.get("equity_parent") is not None and x.get("equity_parent__prev") is not None:
            eq_avg = (x["equity_parent"] + x["equity_parent__prev"]) / 2
        # YoY within the same report (same purchasing power)
        if x.get("revenue__q") is not None and x.get("revenue__prev_q"):
            rev_yoy = x["revenue__q"] / x["revenue__prev_q"] - 1
            np_yoy = _div(x.get("net_profit_parent__q"), x.get("net_profit_parent__prev_q"))
        else:
            rev_yoy = _div(x.get("revenue"), x.get("revenue__prev"))
            rev_yoy = rev_yoy - 1 if rev_yoy is not None else None
            np_yoy = _div(x.get("net_profit_parent"), x.get("net_profit_parent__prev"))
        np_yoy_growth = None
        if np_yoy is not None:
            base = x.get("net_profit_parent__prev_q") if x.get("revenue__q") is not None else x.get("net_profit_parent__prev")
            np_yoy_growth = (np_yoy - 1) if base and base > 0 else None
        if stype == "INDUSTRIAL" and x.get("revenue") is None:
            flags.append("NO_REVENUE_CONCEPT (non-standard taxonomy)")
        if stype == "INDUSTRIAL" and ebitda_ttm is None:
            flags.append("TTM_EBITDA_UNAVAILABLE")
        if stype != "INDUSTRIAL":
            flags.append(f"{stype}: industrial ratios (EBITDA, net debt, current ratio) not applicable")
        def yoy_same_report(key):
            cur, prev = (x.get(key + "__q"), x.get(key + "__prev_q")) if x.get(key + "__q") is not None \
                else (x.get(key), x.get(key + "__prev"))
            return cur / prev - 1 if cur is not None and prev not in (None, 0) and prev > 0 else None
        fin = {}
        if stype == "BANK":
            fin = {"net_interest_income_q": q["nii"], "net_fee_income_q": q["net_fee"],
                   "nii_growth_yoy": yoy_same_report("nii"), "loans": x.get("loans"), "deposits": x.get("deposits"),
                   "loan_to_deposit": _div(x.get("loans"), x.get("deposits")),
                   "ecl_to_loans": _div(None if x.get("ecl") is None else abs(x["ecl"]), x.get("loans")),
                   "equity_to_assets": _div(x.get("equity_total"), x.get("total_assets"))}
        elif stype == "INSURANCE":
            fin = {"gross_written_premiums_q": q["gwp"], "earned_premiums_q": q["earned_premiums"],
                   "technical_balance_q": q["technical_balance"],
                   "technical_margin_q": _div(q["technical_balance"], q["earned_premiums"]),
                   "gwp_growth_yoy": yoy_same_report("gwp"),
                   "equity_to_assets": _div(x.get("equity_total"), x.get("total_assets"))}
        # valuation at event-day close (unadjusted price x shares = issued capital / 1 TL nominal)
        ev_day = r["event_day"]
        price = float(px["raw_close"].loc[ev_day]) if ev_day is not None and ev_day in px.index else None
        mcap = price * x["issued_capital"] if price and x.get("issued_capital") else None
        row = {
            "ticker": ticker.upper(), "sector_type": stype, "period": f"{year}/Q{term}", "year": year, "term": term,
            "period_end": r["period_end"].date(), "publish_ts": r["publish_ts"],
            "event_day": ev_day.date() if ev_day is not None else None,
            "base_day": r["base_day"].date() if r["base_day"] is not None else None,
            "published_after_close": bool(r["published_after_close"]), "is_late": r["is_late"],
            "n_versions": int(r["n_versions"]), "kap_url": r["url"], "consolidation": r["consolidation"],
            "revenue_q": q["revenue"], "revenue_ttm": rev_ttm, "revenue_growth_yoy": rev_yoy,
            "gross_margin_q": _div(q["gross_profit"], q["revenue"]),
            "ebitda_q": ebitda_q, "ebitda_margin_q": _div(ebitda_q, q["revenue"]),
            "ebitda_ttm": ebitda_ttm, "ebitda_margin_ttm": _div(ebitda_ttm, rev_ttm),
            "net_profit_q": q["net_profit_parent"], "net_profit_ttm": np_ttm,
            "net_profit_growth_yoy": np_yoy_growth,
            "net_margin_q": _div(q["net_profit_parent"], q["revenue"]),
            "net_debt": net_debt, "net_debt_to_ebitda_ttm": _div(net_debt, ebitda_ttm),
            "debt_to_equity": _div(debt, x.get("equity_total")),
            "roe_ttm": _div(np_ttm, eq_avg), "roa_ttm": _div(np_ttm, x.get("total_assets")),
            "current_ratio": _div(x.get("current_assets"), x.get("current_liabilities")),
            "quick_ratio": _div(None if x.get("current_assets") is None else x["current_assets"] - _nz(x.get("inventories")),
                                x.get("current_liabilities")),
            "ocf_ytd": x.get("ocf"), "capex_ytd": x.get("capex"),
            "fcf_ytd": None if x.get("ocf") is None else x["ocf"] + _nz(x.get("capex")),
            "cash_conversion_ytd": _div(x.get("ocf"), x.get("net_profit")),
            "event_day_price": price, "market_cap": mcap,
            "pe_ttm": _div(mcap, np_ttm) if np_ttm and np_ttm > 0 else None,
            "pb": _div(mcap, x.get("equity_parent")),
            "ev_ebitda_ttm": _div(None if mcap is None else mcap + net_debt + _nz(x.get("minority")), ebitda_ttm),
            "tms29_factor_k": k,
        }
        if stype != "INDUSTRIAL":
            for col in ("revenue_q", "revenue_ttm", "revenue_growth_yoy", "gross_margin_q", "ebitda_q",
                        "ebitda_margin_q", "ebitda_ttm", "ebitda_margin_ttm", "net_margin_q", "net_debt",
                        "net_debt_to_ebitda_ttm", "debt_to_equity", "current_ratio", "quick_ratio",
                        "ocf_ytd", "capex_ytd", "fcf_ytd", "cash_conversion_ytd", "ev_ebitda_ttm"):
                row[col] = None
        row.update(fin)
        row["warnings"] = ";".join(dict.fromkeys(flags))
        rows.append(row)
    df = pd.DataFrame(rows)
    if start or end:
        s = pd.Timestamp(start or "1900-01-01").date()
        e = pd.Timestamp(end or config.AS_OF).date()
        df = df[(df["event_day"].notna()) & (df["publish_ts"].dt.date >= s) & (df["publish_ts"].dt.date <= e)]
    df.attrs["meta"] = {"ticker": ticker.upper(), "status": "OK", "source": "KAP original XBRL (first publication)",
                        "as_of": str(min(pd.Timestamp(as_of or config.AS_OF), pd.Timestamp(config.AS_OF)).date())}
    return df.reset_index(drop=True)


RATIO_METRICS = {"ebitda_margin_q", "gross_margin_q", "net_margin_q", "net_debt_to_ebitda_ttm", "debt_to_equity",
                 "roe_ttm", "roa_ttm", "current_ratio", "quick_ratio", "revenue_growth_yoy", "pe_ttm", "pb",
                 "ev_ebitda_ttm", "loan_to_deposit", "ecl_to_loans", "technical_margin_q", "equity_to_assets"}
DEFAULT_CHANGE_METRICS = {
    "INDUSTRIAL": ["revenue_growth_yoy", "ebitda_margin_q", "net_margin_q", "net_debt_to_ebitda_ttm",
                   "roe_ttm", "current_ratio", "debt_to_equity"],
    "BANK": ["nii_growth_yoy", "loan_to_deposit", "ecl_to_loans", "roe_ttm", "equity_to_assets"],
    "INSURANCE": ["gwp_growth_yoy", "technical_margin_q", "roe_ttm", "equity_to_assets"],
}


def calculate_fundamental_change(ticker: str, start=None, end=None, metrics=None) -> pd.DataFrame:
    """Quarter-over-quarter and year-over-year changes of each metric (ratios: difference, levels: % change)."""
    full = get_fundamental_metrics(ticker)
    if full.empty:
        return full
    metrics = metrics or DEFAULT_CHANGE_METRICS[full["sector_type"].iloc[-1]]
    full = full.sort_values(["year", "term"]).reset_index(drop=True)
    out = full[["ticker", "sector_type", "period", "publish_ts", "event_day", "base_day"]].copy()
    key = {(y, t): i for i, (y, t) in enumerate(zip(full["year"], full["term"]))}
    for m in metrics:
        out[m] = full[m]
        qoq, yoy = [], []
        for y, t in zip(full["year"], full["term"]):
            prev_q = key.get((y, t - 1) if t > 1 else (y - 1, 4))
            prev_y = key.get((y - 1, t))
            cur = full.at[key[(y, t)], m]
            def chg(j):
                if j is None or cur is None or pd.isna(cur) or pd.isna(full.at[j, m]):
                    return None
                base = full.at[j, m]
                if m in RATIO_METRICS:
                    return cur - base
                return cur / base - 1 if base else None
            qoq.append(chg(prev_q))
            yoy.append(chg(prev_y))
        out[f"{m}_qoq_change"] = qoq
        out[f"{m}_yoy_change"] = yoy
    if start or end:
        s, e = pd.Timestamp(start or "1900-01-01"), pd.Timestamp(end or config.AS_OF)
        out = out[(out["publish_ts"] >= s) & (out["publish_ts"] < e + pd.Timedelta(days=1))]
    out.attrs["meta"] = {**full.attrs.get("meta", {}), "change_rule": "ratios: difference in ratio units; "
                         "levels: percentage change. QoQ vs previous fiscal quarter, YoY vs same quarter last year."}
    return out.reset_index(drop=True)


def post_disclosure_returns(ticker: str, start=None, end=None, horizons=(1, 5, 20), peers=None) -> pd.DataFrame:
    """Stock, XU100 and sector-peer returns from the last close before publication.

    r_h = close(event_day + h - 1) / close(base_day) - 1. If event_day + h - 1 is after AS_OF the
    horizon is INCOMPLETE (NaN) - no post-AS_OF price is ever used.
    """
    from .data import get_close_panel, get_index_history, load_universe

    cal = get_fundamental_metrics(ticker, start=start, end=end)
    if cal.empty:
        return cal
    uni = load_universe()
    if peers is None:
        grp = uni.loc[uni["ticker"] == ticker.upper(), "sector_group"]
        peers = [] if grp.empty else [t for t in uni.loc[uni["sector_group"] == grp.iloc[0], "ticker"] if t != ticker.upper()]
    px = get_stock_history(ticker, warmup=True)["close"]
    xu = get_index_history(warmup=True)["close"]
    peer_px = get_close_panel(peers, warmup=True) if peers else pd.DataFrame(index=px.index)
    idx = px.index
    rows = []
    for r in cal.itertuples():
        row = {"ticker": r.ticker, "period": r.period, "publish_ts": r.publish_ts, "event_day": r.event_day,
               "base_day": r.base_day, "peers": ",".join(peers)}
        b = pd.Timestamp(r.base_day)
        e0 = idx.get_indexer([pd.Timestamp(r.event_day)])[0]
        for h in horizons:
            j = e0 + h - 1
            if e0 < 0 or j >= len(idx):
                row[f"ret_{h}d"] = row[f"xu100_{h}d"] = row[f"peer_{h}d"] = None
                row[f"abn_vs_xu100_{h}d"] = row[f"abn_vs_peers_{h}d"] = None
                row[f"complete_{h}d"] = False
                continue
            d = idx[j]
            ret = px.loc[d] / px.loc[b] - 1
            xr = xu.loc[d] / xu.loc[b] - 1 if d in xu.index and b in xu.index else None
            pr = float((peer_px.loc[d] / peer_px.loc[b] - 1).median()) if peers and d in peer_px.index else None
            row.update({f"ret_{h}d": ret, f"xu100_{h}d": xr, f"peer_{h}d": pr,
                        f"abn_vs_xu100_{h}d": None if xr is None else ret - xr,
                        f"abn_vs_peers_{h}d": None if pr is None else ret - pr,
                        f"complete_{h}d": True, f"end_day_{h}d": d.date()})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["meta"] = {"ticker": ticker.upper(), "peers": peers,
                         "rule": "base = last close before publication; reports after 18:00 react next trading day",
                         "as_of": config.AS_OF}
    return out
