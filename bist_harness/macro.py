"""Macro context layer: USD/TRY, EUR/TRY, TCMB policy rate, TÜİK CPI, Fed target range.

fetch_macro_snapshot() downloads once (needs EVDS_API_KEY in .env) and freezes the data in
data/macro/; every other function works offline on that snapshot.

Point-in-time: each observation carries a `publish_date`; nothing published after AS_OF is returned.
* FX (TCMB indicative rate): published the same business day (~15:30).
* CPI month M: published by TÜİK on the 3rd of M+1 (next business day if the 3rd is a weekend;
  an approximation of the real release calendar, stated as a limitation).
* Policy rate / Fed target: dated by their effective date (the decision is announced earlier, so this
  is conservative).
"""
from __future__ import annotations

import io

import pandas as pd

from . import config

MACRO_DIR = config.DATA_DIR / "macro"
EVDS_URL = "https://evds3.tcmb.gov.tr/igmevdsms-dis/"
TCMB_REPO_URL = ("https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB+TR/Main+Menu/Temel+Faaliyetler/"
                 "Para+Politikasi/Merkez+Bankasi+Faiz+Oranlari/1+Hafta+Repo")
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
EVDS_SERIES = {"usdtry": "TP.DK.USD.A.YTL", "eurtry": "TP.DK.EUR.A.YTL", "cpi_index": "TP.GENENDEKS.T1"}
FX_SERIES = ("usdtry", "eurtry")          # the exchange rates of the macro layer (tool parameter fx)
SOURCES = {
    "usdtry": "TCMB/EVDS TP.DK.USD.A.YTL (indicative USD buying rate)",
    "eurtry": "TCMB/EVDS TP.DK.EUR.A.YTL (indicative EUR buying rate)",
    "cpi_index": "TÜİK via EVDS TP.GENENDEKS.T1 (CPI 2003=100)",
    "policy_rate": "TCMB one-week repo rate (effective dates), tcmb.gov.tr",
    "fed_upper": "Federal Reserve (FOMC) target range upper limit, FRED DFEDTARU",
    "fed_lower": "Federal Reserve (FOMC) target range lower limit, FRED DFEDTARL",
}


def _env_key(name: str = "EVDS_API_KEY") -> str:
    import os
    if os.environ.get(name):
        return os.environ[name].strip()
    env = config.ROOT / ".env"
    for line in env.read_text(encoding="utf-8-sig").splitlines() if env.exists() else []:
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError(f"{name} not found in environment or .env")


def _next_business_day(d: pd.Timestamp) -> pd.Timestamp:
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d


def fetch_macro_snapshot(start: str = config.WARMUP_START, end: str | None = None) -> dict:
    """Download all macro series once and write data/macro/*.parquet (network + EVDS key)."""
    import requests

    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    MACRO_DIR.mkdir(parents=True, exist_ok=True)
    key = _env_key()
    written = {}
    for name, code in EVDS_SERIES.items():
        # EVDS caps the rows per response, so ask one calendar year at a time.
        # CPI starts two years earlier so that year-over-year inflation exists from the first month.
        first_year = pd.Timestamp(start).year - (2 if name == "cpi_index" else 0)
        col = code.replace(".", "_")
        parts = []
        for year in range(first_year, pd.Timestamp(end).year + 1):
            ys = max(pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{first_year}-01-01"))
            ye = min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp(end))
            r = requests.get(f"{EVDS_URL}series={code}&startDate={ys:%d-%m-%Y}&endDate={ye:%d-%m-%Y}&type=json",
                             headers={"key": key}, timeout=120)
            r.raise_for_status()
            body = r.json()
            if body.get("totalCount", 0) > len(body["items"]):
                raise RuntimeError(f"EVDS truncated {code} {year}: {len(body['items'])}/{body['totalCount']}")
            parts.append(pd.DataFrame(body["items"]))
        df = pd.concat(parts)[["Tarih", col]].rename(columns={"Tarih": "date", col: "value"})
        if name == "cpi_index":
            df["date"] = pd.to_datetime(df["date"], format="%Y-%m")
            df["publish_date"] = [_next_business_day(d + pd.DateOffset(months=1) + pd.Timedelta(days=2))
                                  for d in df["date"]]
        else:
            df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
            df["publish_date"] = df["date"]
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"])
        df.to_parquet(MACRO_DIR / f"{name}.parquet", index=False)
        written[name] = len(df)
    html = requests.get(TCMB_REPO_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=120).text
    t = pd.read_html(io.StringIO(html))[0].iloc[1:, [0, 2]]
    t.columns = ["date", "value"]
    t["date"] = pd.to_datetime(t["date"], format="%d.%m.%Y")
    t["value"] = pd.to_numeric(t["value"], errors="coerce") / 100
    t["publish_date"] = t["date"]
    t.to_parquet(MACRO_DIR / "policy_rate.parquet", index=False)
    written["policy_rate"] = len(t)
    for name, fred in (("fed_upper", "DFEDTARU"), ("fed_lower", "DFEDTARL")):
        f = pd.read_csv(io.StringIO(requests.get(FRED_URL.format(fred), timeout=120).text))
        f.columns = ["date", "value"]
        f["date"] = pd.to_datetime(f["date"])
        f["value"] = pd.to_numeric(f["value"], errors="coerce") / 100
        f = f.dropna()
        f = f[f["value"].ne(f["value"].shift())]          # keep change points only
        f["publish_date"] = f["date"]
        f.to_parquet(MACRO_DIR / f"{name}.parquet", index=False)
        written[name] = len(f)
    return written


def load_series(name: str, as_of=None) -> pd.DataFrame:
    """One macro series with publish_date <= as_of (<= AS_OF)."""
    as_of = min(pd.Timestamp(as_of or config.AS_OF), pd.Timestamp(config.AS_OF))
    df = pd.read_parquet(MACRO_DIR / f"{name}.parquet")
    return df[df["publish_date"] <= as_of].sort_values("date").reset_index(drop=True)


def _step_value(df: pd.DataFrame, d: pd.Timestamp):
    past = df[df["date"] <= d]
    return None if past.empty else float(past["value"].iloc[-1])


def get_macro_context(start=None, end=None, as_of=None) -> dict:
    """FX, policy rates and inflation for [start, end] using only data published by as_of."""
    as_of = min(pd.Timestamp(as_of or config.AS_OF), pd.Timestamp(config.AS_OF))
    s = pd.Timestamp(start or config.ANALYSIS_START)
    e = min(pd.Timestamp(end or as_of), as_of)
    out = {"period": [str(s.date()), str(e.date())], "as_of": str(as_of.date()), "sources": SOURCES,
           "series": {}, "warnings": []}
    for fx in FX_SERIES:
        d = load_series(fx, as_of)
        d = d[(d["date"] >= s) & (d["date"] <= e)]
        if d.empty:
            out["warnings"].append(f"{fx}: no data in period")
            continue
        out["series"][fx] = {"start_date": str(d["date"].iloc[0].date()), "start": round(float(d["value"].iloc[0]), 4),
                             "end_date": str(d["date"].iloc[-1].date()), "end": round(float(d["value"].iloc[-1]), 4),
                             "change_pct": round(float(d["value"].iloc[-1] / d["value"].iloc[0] - 1), 5),
                             "n_obs": int(len(d))}
    cpi = load_series("cpi_index", as_of)
    cpi["mom"] = cpi["value"].pct_change(fill_method=None)
    cpi["yoy"] = cpi["value"].pct_change(12, fill_method=None)
    c = cpi[(cpi["date"] >= s - pd.DateOffset(months=1)) & (cpi["date"] <= e)]
    if not c.empty:
        last = c.iloc[-1]
        out["series"]["cpi"] = {
            "latest_month": last["date"].strftime("%Y-%m"), "latest_published": str(last["publish_date"].date()),
            "latest_yoy_inflation": round(float(last["yoy"]), 5), "latest_mom_inflation": round(float(last["mom"]), 5),
            "yoy_at_period_start": round(float(c["yoy"].iloc[0]), 5),
            "monthly": [{"month": r.date.strftime("%Y-%m"), "published": str(r.publish_date.date()),
                         "yoy": round(float(r.yoy), 5), "mom": round(float(r.mom), 5)} for r in c.itertuples()],
        }
    pr = load_series("policy_rate", as_of)
    out["series"]["policy_rate"] = {
        "at_period_start": _step_value(pr, s), "at_period_end": _step_value(pr, e),
        "changes_in_period": [{"effective": str(r.date.date()), "rate": r.value}
                              for r in pr[(pr["date"] >= s) & (pr["date"] <= e)].itertuples()],
    }
    fu, fl = load_series("fed_upper", as_of), load_series("fed_lower", as_of)
    out["series"]["fed_target_range"] = {
        "at_period_start": [_step_value(fl, s), _step_value(fu, s)],
        "at_period_end": [_step_value(fl, e), _step_value(fu, e)],
        "changes_in_period": [{"effective": str(r.date.date()), "upper": r.value}
                              for r in fu[(fu["date"] >= s) & (fu["date"] <= e)].itertuples()],
    }
    if "cpi" in out["series"]:
        out["series"]["real_policy_rate_ex_post"] = round(
            (1 + out["series"]["policy_rate"]["at_period_end"]) / (1 + out["series"]["cpi"]["latest_yoy_inflation"]) - 1, 5)
    out["warnings"].append("CPI publication dates follow the rule '3rd of next month' (approximation)")
    return out


def fx_stock_relationship(ticker: str, start=None, end=None, fx: str = "usdtry", freq: str = "W-FRI",
                          up_threshold: float = 0.0) -> dict:
    """Historical link between FX moves and a stock's returns (descriptive, not causal).

    * same_period: correlation / OLS beta of weekly stock return on weekly FX change.
    * next_period: does this week's FX change line up with NEXT week's stock return? (the tradable
      version of 'FX is rising, will the stock rise?')
    """
    from .data import get_stock_history
    from scipy import stats

    s = pd.Timestamp(start or config.ANALYSIS_START)
    e = min(pd.Timestamp(end or config.AS_OF), pd.Timestamp(config.AS_OF))
    px = get_stock_history(ticker, warmup=True)["close"]
    f = load_series(fx).set_index("date")["value"]
    df = pd.DataFrame({"stock": px, "fx": f}).dropna()
    df = df[(df.index >= s - pd.Timedelta(days=10)) & (df.index <= e)]
    w = df.resample(freq).last().pct_change(fill_method=None).dropna()
    w = w[w.index >= s]
    w["stock_next"] = w["stock"].shift(-1)
    out = {"ticker": ticker.upper(), "fx": fx, "frequency": freq, "period": [str(s.date()), str(e.date())],
           "n_periods": int(len(w)), "warnings": []}
    if len(w) < 20:
        out["warnings"].append(f"SMALL_SAMPLE: only {len(w)} periods")
    if len(w) < 3:      # a correlation needs at least 3 pairs (and 2 for the next-period version)
        out["status"] = "INSUFFICIENT_DATA"
        return out
    r, p = stats.pearsonr(w["fx"], w["stock"])
    slope = stats.linregress(w["fx"], w["stock"])
    out["same_period"] = {"correlation": round(float(r), 4), "p_value": round(float(p), 4),
                          "beta": round(float(slope.slope), 4), "r_squared": round(float(slope.rvalue ** 2), 4)}
    nx = w.dropna(subset=["stock_next"])
    r2, p2 = stats.pearsonr(nx["fx"], nx["stock_next"])
    up = nx[nx["fx"] > up_threshold]
    down = nx[nx["fx"] <= up_threshold]
    out["next_period"] = {
        "correlation": round(float(r2), 4), "p_value": round(float(p2), 4),
        "n_fx_up_periods": int(len(up)),
        "stock_next_up_share_when_fx_up": round(float((up["stock_next"] > 0).mean()), 4) if len(up) else None,
        "stock_next_mean_when_fx_up": round(float(up["stock_next"].mean()), 5) if len(up) else None,
        "stock_next_mean_when_fx_not_up": round(float(down["stock_next"].mean()), 5) if len(down) else None,
        "stock_unconditional_up_share": round(float((nx["stock_next"] > 0).mean()), 4),
    }
    out["interpretation_rule"] = ("correlation is descriptive; |r| < 0.2 or p >= 0.05 means no reliable "
                                  "relationship; this never implies a certain future move")
    return out
