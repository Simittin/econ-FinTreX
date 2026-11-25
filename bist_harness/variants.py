"""Previewable strategy space, variants A-E (project document section 29).

Each variant keeps the technical signals of the previous one that ALSO pass one more evidence layer, so the
five variants differ only in the evidence they use and are compared with the same backtest metrics:

  A  Technical only           the event (+ optional condition) of the base spec
  B  + Sector relative        the sector backs the event direction and the stock has room to move:
                              up-events: sector 20-day median return > 0 and the stock at or below that median;
                              down-events: sector median < 0 and the stock at or above it
  C  + Fundamental            the latest quarter KNOWN on the signal day (KAP event day <= t):
                              up-events need IMPROVING, down-events NOT_IMPROVING (UNDETERMINED never passes)
  D  + Macro                  no hard-risk macro regime on the signal day: the USD/TRY 20-session change does
                              not exceed the 95th percentile of its changes over the previous ~1 year (data
                              before t, at least 120 observations) and no policy-rate hike in the last 30 days.
                              Hard-risk periods found 2024-2026: the Jan-Apr 2024 hikes, the March 2025 FX
                              shock and the April 2025 hike
  E  + News (risk veto)       no company-specific risk event in the KAP disclosures of the stock (its own
                              disclosures, not related-party mentions) published in the 5 sessions up to the close
                              of the signal day: litigation/regulation, operations disruption, response to rumours
                              (team decision 2026-11-25). A veto only, never a direction; no speech layer exists

Every filter uses only information available at the close of the signal day (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

VARIANTS = ["A", "B", "C", "D", "E"]
EVIDENCE_USED = {
    "A": "technical event and condition",
    "B": "A + sector median and the stock's lag vs it",
    "C": "B + latest disclosed quarter label (point-in-time)",
    "D": "C + macro regime (USD/TRY shock, policy-rate hikes)",
    "E": "D + no KAP risk event (litigation, disruption, rumour response) in the last 5 sessions",
}
NEWS_RISK_CATEGORIES = ("LITIGATION_REGULATION", "OPERATIONS_DISRUPTION", "RUMOR_RESPONSE")
NEWS_LOOKBACK_SESSIONS = 5
SECTOR_WINDOW = 20
FX_WINDOW = 20
FX_QUANTILE = 0.95
FX_MIN_HISTORY = 120
FX_LOOKBACK = 250            # ~1 year of sessions
HIKE_LOOKBACK_DAYS = 30


def _sector_state(ticker: str) -> pd.DataFrame | None:
    """Daily sector 20-day median return and the stock's lag vs it (closes <= t)."""
    from .data import get_close_panel, load_universe
    uni = load_universe()
    row = uni[uni["ticker"] == ticker]
    if row.empty:
        return None
    members = uni.loc[uni["sector_group"] == row["sector_group"].iloc[0], "ticker"].tolist()
    if len(members) < 2:
        return None
    panel = get_close_panel(members, warmup=True)
    r = panel / panel.shift(SECTOR_WINDOW) - 1
    med = r.median(axis=1)
    return pd.DataFrame({"sector_median": med, "lag": r[ticker] - med})


def _quarter_labels(ticker: str) -> pd.DataFrame:
    from .fundamentals import classify_quarter_improvement
    c = classify_quarter_improvement(ticker)
    if c.empty:
        return c
    c = c.dropna(subset=["event_day"]).copy()
    c["event_day"] = pd.to_datetime(c["event_day"])
    return c.sort_values("event_day")[["event_day", "period", "label"]]


def known_quarter_label(labels: pd.DataFrame, d) -> str | None:
    """Label of the latest quarter whose KAP event day is on or before `d` (known at the close of d)."""
    if labels is None or labels.empty:
        return None
    known = labels[labels["event_day"] <= pd.Timestamp(d)]
    return known["label"].iloc[-1] if len(known) else None


def macro_hard_risk(dates: pd.DatetimeIndex) -> pd.Series:
    """True on days with a USD/TRY shock or a recent policy-rate hike (data published by that day only)."""
    from .macro import load_series
    fx = load_series("usdtry").drop_duplicates("date", keep="last").set_index("publish_date")["value"].sort_index()
    chg = fx / fx.shift(FX_WINDOW) - 1
    # threshold from strictly earlier changes of the last year only: an expanding window is dominated by the
    # 2023 devaluation (threshold ~12%) and never fires afterwards; the 1-year window catches March 2025
    thr = chg.shift(1).rolling(FX_LOOKBACK, min_periods=FX_MIN_HISTORY).quantile(FX_QUANTILE)
    shock = (chg > thr).reindex(dates, method="ffill").fillna(False).astype(bool)
    pr = load_series("policy_rate").drop_duplicates("date", keep="last").set_index("date")["value"].sort_index()
    hikes = pr.index[pr.diff() > 0]
    recent = pd.Series([bool(((hikes <= d) & (hikes > d - pd.Timedelta(days=HIKE_LOOKBACK_DAYS))).any())
                        for d in dates], index=dates)
    return shock | recent


def news_risk_vetoes(sig: pd.DataFrame) -> list[dict]:
    """Signals vetoed by variant E: a risk-category KAP disclosure of the stock itself published after the close
    of the session NEWS_LOOKBACK_SESSIONS before the signal day and up to the close of the signal day (18:00),
    i.e. only news known when the signal is formed."""
    from .data import trading_calendar
    from .kap import MARKET_CLOSE
    from .news import load_news
    news = load_news()
    news = news[(news["relation"] == "primary") & news["category"].isin(NEWS_RISK_CATEGORIES)]
    cal = trading_calendar()
    close = pd.Timedelta(MARKET_CLOSE)
    out = []
    for d, t in zip(sig["date"], sig["ticker"]):
        d = pd.Timestamp(d)
        i = int(cal.searchsorted(d))
        lo = cal[max(0, i - NEWS_LOOKBACK_SESSIONS)] + close
        hit = news[(news["ticker"] == t) & (news["publish_ts"] > lo) & (news["publish_ts"] <= d + close)]
        if len(hit):
            h = hit.iloc[-1]
            out.append({"date": str(d.date()), "ticker": t, "kap_id": int(h["disclosure_index"]),
                        "published": h["publish_ts"].strftime("%Y-%m-%d %H:%M"), "category": h["category"],
                        "summary": str(h["summary"])[:80]})
    return out


def filter_signals(signals: pd.DataFrame, direction: int, variant: str) -> tuple[pd.DataFrame, list[dict]]:
    """Signals [date, ticker] kept by `variant`, and the funnel (signals left after each layer)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant '{variant}'. Allowed: {VARIANTS}")
    sig = signals.copy()
    funnel = [{"variant": "A", "signals": int(len(sig))}]
    if variant == "A" or sig.empty:
        return sig, funnel
    up = direction >= 0
    # B: sector relative
    keep = []
    cache = {}
    for d, t in zip(sig["date"], sig["ticker"]):
        if t not in cache:
            cache[t] = _sector_state(t)
        st = cache[t]
        if st is None or d not in st.index or st.loc[d].isna().any():
            keep.append(False)
            continue
        med, lag = st.at[d, "sector_median"], st.at[d, "lag"]
        keep.append(bool(med > 0 and lag <= 0) if up else bool(med < 0 and lag >= 0))
    sig = sig[np.array(keep, dtype=bool)] if len(sig) else sig
    funnel.append({"variant": "B", "signals": int(len(sig))})
    if variant == "B" or sig.empty:
        return sig, funnel
    # C: fundamentals known on the signal day
    keep, labels = [], {}
    want = "IMPROVING" if up else "NOT_IMPROVING"
    for d, t in zip(sig["date"], sig["ticker"]):
        if t not in labels:
            labels[t] = _quarter_labels(t)
        keep.append(known_quarter_label(labels[t], d) == want)
    sig = sig[np.array(keep, dtype=bool)] if len(sig) else sig
    funnel.append({"variant": "C", "signals": int(len(sig))})
    if variant == "C" or sig.empty:
        return sig, funnel
    # D: macro regime
    if len(sig):
        hard = macro_hard_risk(pd.DatetimeIndex(sorted(set(sig["date"]))))
        sig = sig[~sig["date"].map(hard).astype(bool).to_numpy()]
    funnel.append({"variant": "D", "signals": int(len(sig))})
    if variant == "D" or sig.empty:
        if variant == "E":
            funnel.append({"variant": "E", "signals": 0, "vetoed_by_news": []})
        return sig, funnel
    # E: KAP news risk veto
    vetoes = news_risk_vetoes(sig)
    vetoed = {(v["date"], v["ticker"]) for v in vetoes}
    sig = sig[[(str(pd.Timestamp(d).date()), t) not in vetoed for d, t in zip(sig["date"], sig["ticker"])]]
    funnel.append({"variant": "E", "signals": int(len(sig)), "vetoed_by_news": vetoes})
    return sig, funnel


def compare_variants(base: dict, start=None, end=None) -> dict:
    """Backtest variants A-E of a technical_event base spec with the same execution, costs and metrics."""
    from .backtest import run_backtest
    from .events import EVENT_FAMILIES
    from .strategies import _technical_signals, validate_spec

    spec = {**base, "type": "technical_event"}
    spec.pop("variant", None)
    validate_spec(spec)
    start = pd.Timestamp(start or config.ANALYSIS_START)
    end = min(pd.Timestamp(end or config.AS_OF), pd.Timestamp(config.AS_OF))
    direction = EVENT_FAMILIES[spec["event"]]
    signals = _technical_signals(spec, start, end)                       # generated once (expensive part)
    hold = spec.get("hold", 5)
    universe = [t.upper() for t in spec["tickers"]]
    _, funnel = filter_signals(signals, direction, "E")
    rows, warnings = [], []
    for v in VARIANTS:
        sig, _ = filter_signals(signals, direction, v)
        r = run_backtest(sig, hold, start, end, name=f"variant {v}", tickers=universe)
        b = r["scenarios"][config.BASE_COST]
        rows.append({"variant": v, "evidence_used": EVIDENCE_USED[v], "n_signals": r["n_signals"],
                     "n_trades": r["n_trades"], "cumulative_return": b["cumulative_return"], "sharpe": b["sharpe"],
                     "max_drawdown": b["max_drawdown"], "win_rate": b.get("win_rate"),
                     "vs_xu100": r["benchmark_difference_vs_xu100_base_cost"],
                     "vs_policy_rate": r["difference_vs_policy_rate_base_cost"], "real_return": b["real_return"]})
        if r["n_trades"] < config.MIN_EVENTS_WARNING:
            warnings.append(f"FEW_TRADES_VARIANT_{v}: only {r['n_trades']} completed trades; "
                            "a high return from so few trades is not reliable")
    best = max(rows, key=lambda x: (x["n_trades"] >= config.MIN_EVENTS_WARNING, x["cumulative_return"]))
    return {"spec": spec, "period": [str(start.date()), str(end.date())], "cost_scenario": config.BASE_COST,
            "hold_days": hold, "variants": rows, "funnel": funnel,
            "best_with_enough_trades": best["variant"] if best["n_trades"] >= config.MIN_EVENTS_WARNING else None,
            "notes": ["each variant adds one evidence layer to the previous one; all filters use only information "
                      "known at the signal day's close", "E vetoes signals after a KAP risk disclosure of the stock "
                      "in the last 5 sessions (veto only, no direction); no speech layer is connected"],
            "warnings": warnings}
