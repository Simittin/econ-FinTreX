"""The 15 MCP tools of the project document (section 22), as JSON-in / JSON-out functions.

Names match the document exactly; extra analyses are parameters of these tools (user decision
2026-11-23) instead of separate tools:
  * get_macro_context(ticker=...)        -> also the FX / stock-return relationship (question 5)
  * calculate_fundamental_change(...)    -> also improving-quarter labels and post-disclosure
                                            abnormal returns vs XU100 and peers (question 4)
  * run_backtest(type='sector_catchup')  -> also hit rate / gap-closed rate / false positives (question 1)

Every output is a plain dict (JSON-serialisable, compact enough for a small local LLM) with
"tool", "inputs" and "warnings". Dates after AS_OF are clamped and reported, never used.
"""
from __future__ import annotations

import math
from datetime import date, datetime

import numpy as np
import pandas as pd

from . import config

TOOL_NAMES = [
    "get_stock_history", "get_index_history", "calculate_indicators", "detect_reversal_events",
    "find_support_resistance", "rank_sector_relative_strength", "test_weekday_pattern",
    "get_fundamental_metrics", "calculate_fundamental_change", "get_macro_context", "get_news_events",
    "get_speech_features", "run_backtest", "check_data_quality", "build_evidence_bundle",
]


# ----------------------------------------------------------------------------- helpers
def to_json(x, nd: int = 5):
    """numpy/pandas -> plain python; NaN -> None; floats rounded; dates -> 'YYYY-MM-DD'."""
    if isinstance(x, dict):
        return {str(k): to_json(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [to_json(v, nd) for v in x]
    if isinstance(x, pd.DataFrame):   # compact table: column names once, then one list per row
        return {"columns": [str(c) for c in x.columns],
                "rows": [[to_json(v, nd) for v in r] for r in x.itertuples(index=False, name=None)]}
    if isinstance(x, pd.Series):
        return to_json(x.to_dict(), nd)
    if isinstance(x, (pd.Timestamp, datetime)):
        if pd.isna(x):
            return None
        return x.strftime("%Y-%m-%d %H:%M:%S") if (x.hour or x.minute or x.second) else x.strftime("%Y-%m-%d")
    if isinstance(x, date):
        return x.isoformat()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(x) or math.isinf(x) else round(float(x), nd)
    if x is pd.NaT:
        return None
    return x


def _dates(start, end, warnings: list, default_start=config.ANALYSIS_START):
    s = pd.Timestamp(start or default_start)
    e_req = pd.Timestamp(end or config.AS_OF)
    e = min(e_req, pd.Timestamp(config.AS_OF))
    if e_req > e:
        warnings.append(f"END_CLAMPED_TO_AS_OF: requested end {e_req.date()} > analysis date {config.AS_OF}")
    if s > e:
        raise ValueError(f"start {s.date()} is after end {e.date()}")
    return s, e


def _wrap(tool: str, inputs: dict, fn):
    """Run a tool body; errors become a structured error output instead of an exception."""
    warnings: list[str] = []
    try:
        body = fn(warnings)
    except Exception as ex:
        return {"tool": tool, "inputs": to_json(inputs), "error": f"{type(ex).__name__}: {ex}",
                "as_of": config.AS_OF, "warnings": warnings}
    body = to_json(body)
    body["warnings"] = warnings + list(body.pop("warnings", []) or [])
    return {"tool": tool, "inputs": to_json(inputs), "as_of": config.AS_OF, **body}


def _price_summary(df: pd.DataFrame, last_n: int) -> dict:
    c = df["close"]
    return {"first_date": df.index[0], "last_date": df.index[-1], "n_bars": len(df),
            "first_close": c.iloc[0], "last_close": c.iloc[-1], "period_return": c.iloc[-1] / c.iloc[0] - 1,
            "min_close": c.min(), "min_close_date": c.idxmin(), "max_close": c.max(), "max_close_date": c.idxmax(),
            "annualized_volatility": c.pct_change(fill_method=None).std() * np.sqrt(252),
            "last_bars": df.tail(last_n)[["open", "high", "low", "close", "volume"]].reset_index()}


# ----------------------------------------------------------------------------- market data
def get_stock_history(ticker: str, start: str | None = None, end: str | None = None, last_n: int = 5) -> dict:
    """Adjusted daily OHLCV summary of one BIST stock for [start, end] (end <= 2026-09-10)."""
    from .data import get_stock_history as _h

    def body(w):
        s, e = _dates(start, end, w)
        df = _h(ticker, s, e)
        if df.empty:
            raise ValueError(f"no price data for {ticker} in {s.date()}..{e.date()}")
        meta = df.attrs["meta"]
        for a in meta.get("corporate_action_adjustments", []):
            w.append(f"PRICE_ADJUSTED_FOR_CAPITAL_INCREASE: before {a['break_date']} divided by {a['factor']}")
        return {"ticker": meta["ticker"], "source": meta["source"], **_price_summary(df, last_n)}
    return _wrap("get_stock_history", {"ticker": ticker, "start": start, "end": end}, body)


def get_index_history(index: str = "XU100", start: str | None = None, end: str | None = None, last_n: int = 5) -> dict:
    """Benchmark index (default XU100) summary for [start, end]."""
    from .data import get_index_history as _i

    def body(w):
        s, e = _dates(start, end, w)
        df = _i(index if index.upper() != "XU100" else config.INDEX_SYMBOL, s, e)
        return {"index": index.upper(), **_price_summary(df, last_n)}
    return _wrap("get_index_history", {"index": index, "start": start, "end": end}, body)


# ----------------------------------------------------------------------------- technicals
def calculate_indicators(ticker: str, date: str | None = None, config_overrides: dict | None = None) -> dict:
    """Indicator values and states (trend, momentum, volatility, Supertrend, KAMA, Ichimoku) on a date."""
    from .data import get_index_history as _i, get_stock_history as _h
    from .events import DEFAULT_EVENT_CONFIG, add_context
    from .indicators import DEFAULT_CONFIG, calculate_indicators as _ci

    def body(w):
        _, d = _dates(config.WARMUP_START, date, w, config.WARMUP_START)
        ind = _ci(_h(ticker, warmup=True), config_overrides)
        ctx = add_context(ind, _i(warmup=True), DEFAULT_EVENT_CONFIG)
        ctx = ctx[ctx.index <= d]
        row = ctx.iloc[-1]
        if ctx.index[-1] != d:
            w.append(f"DATE_NOT_TRADING_DAY: used last bar {ctx.index[-1].date()}")
        keep = ["close", "sma_20", "sma_50", "sma_200", "ema_12", "ema_26", "rsi", "macd", "macd_signal", "macd_hist",
                "bb_lower", "bb_mid", "bb_upper", "bb_pctb", "bb_width", "atr", "atr_pct", "kama", "kama_slope_5",
                "supertrend", "ichi_tenkan", "ichi_kijun", "ichi_cloud_top", "ichi_cloud_bottom", "volume_ratio",
                "vol_20d"]
        states = ["rsi_state", "volume_regime", "supertrend_state", "kama_state", "ichi_state", "market_trend",
                  "vol_regime"]
        return {"ticker": ticker.upper(), "date": ctx.index[-1], "values": {k: row[k] for k in keep},
                "states": {k: row[k] for k in states},
                "price_vs": {"sma_50": "ABOVE" if row["close"] > row["sma_50"] else "BELOW",
                             "sma_200": "ABOVE" if row["close"] > row["sma_200"] else "BELOW",
                             "kama": "ABOVE" if row["close"] > row["kama"] else "BELOW"},
                "config": {**DEFAULT_CONFIG, **(config_overrides or {})}}
    return _wrap("calculate_indicators", {"ticker": ticker, "date": date}, body)


def _compact_conditions(cond: dict) -> dict:
    out = {}
    for name, s in cond.items():
        out[name] = {k: s.get(k) for k in ("n_events", "n_complete", "n_incomplete", "success_5d", "failure_5d",
                                           "success_rate_5d", "base_rate_5d", "edge_vs_base_5d",
                                           "binom_p_value_5d")}
        out[name]["mean_strength_5d"] = s["horizons"].get("5d", {}).get("mean_reversal_strength")
        out[name]["success_rate_10d"] = s["horizons"].get("10d", {}).get("success_rate")
        out[name]["success_rate_20d"] = s["horizons"].get("20d", {}).get("success_rate")
        if name == "ALL":
            out[name]["horizons"] = s["horizons"]
            out[name]["incomplete_dates"] = s["incomplete_dates"]
        if s["warnings"]:
            out[name]["warnings"] = s["warnings"]
    return out


def detect_reversal_events(ticker: str, event: str = "BB_LOWER_TOUCH", start: str | None = None,
                           end: str | None = None, conditions: list[str] | None = None) -> dict:
    """Count a technical event family (episodes and event days, with the list of episodes and their 5/10/20-day
    forward returns), its success/failure (5-day close vs event-day close) against the unconditional base rate
    with a binomial test, and the 1/3/5/10/20-day reversal strength, for all episodes and under single/combined
    conditions (RSI local low, RSI <= 30 / >= 70, high volume, Supertrend, Ichimoku, market regime)."""
    from .events import DEFAULT_CONDITIONS, EVENT_FAMILIES, condition_query, reversal_event_report

    def body(w):
        if event not in EVENT_FAMILIES:
            raise ValueError(f"unknown event '{event}'. Allowed: {sorted(EVENT_FAMILIES)}")
        s, e = _dates(start, end, w)
        conds = None
        if conditions:
            conds = {"ALL": None, **{c.strip().upper(): condition_query(c) for c in conditions}}
        rep = reversal_event_report(ticker, event, s, e, conds or DEFAULT_CONDITIONS)
        rep["conditions"] = _compact_conditions(rep["conditions"])
        rep["expected_direction"] = {1: "UP", -1: "DOWN", 0: "NONE"}[EVENT_FAMILIES[event]]
        return rep
    return _wrap("detect_reversal_events", {"ticker": ticker, "event": event, "start": start, "end": end}, body)


def find_support_resistance(ticker: str, date: str | None = None, tolerance: float = 0.015, top_n: int = 6) -> dict:
    """Support/resistance zones known on a date (confirmed pivots only) with touch count and strength."""
    from .data import get_stock_history as _h
    from .sr import find_support_resistance as _sr

    def body(w):
        _, d = _dates(config.WARMUP_START, date, w, config.WARMUP_START)
        df = _h(ticker, warmup=True)
        lv = _sr(df[df.index <= d], tolerance=tolerance)
        if lv.empty:
            w.append(f"NO_LEVELS: no zone with >= 2 confirmed pivots before {d.date()} (history too short "
                     "or price never revisited a pivot area)")
        last = df[df.index <= d]["close"].iloc[-1]
        return {"ticker": ticker.upper(), "date": df[df.index <= d].index[-1], "last_close": last,
                "levels": lv.head(top_n)}
    return _wrap("find_support_resistance", {"ticker": ticker, "date": date, "tolerance": tolerance}, body)


# ----------------------------------------------------------------------------- sector / calendar
def rank_sector_relative_strength(sector: str | None = None, tickers: list[str] | None = None,
                                  date: str | None = None, windows: list[int] | None = None) -> dict:
    """Peer returns, sector median, lag score (stock - sector median) and rank per window, as of a date.
    Give an explicit ticker list when the question names the peers; sector='ALL_SECTORS' scans the whole study
    universe, each stock against its own sector."""
    from .sector import rank_sector_relative_strength as _r

    def body(w):
        _, d = _dates(config.WARMUP_START, date, w, config.WARMUP_START)
        return _r(sector, tickers, d, tuple(windows or (5, 10, 20, 60)))
    return _wrap("rank_sector_relative_strength", {"sector": sector, "tickers": tickers, "date": date,
                                                   "windows": windows}, body)


def test_weekday_pattern(ticker: str, pattern: str, in_sample_start: str | None = None,
                         in_sample_end: str | None = None, out_sample_start: str | None = None,
                         out_sample_end: str | None = None, n_patterns_tested: int = 1) -> dict:
    """Weekday / multi-day pattern test: occurrences, conditional vs unconditional returns, binomial and
    t-test p-values, cost-adjusted mean, separately in-sample and out-of-sample, plus a stability verdict.
    by_regime: the same rates when XU100 is rising / falling and in high / low volatility, and whether the
    edge holds in every regime (stable_across_regimes).
    If only the out-of-sample start is given, the in-sample period ends the day before it."""
    from .patterns import test_weekday_pattern as _t

    def body(w):
        oos, is_end = None, in_sample_end
        if out_sample_start:
            os_, oe = _dates(out_sample_start, out_sample_end, w)
            oos = (os_, oe)
            if is_end is None:
                is_end = os_ - pd.Timedelta(days=1)
        s, e = _dates(in_sample_start, is_end, w)
        res = _t(ticker, pattern, (s, e), oos, n_patterns_tested)
        for p in res["periods"].values():
            p["weekday_table"] = [{k: r[k] for k in ("day", "n", "mean", "positive_share", "bonferroni_p")}
                                  for r in p.get("weekday_table", [])]
        return res
    return _wrap("test_weekday_pattern", {"ticker": ticker, "pattern": pattern, "in_sample": [in_sample_start, in_sample_end],
                                          "out_sample": [out_sample_start, out_sample_end]}, body)


# ----------------------------------------------------------------------------- fundamentals
_NOT_METRICS = {"ticker", "sector_type", "company_type", "period", "year", "term", "period_end", "publish_ts",
                "event_day", "base_day", "published_after_close", "is_late", "n_versions", "kap_url",
                "consolidation", "growth_basis", "warnings"}


def _check_metrics(metrics, df: pd.DataFrame) -> None:
    """Unknown metric names are an error listing what exists (never silently dropped)."""
    if not metrics:
        return
    available = [c for c in df.columns if c not in _NOT_METRICS]
    unknown = [m for m in metrics if m not in available]
    if unknown:
        raise ValueError(f"unknown metric(s) {unknown} for this company. Available: {available}")


def get_fundamental_metrics(ticker: str, start: str | None = None, end: str | None = None,
                            metrics: list[str] | None = None) -> dict:
    """Point-in-time quarterly metrics from ORIGINAL KAP filings published in [start, end], with the
    KAP publication time and the event day. Banks/insurers get sector-specific metrics."""
    from .fundamentals import DEFAULT_CHANGE_METRICS, get_fundamental_metrics as _g

    def body(w):
        s, e = _dates(start, end, w)
        df = _g(ticker, start=s, end=e)
        meta = df.attrs.get("meta", {})
        if df.empty:
            return {"ticker": ticker.upper(), "status": meta.get("status", "NO_DATA"),
                    "reason": meta.get("reason", f"no report published in {s.date()}..{e.date()}"), "quarters": []}
        stype = df["sector_type"].iloc[-1]
        _check_metrics(metrics, df)
        cols = metrics or (DEFAULT_CHANGE_METRICS[stype] + (["ebitda_ttm", "net_debt", "net_profit_q"]
                                                            if stype == "INDUSTRIAL" else ["net_profit_q"]))
        base = ["period", "period_end", "publish_ts", "event_day", "published_after_close", "growth_basis"]
        q = df[base + [c for c in cols if c in df.columns]]
        flags = [f"{r.period}: {r.warnings}" for r in df.itertuples() if r.warnings]
        return {"ticker": ticker.upper(), "status": "OK", "sector_type": stype,
                "company_type": df["company_type"].iloc[-1], "source": meta.get("source"),
                "units": "TL in the purchasing power of each report (TMS 29); ratios are unit-free",
                "quarters": q, "warnings": [f"DATA_NOTE {f}" for f in flags][:6]}
    return _wrap("get_fundamental_metrics", {"ticker": ticker, "start": start, "end": end, "metrics": metrics}, body)


def calculate_fundamental_change(ticker: str, start: str | None = None, end: str | None = None,
                                 metrics: list[str] | None = None, include_price_reaction: bool = True,
                                 horizons: list[int] | None = None) -> dict:
    """QoQ / YoY changes of quarterly metrics for reports published in [start, end]; IMPROVING /
    NOT_IMPROVING / UNDETERMINED label per quarter; post-disclosure 1/5/20-day returns and abnormal returns
    vs XU100 and the sector peer basket; comparison of improving vs other quarters (association only);
    fundamental_x_technical: the same reaction split by the Supertrend state before publication
    (e.g. IMPROVING&TECH_WEAK = improving quarter while the stock was technically weak)."""
    from .fundamentals import (IMPROVEMENT_RULES, calculate_fundamental_change as _c, fundamental_reaction_study,
                               get_fundamental_metrics as _g)

    def body(w):
        s, e = _dates(start, end, w)
        hz = tuple(horizons or (1, 5, 20))
        full = _g(ticker)
        if full.empty:
            return {"ticker": ticker.upper(), "status": "NO_DATA", "quarters": []}
        _check_metrics(metrics, full)
        # default: the two metrics of the improving-quarter rule (e.g. EBITDA margin and Net Debt/EBITDA)
        rule = IMPROVEMENT_RULES[full["sector_type"].iloc[-1]]
        mets = metrics or [rule["profit"][0], rule["risk"][0]]
        ch = _c(ticker, s, e, mets)
        if ch.empty:
            return {"ticker": ticker.upper(), "status": "NO_DATA", "quarters": []}
        out = {"ticker": ticker.upper(), "status": "OK", "change_rule": ch.attrs["meta"]["change_rule"],
               "changes": ch.drop(columns=["base_day", "event_day", "ticker", "sector_type"]),
               "growth_basis_note": "QUARTER = 3-month figures vs same quarter last year; YEAR_TO_DATE (Q4) = "
                                    "full year vs full year. Growth changes between different bases are left empty."}
        if include_price_reaction:
            st = fundamental_reaction_study(ticker, s, e, hz)
            q = st.pop("quarters")
            cols = ["period", "label", "reason", "event_day", "base_day", "technical_state"]
            for h in hz:
                cols += [f"ret_{h}d", f"abn_vs_xu100_{h}d", f"abn_vs_peers_{h}d", f"complete_{h}d"]
            cols.append(f"end_day_{max(hz)}d")
            out["company_type"] = st["company_type"]
            out["improvement_rule"] = st["rule"]
            out["peers"] = st["peers"]
            out["quarters"] = q[[c for c in cols if c in q.columns]]
            out["group_comparison"] = st["groups"]
            out["fundamental_x_technical"] = st["fundamental_x_technical"]
            out["counts"] = st["counts"]
            out["causality_note"] = st["causality_note"]
            out["warnings"] = st["warnings"]
        return out
    return _wrap("calculate_fundamental_change", {"ticker": ticker, "start": start, "end": end, "metrics": metrics,
                                                  "include_price_reaction": include_price_reaction}, body)


# ----------------------------------------------------------------------------- macro / context
def get_macro_context(start: str | None = None, end: str | None = None, ticker: str | None = None,
                      fx: str = "usdtry") -> dict:
    """USD/TRY, EUR/TRY, TCMB policy rate, TÜİK CPI and Fed target range for [start, end], using only
    data published by 2026-09-10. With `ticker`, also the historical FX-change vs stock-return relationship
    (same week and next week)."""
    from .macro import fx_stock_relationship, get_macro_context as _m

    def body(w):
        s, e = _dates(start, end, w)
        m = _m(s, e, as_of=e)          # only what was PUBLISHED by the period end (e.g. CPI)
        if "cpi" in m["series"]:
            m["series"]["cpi"]["monthly"] = m["series"]["cpi"]["monthly"][-6:]
        if ticker:
            m["fx_stock_relationship"] = fx_stock_relationship(ticker, s, e, fx)
        return m
    return _wrap("get_macro_context", {"start": start, "end": end, "ticker": ticker, "fx": fx}, body)


def get_news_events(ticker: str | None = None, topic: str | None = None, start: str | None = None,
                    end: str | None = None, categories: list[str] | None = None, include_routine: bool = False,
                    include_related: bool = False, limit: int = 15) -> dict:
    """Timestamped company event metadata from KAP disclosures (official, public) published in [start, end]:
    newest first, with an event category, the KAP id and counts per category. Context only: a disclosure is the
    company's own statement, not a verified fact and not a price direction. Macro news is not in this source."""
    from .news import query_news

    def body(w):
        s, e = _dates(start, end, w)
        res = query_news(ticker, topic, s, e, categories, include_routine, include_related, max(1, min(limit, 30)))
        res["status"] = "OK"
        if res["n_events"] == 0:
            w.append(f"NEWS_COVERAGE_SPARSE: no matching KAP disclosure in {s.date()}..{e.date()}")
        res["coverage_note"] = "company disclosures only; macro / geopolitical news are not covered (use get_macro_context)"
        return res
    return _wrap("get_news_events", {"ticker": ticker, "topic": topic, "start": start, "end": end,
                                     "categories": categories}, body)


def get_speech_features(source_id: str | None = None) -> dict:
    """Transcript-derived topics/claims/stance of instructor-approved videos (not connected yet)."""
    return _wrap("get_speech_features", {"source_id": source_id},
                 lambda w: {"status": "NOT_AVAILABLE", "features": [],
                            "warnings": ["SPEECH_NOT_AVAILABLE: no approved transcripts loaded"]})


# ----------------------------------------------------------------------------- verification
def run_backtest(strategy: dict, start: str | None = None, end: str | None = None,
                 walk_forward_folds: int = 3) -> dict:
    """Backtest a strategy spec with next-open execution, 4 cost scenarios and XU100 / buy-and-hold
    benchmarks. strategy.type: 'technical_event' | 'sector_catchup' | 'weekday' | 'fundamental_event'.
    For 'sector_catchup' the output also has the catch-up study (5/10/20-day hit rate, gap-closed rate,
    false positives)."""
    from .sector import laggard_catchup_study
    from .strategies import backtest_strategy

    def body(w):
        s, e = _dates(start, end, w)
        if isinstance(strategy, dict) and strategy.get("type") == "variants":
            from .strategies import validate_spec
            from .variants import compare_variants
            validate_spec(strategy)
            return compare_variants(strategy["base"], s, e)
        res = backtest_strategy(strategy, s, e, int(walk_forward_folds or 0))
        trades = res.pop("trades")
        res["position"] = "LONG"          # spot equities, no short selling: every strategy buys at the signal
        if strategy.get("type") == "technical_event":
            from .events import EVENT_FAMILIES
            if EVENT_FAMILIES.get(strategy.get("event")) == -1:
                # a downward event bought: winning trades are the ones where the signal FAILED (price rose)
                res["position_note"] = ("long-only backtest of a DOWNWARD event: the win rate is the share of "
                                        "signals after which the price ROSE, i.e. the signal failed; a low win "
                                        "rate and a negative return support the downward signal")
                w.append("LONG_ONLY_ON_DOWNWARD_EVENT: " + res["position_note"])
        done = trades[trades["complete"]] if len(trades) else trades
        res["trades_sample"] = (done[["ticker", "signal_date", "entry_date", "exit_date", "gross_return"]].tail(10)
                                if len(done) else [])
        if strategy.get("type") == "sector_catchup":
            # the study measures exactly the rule that was backtested: same settings (defaults from the strategy
            # definition), and the holding period is one of its horizons. Before, it always used the defaults:
            # a backtest without the strong-sector condition was judged by a study with it, and a 15-day hold by
            # the 10-day result.
            from .strategies import STRATEGY_TYPES
            spec = {**STRATEGY_TYPES["sector_catchup"]["optional"], **strategy}
            study = laggard_catchup_study(spec.get("sector"), spec.get("tickers"), spec["window"],
                                          spec["lag_threshold"], forward=tuple(sorted({5, 10, 20, int(spec["hold"])})),
                                          start=s, end=e, require_strong_sector=spec["require_strong_sector"],
                                          only_worst=spec["only_worst"], episode_gap=spec["episode_gap"])
            study.pop("events")
            res["catchup_study"] = study
        return res
    return _wrap("run_backtest", {"strategy": strategy, "start": start, "end": end,
                                  "walk_forward_folds": walk_forward_folds}, body)


def check_data_quality(tickers: list[str] | None = None, start: str | None = None, end: str | None = None,
                       needs_fundamentals: bool = False, needs_macro: bool = False,
                       bundle: dict | None = None) -> dict:
    """Data quality / risk gate: PASS, PASS_WITH_WARNINGS, INVESTIGATE, ANALYSIS_UNSAFE or HARD_BLOCK."""
    from .quality import check_data_quality as _q

    def body(w):
        s, e = _dates(start, end, w)
        return _q(bundle, tickers or [], s, e, needs_fundamentals=needs_fundamentals, needs_macro=needs_macro)
    return _wrap("check_data_quality", {"tickers": tickers, "start": start, "end": end,
                                        "needs_fundamentals": needs_fundamentals, "needs_macro": needs_macro}, body)


def build_evidence_bundle(analysis_id: str) -> dict:
    """Observed context (every tool call of the analysis) and the committed evidence set (E1, E2, ...)
    of an analysis logged by the harness. Inside a running analysis the harness answers with the live bundle."""
    from .harness.store import load_bundle

    return _wrap("build_evidence_bundle", {"analysis_id": analysis_id}, lambda w: load_bundle(analysis_id))


# ----------------------------------------------------------------------------- tool descriptions
def condition_names() -> list[str]:
    """Every condition a tool accepts: a basic condition name or two joined with ' & '."""
    from .events import BASIC_CONDITIONS, EXCLUSIVE_CONDITIONS
    return BASIC_CONDITIONS + [f"{a} & {b}" for i, a in enumerate(BASIC_CONDITIONS) for b in BASIC_CONDITIONS[i + 1:]
                               if not any({a, b} <= g for g in EXCLUSIVE_CONDITIONS)]


def metric_names(tickers=None) -> list[str]:
    """Metric columns available for these companies (union; banks and industrials differ)."""
    from .fundamentals import get_fundamental_metrics as _g
    out = set()
    for t in tickers or []:
        try:
            df = _g(t)
        except Exception:                                    # unknown stock: the gate handles it
            continue
        out |= {c for c in df.columns if c not in _NOT_METRICS}
    return sorted(out)


def param_choices(tickers=None) -> dict[str, list[str]]:
    """THE closed sets of tool parameters, generated from the code's constants and the data. One source for
    the tool descriptions, the model's output schema and the tests, so the three can never disagree.
    `tickers` (the selected universe) narrows company-dependent sets such as metric names."""
    from .events import EVENT_FAMILIES
    from .macro import FX_SERIES
    from .news import CATEGORIES
    from .sector import sector_names
    out = {"sector": sector_names(), "event": sorted(EVENT_FAMILIES), "conditions": condition_names(),
           "condition": condition_names(), "index": [config.INDEX_SYMBOL.removesuffix(".IS")],
           "fx": list(FX_SERIES), "categories": list(CATEGORIES)}
    metrics = metric_names(tickers)
    if metrics:
        out["metrics"] = metrics
    return out


def _pattern_grammar():
    from .patterns import pattern_schema
    return pattern_schema()


# Parameters whose valid values are a small language rather than a list: a JSON schema generated from the
# parser's own grammar (enforced by the model's constrained output, like the closed sets).
PARAM_GRAMMARS = {"pattern": _pattern_grammar}

# Parameters the harness (configurations C-E) does not give to the model at all. The tools keep them (MCP raw
# tools, configuration B, research use). Indicator definitions are fixed by the document's standard settings:
# the model changing them (observed: Bollinger window 2, Ichimoku with 10 values) means "wrong parameters" in
# the evaluation and opens data mining over settings.
HIDDEN_FROM_MODEL = {"config_overrides": "indicator settings are fixed (indicators.DEFAULT_CONFIG)"}

# Tools whose arguments the harness fills itself in configurations C-E: the model only calls them. The data
# quality of an analysis is that of ITS stocks, ITS period and the data ITS plan needs, all known to the harness
# (observed: the model checked AKBNK with an invented bundle on a THYAO question and got PASS; listing the 30
# stocks of a universe-wide question took the 7B model minutes).
HARNESS_FILLED = {"check_data_quality": "the harness checks this analysis: its stocks and period (select_universe) "
                                        "and the fundamental / macro data its plan needs"}

# Parameters that are deliberately NOT a closed set, with the reason. Every tool parameter must be either in
# param_choices or here (tests/test_schema.py): a new parameter forces this decision instead of being forgotten.
OPEN_PARAMS = {
    "ticker": "an unknown stock must reach the risk gate (ANALYSIS_UNSAFE), so it cannot be restricted",
    "tickers": "same as ticker",
    # dates: closed to the question's dates when it names any (AnalysisSession.tool_dates), free otherwise
    "start": "date", "end": "date", "date": "date",
    "in_sample_start": "date", "in_sample_end": "date", "out_sample_start": "date", "out_sample_end": "date",
    "metrics": "closed per company once a universe is selected (param_choices(tickers)); open before that",
    "windows": "trading-day lengths (integers)", "horizons": "trading-day lengths (integers)",
    "last_n": "integer", "top_n": "integer", "tolerance": "number", "n_patterns_tested": "integer",
    "walk_forward_folds": "integer", "include_price_reaction": "boolean", "needs_fundamentals": "boolean",
    "needs_macro": "boolean", "bundle": "object built from the selected universe",
    "strategy": "a JSON schema per strategy type (harness.agent.strategy_schema)",
    "analysis_id": "an id created by the harness",
    "topic": "free text matched in the KAP disclosures (news.query_news)",
    "include_routine": "boolean", "include_related": "boolean", "limit": "integer (at most 30)",
    "source_id": "speech sources: closed once the speech layer is connected",
}


# ----------------------------------------------------------------------------- what each output means
# Declared next to the tools: which fields of a tool's output are its RESULTS (offered first to the model as
# evidence), how many preview lines it gets, and which keys are settings or echoes rather than results.
# A new analysis tool must declare its result fields here; tests/test_visibility.py checks on real outputs
# that every declared result field present in an output is offered to the model.
# Lines of PATHS per tool (answering tools first) and keys that are never useful evidence. The whole PATHS block
# is also capped: a small model with an 8k context loses the function-call format when the prompt overflows
# (observed with qwen2.5:7b at ~6.6k tokens of PATHS).
PREVIEW_LINES = {"run_backtest": 30, "rank_sector_relative_strength": 16, "detect_reversal_events": 20,
              "test_weekday_pattern": 24, "calculate_fundamental_change": 30, "get_fundamental_metrics": 18,
              "calculate_indicators": 10, "get_macro_context": 10, "find_support_resistance": 8,
              "get_stock_history": 4, "get_index_history": 4, "get_news_events": 16}
NOISE_KEYS = {"money", "execution", "spec", "trades_sample", "members", "sources", "config", "weekday_table",
              "incomplete_dates", "episode_dates", "counting_rule", "success_rule", "rule", "notes", "change_rule",
              "causality_note", "units", "source", "interpretation_rule", "multiple_testing_note", "last_bars",
              "cost_assumptions_per_side", "improvement_rule", "growth_basis_note", "growth_basis", "peers_list"}
# Text the model must READ but cannot commit as evidence: every warning (also nested, e.g. a condition with few
# events) and the notes that qualify a result (keys ending in '_note': multiple testing, causality). They are
# listed under their call in PATHS and again when the explanation is written (observed: the warnings were at the
# end of a long output and cut, so 'olay sayısı az' and the out-of-sample sample size never reached the model).
NOTE_SUFFIX = "_note"


def note_texts(output: dict) -> list[tuple[str, str]]:
    """(where, text) of every warning (at any depth) and result note of a tool output, in full."""
    found: list[tuple[str, str]] = []

    def walk(x, p):
        if isinstance(x, dict):
            for k, v in x.items():
                where = f"{p}.{k}" if p else str(k)
                if k == "warnings" and isinstance(v, list):
                    found.extend((p, str(w)) for w in v)
                elif k.endswith(NOTE_SUFFIX) and isinstance(v, str):
                    found.append((p, f"{k}: {v}"))
                else:
                    walk(v, where)
        elif isinstance(x, list):
            for v in x:
                walk(v, p)
    walk(output, "")
    return found


def output_notes(output: dict, limit: int = 8, chars: int = 320) -> list[str]:
    """Warnings (at any depth, with where they come from) and result notes of a tool output; a warning code that
    repeats is listed once with its count ('OUTLIER_DOMINATES x5: ...')."""
    found = note_texts(output)
    # group by the warning code ('SMALL_SAMPLE: only 5 ...'), keeping WHERE each one comes from: two conditions
    # with few events are two facts the explanation needs (observed: grouped to one line, the second was lost)
    groups: dict[str, list[str]] = {}
    for where, text in dict.fromkeys(found):
        code, _, detail = text.partition(":")
        groups.setdefault(code.strip(), []).append(f"{where}: {detail.strip()}" if where else detail.strip())
    out = []
    for code, items in groups.items():
        if not any(items):
            out.append(code[:chars])
            continue
        shown = "; ".join(items[:3]) + ("; ..." if len(items) > 3 else "")
        out.append((f"{code}: {shown}" if len(items) == 1 else f"{code} x{len(items)}: {shown}")[:chars])
    return out[:limit]


# Envelope keys of every tool output (tools._wrap), not results.
ENVELOPE_KEYS = {"tool", "inputs", "as_of", "warnings"}

# The fields that carry each tool's RESULT, shown first in PATHS (tool-level knowledge, not tied to a question).
# Without this, shallow but secondary fields crowd out the answer (observed: the catch-up hit rate of a
# sector_catchup backtest was never shown, the model committed the XU100 difference instead).
RESULT_FIELDS = {
    "run_backtest": [r"^catchup_study\.horizons\.\w+\.(hit_rate_outperformed_peers|gap_closed_rate|n_complete|"
                     r"false_positive_rate|mean_relative_return)$", r"^variants\[.*\]\.(n_trades|cumulative_return|win_rate|vs_xu100)$", r"^best_with_enough_trades",
                     r"^n_trades$", r"^scenarios\.base\.(cumulative_return|win_rate|sharpe|max_drawdown|"
                     r"excess_vs_policy_rate|real_return)$", r"^benchmark_difference_vs_xu100_base_cost$",
                     r"^difference_vs_policy_rate_base_cost$", r"^walk_forward\.folds_beating"],
    "rank_sector_relative_strength": [r"most_lagging$", r"most_lagging_in_strong_sector$", r"sector_median_return$",
                                      r"sector_strong$", r"strong_sectors$",
                                      r"\.(lag_vs_sector_median|is_laggard|return|sector)$", r"xu100_return$"],
    # doc sections 8 and 13: event count, bounce/failure count, reversal strength over 1/3/5/10 days, single vs
    # combined conditions, events whose forward window is not complete yet
    "detect_reversal_events": [r"^n_episodes$", r"^n_event_days$", r"^conditions\.ALL\.(success_rate_5d|success_5d|"
                               r"failure_5d|n_complete|n_incomplete|mean_strength_5d)$", r"^expected_direction$",
                               # a subset is reported with its count AND its successes (observed: only the count
                               # was offered and the model wrote it as the number of successes)
                               r"^conditions\.[^.]+\.(success_rate_5d|n_complete|success_5d|success_rate_10d|"
                               r"success_rate_20d)$",
                               # the base rate is shown by the harness itself (decision_context), correctly
                               # named; offered to the model it was written as 'baz maliyet' (base cost) 3 times
                               # in a row. One path per value (horizons.<h>.success_rate duplicated
                               # success_rate_<h>d: the same number committed twice).
                               r"^conditions\.ALL\.binom_p_value_5d$",
                               r"^conditions\.ALL\.horizons\.\w+\.mean_reversal_strength$"],
    # in-sample and out-of-sample are two results: as one field, the out-of-sample count and rate were crowded
    # out by the in-sample regime breakdown ('does it persist?' could not be answered)
    "test_weekday_pattern": [r"^verdict$", r"^periods\.in_sample\.(p_outcome_given_condition|p_outcome_unconditional|"
                             r"binomial_p_value|n_condition|cond_mean_hold_return|cond_median_hold_return|"
                             r"uncond_mean_hold_return|uncond_median_hold_return)$",
                             r"^periods\.out_of_sample\.(p_outcome_given_condition|p_outcome_unconditional|"
                             r"binomial_p_value|n_condition|cond_mean_hold_return|cond_median_hold_return|"
                             r"uncond_mean_hold_return|uncond_median_hold_return)$", r"net_mean_after_costs\.base$",
                             r"^significance_level_used$",
                             r"^periods\.\w+\.by_regime\.(stable_across_regimes|\w+\.(edge|p_outcome_given_condition|"
                             r"n_condition))$"],
    "calculate_fundamental_change": [r"^company_type$", r"^counts\.", r"^quarters\[.*\]\.label$",
                                     r"^changes\[.*\]\.(?!publish_ts)\w+$",
                                     r"^group_comparison\.\w+\.abn_vs_(xu100|peers)_\d+d\.mean$",
                                     r"^quarters\[.*\]\.abn_vs_(xu100|peers)_\d+d$",
                                     r"^fundamental_x_technical\.[^.]+\.abn_vs_xu100_\d+d\.mean$",
                                     r"^quarters\[.*\]\.event_day$",       # incomplete horizons: a warning
                                     r"^quarters\[.*\]\.technical_state$"],
    "get_fundamental_metrics": [r"^company_type$", r"^quarters\["],
    "calculate_indicators": [r"^states\.", r"^price_vs\.", r"^values\.(rsi|close|kama|supertrend|bb_lower|bb_upper)$"],
    # the same-week and the next-week FX relationship are two results (observed for sample question 5: the
    # same-week correlation -0.49, p=0.0002, was hidden and only the next-week 0.18, p=0.20, shown)
    "get_macro_context": [r"change_pct$", r"fx_stock_relationship\.same_period\.(correlation|p_value)$",
                          r"fx_stock_relationship\.next_period\.(correlation|p_value)$", r"latest_yoy_inflation$",
                          r"policy_rate\.at_period_end$", r"fed_target_range\.at_period_end", r"real_policy_rate"],
    "find_support_resistance": [r"^levels\[[^\]]+\]\.(type|touch_count|strength|distance_pct)$", r"^last_close$"],
    "get_news_events": [r"^n_events$", r"^counts_by_category\.", r"^events\[.*\]\.(category|summary|title)$"],
    "get_stock_history": [r"^period_return$", r"^last_close$", r"^(first|last)_date$"],
    "get_index_history": [r"^period_return$", r"^last_close$"],
}


def _describe() -> None:
    """Append the allowed values to the tool descriptions the model sees, generated from the code's own
    constants so that the descriptions can never drift from what the tools accept."""
    from .events import BASIC_CONDITIONS, EVENT_FAMILIES
    from .patterns import PRESETS
    from .sector import build_sector_peer_groups
    from .strategies import STRATEGY_TYPES
    from .news import CATEGORIES as NEWS_CATEGORIES

    ch = param_choices()
    dates = f"Dates are YYYY-MM-DD; nothing after {config.AS_OF} is used (later dates are clamped and reported)."
    sectors = f"sector: a group {sorted(build_sector_peer_groups())}, a sector label (e.g. 'Banking', 'Çimento') " \
              "or a member ticker; or give `tickers` explicitly."
    events = f"event: one of {sorted(EVENT_FAMILIES)}."
    conds = f"conditions: names from {BASIC_CONDITIONS}, combined with '&' (e.g. 'RSI_LOCAL_LOW & VOLUME_HIGH')."
    patterns = ("pattern: weekday form 'MON-,TUE-,WED- => THU+,FRI+' (all condition days before all outcome days, "
                "same week), up/down sequence 'DDD => UU', or a preset " + str(sorted(PRESETS)) + ".")
    specs = "; ".join(f"{k}: required {v['required']}, optional {v['optional']}" for k, v in STRATEGY_TYPES.items())
    extra = {
        "get_stock_history": dates,
        "get_index_history": dates + f" index: {ch['index']} (only benchmark in the snapshot).",
        "calculate_indicators": dates,
        "detect_reversal_events": f"{events} {conds} Default: all standard conditions. {dates}",
        "find_support_resistance": dates,
        "rank_sector_relative_strength": f"{sectors} windows: trading-day lengths, default [5, 10, 20, 60]. {dates}",
        "test_weekday_pattern": f"{patterns} n_patterns_tested: how many patterns you tried (Bonferroni). {dates}",
        "get_fundamental_metrics": "metrics: optional column names; an unknown name returns the available list. "
                                   + dates,
        "calculate_fundamental_change": "metrics: optional; default = the two metrics of the company's "
                                        "improving-quarter rule. " + dates,
        "get_macro_context": f"ticker: optional, adds the FX-vs-stock relationship; fx: one of {ch['fx']}. " + dates,
        "run_backtest": f"strategy = {{'type': ..., ...}}; {specs}. For technical_event: {events} condition: one "
                        f"name or names joined with '&' from {BASIC_CONDITIONS}; variant 'A'..'E' adds evidence "
                        "layers (B sector, C fundamentals, D macro, E news). {'type': 'variants', 'base': "
                        "{technical_event fields}} compares A-E with the same metrics. weekday uses the weekday "
                        "pattern form. walk_forward_folds: same rule on N consecutive periods (0 = off). " + dates,
        "check_data_quality": "Run it on every analysis bundle before concluding. " + dates,
        "get_news_events": f"categories: optional subset of {NEWS_CATEGORIES}; topic: a category name or a word "
                           "searched in title/summary (Turkish characters optional); include_routine adds "
                           "administrative notices; include_related adds disclosures where the stock is only a "
                           "related party; limit: at most 30 events shown (counts cover all). " + dates,
    }
    for name, text in extra.items():
        fn = globals()[name]
        fn.__doc__ = (fn.__doc__ or "").rstrip() + "\n" + text


_describe()

REGISTRY = {name: globals()[name] for name in TOOL_NAMES}
