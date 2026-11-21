"""Strategy specs (JSON-like dicts) -> signals [date, ticker] -> run_backtest.

Supported spec types:
  {"type": "technical_event", "tickers": ["ASELS"], "event": "BB_LOWER_TOUCH",
   "condition": "RSI_LOCAL_LOW & VOLUME_HIGH", "hold": 5}
  {"type": "sector_catchup", "sector": "Retail" | "tickers": [...], "window": 20,
   "lag_threshold": -0.05, "hold": 10}
  {"type": "weekday", "ticker": "THYAO", "pattern": "MON-,TUE-,WED- => THU+,FRI+"}
"""
from __future__ import annotations

import pandas as pd

from . import config
from .backtest import run_backtest
from .data import get_close_panel, get_index_history, get_stock_history
from .events import DEFAULT_CONDITIONS, detect_reversal_events
from .patterns import _parse
from .sector import catchup_events, resolve_group


def _technical_signals(spec, start, end) -> pd.DataFrame:
    cond = spec.get("condition")
    query = DEFAULT_CONDITIONS.get(cond, cond) if cond else None
    frames = []
    for t in spec["tickers"]:
        ev = detect_reversal_events(t, families=[spec["event"]], start=start, end=end)
        if not len(ev):
            continue
        if spec.get("episodes_only", True):
            ev = ev[ev["new_episode"]]
        if query:
            ev = ev.query(query)
        frames.append(pd.DataFrame({"date": ev.index, "ticker": ev["ticker"].values}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "ticker"])


def _catchup_signals(spec, start, end) -> pd.DataFrame:
    _, members = resolve_group(spec.get("sector"), spec.get("tickers"))
    panel = get_close_panel(members, warmup=True).dropna(how="all")
    xu = get_index_history(warmup=True)["close"]
    ev = catchup_events(panel, xu, spec.get("window", 20), spec.get("lag_threshold", -0.05),
                        forward=(spec.get("hold", 10),), require_strong_sector=spec.get("require_strong_sector", True),
                        only_worst=spec.get("only_worst", True), episode_gap=spec.get("episode_gap", 10),
                        start=start, end=end)
    return ev[["date", "ticker"]] if len(ev) else pd.DataFrame(columns=["date", "ticker"])


def _weekday_signals(spec, start, end) -> tuple[pd.DataFrame, int]:
    kind, cond, outc, _ = _parse(spec["pattern"])
    if kind != "weekday":
        raise ValueError("weekday strategy needs a weekday-anchored pattern")
    df = get_stock_history(spec["ticker"], start=start, end=end)
    ret = df["close"].pct_change(fill_method=None)
    first_out, last_out = min(d for d, _ in outc), max(d for d, _ in outc)
    signal_day = first_out - 1
    rows = []
    iso = ret.index.isocalendar()
    for _, wk in ret.groupby([iso.year.values, iso.week.values]):
        by_day = dict(zip(wk.index.day_of_week, wk.values))
        dates = dict(zip(wk.index.day_of_week, wk.index))
        if not all(d in by_day for d, _ in cond) or signal_day not in dates:
            continue
        if all((by_day[d] > 0) if s > 0 else (by_day[d] < 0) for d, s in cond):
            rows.append({"date": dates[signal_day], "ticker": df.attrs["meta"]["ticker"]})
    return pd.DataFrame(rows, columns=["date", "ticker"]), last_out - first_out + 1


def backtest_strategy(spec: dict, start=None, end=None) -> dict:
    start = pd.Timestamp(start or config.ANALYSIS_START)
    end = min(pd.Timestamp(end or config.AS_OF), pd.Timestamp(config.AS_OF))
    kind = spec["type"]
    if kind == "technical_event":
        sig, hold = _technical_signals(spec, start, end), spec.get("hold", 5)
    elif kind == "sector_catchup":
        sig, hold = _catchup_signals(spec, start, end), spec.get("hold", 10)
    elif kind == "weekday":
        sig, hold = _weekday_signals(spec, start, end)
    else:
        raise ValueError(f"Unknown strategy type '{kind}'")
    res = run_backtest(sig, hold, start, end, name=spec.get("name", kind))
    res["spec"] = spec
    return res
