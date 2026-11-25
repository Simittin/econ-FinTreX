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
from .events import EVENT_FAMILIES, condition_query, detect_reversal_events
from .patterns import _parse
from .sector import catchup_events, resolve_group
from .variants import VARIANTS, filter_signals


def _technical_signals(spec, start, end) -> pd.DataFrame:
    if spec["event"] not in EVENT_FAMILIES:
        raise ValueError(f"unknown event '{spec['event']}'. Allowed: {sorted(EVENT_FAMILIES)}")
    query = condition_query(spec.get("condition"))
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


def _fundamental_signals(spec, start, end) -> pd.DataFrame:
    """Signals on the KAP event day of every quarter with the spec's label (fundamentals.classify_quarter_improvement:
    the label of a quarter uses only reports published by its own disclosure)."""
    from .fundamentals import classify_quarter_improvement
    label, rows = spec.get("label", "IMPROVING"), []
    s, e = pd.Timestamp(start or config.ANALYSIS_START), pd.Timestamp(end or config.AS_OF)
    for t in spec["tickers"]:
        q = classify_quarter_improvement(str(t).upper())
        if len(q):
            q = q[(q["label"] == label) & (pd.to_datetime(q["event_day"]) >= s) & (pd.to_datetime(q["event_day"]) <= e)]
            rows += [{"date": pd.Timestamp(d), "ticker": str(t).upper()} for d in q["event_day"]]
    return pd.DataFrame(rows, columns=["date", "ticker"])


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


STRATEGY_TYPES = {
    "technical_event": {"required": ["tickers", "event"], "optional": {"condition": None, "hold": 5,
                                                                         "episodes_only": True, "variant": "A"}},
    "variants": {"required": ["base"], "optional": {}},
    "sector_catchup": {"required": ["sector | tickers"], "optional": {"window": 20, "lag_threshold": -0.05,
                                                                       "hold": 10, "require_strong_sector": True,
                                                                       "only_worst": True, "episode_gap": 10}},
    "weekday": {"required": ["ticker", "pattern"], "optional": {}},
    # doc sections 14 and 18: the fundamental rule backtested like every other rule. Signal = the KAP event day
    # of every quarter with this label (published by 18:00: that day, else the next session), entry at the next
    # open, so only information public at the signal is used.
    "fundamental_event": {"required": ["tickers"], "optional": {"label": "IMPROVING", "hold": 20}},
}


def positive_days(name: str, values) -> list[int]:
    """Day counts (windows, holding periods, horizons) are positive integers. A negative one shifts the series
    the other way, i.e. reads FUTURE prices (observed: a sector_catchup backtest with window=-5 ran and traded);
    zero divides by nothing (observed: hold=0 crashed with IndexError)."""
    vals = list(values) if isinstance(values, (list, tuple)) else [values]
    bad = [v for v in vals if isinstance(v, bool) or not isinstance(v, int) or v < 1]
    if bad or not vals:
        raise ValueError(f"{name} must be positive whole numbers of trading days, got {values!r}")
    return vals


def validate_spec(spec: dict) -> None:
    """Raise ValueError (with the allowed values) unless `spec` is a valid strategy definition. Cheap: no data."""
    if not isinstance(spec, dict):
        raise ValueError("strategy must be an object like {'type': 'technical_event', ...}")
    kind = spec.get("type")
    if kind not in STRATEGY_TYPES:
        raise ValueError(f"Unknown strategy type '{kind}'. Allowed: {sorted(STRATEGY_TYPES)}")
    missing = [f for f in STRATEGY_TYPES[kind]["required"]
               if not any(spec.get(k) for k in f.split(" | "))]
    if missing:
        raise ValueError(f"strategy '{kind}' needs {missing}; optional (default): {STRATEGY_TYPES[kind]['optional']}")
    if kind == "technical_event":
        if spec["event"] not in EVENT_FAMILIES:
            raise ValueError(f"unknown event '{spec['event']}'. Allowed: {sorted(EVENT_FAMILIES)}")
        condition_query(spec.get("condition"))
        if spec.get("variant", "A") not in VARIANTS:
            raise ValueError(f"unknown variant '{spec.get('variant')}'. Allowed: {VARIANTS} (doc section 29)")
    elif kind == "variants":
        base = spec["base"]
        if not isinstance(base, dict):
            raise ValueError("variants needs base = a technical_event spec, e.g. {'tickers': ['ASELS'], "
                             "'event': 'BB_LOWER_TOUCH', 'condition': 'RSI_LOCAL_LOW', 'hold': 5}")
        validate_spec({**{k: v for k, v in base.items() if k != "variant"}, "type": "technical_event"})
    elif kind == "sector_catchup":
        resolve_group(spec.get("sector"), spec.get("tickers"))
    elif kind == "fundamental_event":
        from .fundamentals import QUARTER_LABELS
        if not isinstance(spec["tickers"], (list, tuple)):
            raise ValueError("fundamental_event needs tickers = a list such as ['TUPRS']")
        if spec.get("label", "IMPROVING") not in QUARTER_LABELS[:2]:
            raise ValueError(f"label must be one of {list(QUARTER_LABELS[:2])}")
    else:
        if _parse(spec["pattern"])[0] != "weekday":
            raise ValueError("weekday strategy needs a weekday-anchored pattern, e.g. 'MON-,TUE- => THU+'")
    for k, default in STRATEGY_TYPES[kind]["optional"].items():
        if k in spec and isinstance(default, int) and not isinstance(default, bool):
            positive_days(f"strategy.{k}", spec[k])            # hold, window, episode_gap
    if kind == "sector_catchup" and "lag_threshold" in spec and not (
            isinstance(spec["lag_threshold"], (int, float)) and spec["lag_threshold"] < 0):
        raise ValueError(f"lag_threshold is a lag below the sector median, a negative fraction such as -0.05; got "
                         f"{spec['lag_threshold']!r}")
    unknown = set(spec) - {"type", "name", *STRATEGY_TYPES[kind]["optional"],
                           *[k for f in STRATEGY_TYPES[kind]["required"] for k in f.split(" | ")]}
    if unknown:
        raise ValueError(f"unknown field(s) {sorted(unknown)} for '{kind}'; required "
                         f"{STRATEGY_TYPES[kind]['required']}, optional {STRATEGY_TYPES[kind]['optional']}")


def strategy_signals(spec: dict, start, end) -> tuple[pd.DataFrame, int, list[str]]:
    """(signals [date, ticker], holding days, strategy universe). Signals at t use data <= t only."""
    validate_spec(spec)
    kind = spec["type"]
    if kind == "variants":
        raise ValueError("'variants' compares A-E; run it through run_backtest (variants.compare_variants)")
    if kind == "technical_event":
        sig = _technical_signals(spec, start, end)
        v = spec.get("variant", "A")
        if v != "A":
            sig, _ = filter_signals(sig, EVENT_FAMILIES[spec["event"]], v)
        return sig, spec.get("hold", 5), [t.upper() for t in spec["tickers"]]
    if kind == "sector_catchup":
        return _catchup_signals(spec, start, end), spec.get("hold", 10), \
            resolve_group(spec.get("sector"), spec.get("tickers"))[1]
    if kind == "fundamental_event":
        return _fundamental_signals(spec, start, end), spec.get("hold", 20), [t.upper() for t in spec["tickers"]]
    sig, hold = _weekday_signals(spec, start, end)
    return sig, hold, [spec["ticker"].upper()]


MIN_FOLD_SESSIONS = 20      # a walk-forward fold shorter than ~one month says nothing


def _clamp(start, end):
    return pd.Timestamp(start or config.ANALYSIS_START), min(pd.Timestamp(end or config.AS_OF), pd.Timestamp(config.AS_OF))


def backtest_strategy(spec: dict, start=None, end=None, folds: int = 0) -> dict:
    """Full-period backtest; with folds > 1 also the walk-forward table, from the SAME signals
    (generating signals is the expensive part, so it is done once)."""
    start, end = _clamp(start, end)
    sig, hold, universe = strategy_signals(spec, start, end)
    res = run_backtest(sig, hold, start, end, name=spec.get("name", spec["type"]), tickers=universe)
    res["spec"] = spec
    if folds and folds > 1:
        res["walk_forward"] = _walk_forward(sig, hold, universe, start, end, folds)
    return res


def walk_forward(spec: dict, start=None, end=None, folds: int = 3) -> dict:
    """The SAME fixed rule on consecutive, non-overlapping periods (doc section 18).

    No parameter is fitted on any period, so every fold is out-of-sample for the rule; what this measures
    is stability: a rule that beats the benchmarks in one period only is not a reliable rule.
    """
    start, end = _clamp(start, end)
    sig, hold, universe = strategy_signals(spec, start, end)      # causal: same signals as fold-by-fold
    return _walk_forward(sig, hold, universe, start, end, folds)


def _walk_forward(sig, hold, universe, start, end, folds) -> dict:
    from .backtest import backtest_calendar, split_periods
    n_sessions = len(backtest_calendar(start, end))
    if n_sessions < folds * MIN_FOLD_SESSIONS:
        return {"status": "SKIPPED", "folds": [],
                "reason": f"{n_sessions} sessions in the period; {folds} folds need at least "
                          f"{folds * MIN_FOLD_SESSIONS} ({MIN_FOLD_SESSIONS} per fold)", "warnings": []}
    rows = []
    for fs, fe in split_periods(start, end, folds):
        r = run_backtest(sig, hold, fs, fe, tickers=universe)
        b = r["scenarios"][config.BASE_COST]
        rows.append({"start": str(fs.date()), "end": str(fe.date()), "n_trades": r["n_trades"],
                     "cumulative_return": b["cumulative_return"], "sharpe": b["sharpe"],
                     "win_rate": b.get("win_rate"), "vs_xu100": r["benchmark_difference_vs_xu100_base_cost"],
                     "vs_policy_rate": r["difference_vs_policy_rate_base_cost"]})
    out = {"folds": rows, "cost_scenario": config.BASE_COST,
           "folds_beating_xu100": sum(r["vs_xu100"] > 0 for r in rows),
           "folds_beating_policy_rate": sum(r["vs_policy_rate"] > 0 for r in rows),
           "rule": "same fixed rule on consecutive non-overlapping periods; no fitting, so each fold is out-of-sample",
           "warnings": []}
    thin = [r["start"] for r in rows if r["n_trades"] < config.MIN_EVENTS_WARNING]
    if thin:
        out["warnings"].append(f"WALK_FORWARD_THIN_FOLDS: fewer than {config.MIN_EVENTS_WARNING} trades in folds "
                               f"starting {thin}")
    return out
