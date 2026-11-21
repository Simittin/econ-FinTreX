"""Event-driven backtest with signal shifting, costs, benchmarks and risk metrics.

Timing: a signal formed with information up to the CLOSE of day t is executed at
the OPEN of day t+1 and held for `hold` bars (exit at the close of bar t+hold).
Trades whose exit would fall after AS_OF are INCOMPLETE and are excluded.
One open position per ticker at a time (signals during an open trade are ignored).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import get_index_history, get_stock_history


def build_trades(signals: pd.DataFrame, prices: dict[str, pd.DataFrame], hold: int) -> pd.DataFrame:
    """signals: columns [date, ticker]. Returns one row per trade (complete or not)."""
    rows = []
    for t, sig in signals.groupby("ticker"):
        px = prices[t]
        idx = px.index
        busy_until = None
        for d in sorted(sig["date"]):
            if d not in idx:
                continue
            i = idx.get_loc(d)
            if busy_until is not None and i <= busy_until:
                continue
            entry_i, exit_i = i + 1, i + hold
            if exit_i >= len(idx):
                rows.append({"ticker": t, "signal_date": d, "complete": False})
                continue
            busy_until = exit_i
            rows.append({
                "ticker": t, "signal_date": d, "complete": True,
                "entry_date": idx[entry_i], "entry_price": float(px["open"].iloc[entry_i]),
                "exit_date": idx[exit_i], "exit_price": float(px["close"].iloc[exit_i]),
            })
    tr = pd.DataFrame(rows)
    if len(tr) and "entry_price" in tr:
        tr["gross_return"] = tr["exit_price"] / tr["entry_price"] - 1
    return tr


def daily_strategy_returns(trades: pd.DataFrame, prices: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex,
                           cost_per_side: float) -> pd.Series:
    """Equal weight across open trades each day; 0 return when flat."""
    contrib = []
    for tr in trades[trades["complete"]].itertuples():
        px = prices[tr.ticker]
        seg = px.loc[tr.entry_date:tr.exit_date, "close"]
        r = seg.pct_change(fill_method=None)
        r.iloc[0] = seg.iloc[0] / tr.entry_price - 1          # first day: open -> close
        r.iloc[0] = (1 + r.iloc[0]) * (1 - cost_per_side) - 1   # entry cost
        r.iloc[-1] = (1 + r.iloc[-1]) * (1 - cost_per_side) - 1  # exit cost
        contrib.append(r.rename(f"{tr.ticker}_{tr.entry_date.date()}"))
    if not contrib:
        return pd.Series(0.0, index=calendar)
    m = pd.concat(contrib, axis=1).reindex(calendar)
    return m.mean(axis=1).fillna(0.0)


def calculate_performance(daily: pd.Series, rf_annual: float = 0.0) -> dict:
    eq = (1 + daily).cumprod()
    n = len(daily)
    cum = float(eq.iloc[-1] - 1) if n else 0.0
    ann = (1 + cum) ** (config.TRADING_DAYS_PER_YEAR / n) - 1 if n else 0.0
    vol = float(daily.std() * np.sqrt(config.TRADING_DAYS_PER_YEAR)) if n > 1 else 0.0
    rf_daily = (1 + rf_annual) ** (1 / config.TRADING_DAYS_PER_YEAR) - 1
    ex = daily - rf_daily
    sharpe = float(ex.mean() / daily.std() * np.sqrt(config.TRADING_DAYS_PER_YEAR)) if n > 1 and daily.std() > 0 else None
    dd = eq / eq.cummax() - 1
    return {"cumulative_return": round(cum, 5), "annualized_return": round(float(ann), 5),
            "annualized_volatility": round(vol, 5), "sharpe": round(sharpe, 3) if sharpe is not None else None,
            "max_drawdown": round(float(dd.min()), 5) if n else 0.0}


def run_backtest(signals: pd.DataFrame, hold: int, start=None, end=None, name: str = "strategy",
                 rf_annual: float = 0.0) -> dict:
    """Backtest signals ([date, ticker]) inside [start, end] (end <= AS_OF) for every cost scenario."""
    start = pd.Timestamp(start or config.ANALYSIS_START)
    end = min(pd.Timestamp(end or config.AS_OF), pd.Timestamp(config.AS_OF))
    sig = signals[(signals["date"] >= start) & (signals["date"] <= end)].copy()
    tickers = sorted(sig["ticker"].unique()) if len(sig) else sorted(signals["ticker"].unique())
    prices = {t: get_stock_history(t, start=start, end=end) for t in tickers}
    xu = get_index_history(start=start, end=end)
    calendar = xu.index
    trades = build_trades(sig, prices, hold) if len(sig) else pd.DataFrame(columns=["complete"])
    complete = trades[trades["complete"]] if len(trades) else trades
    out = {"strategy": name, "period": [str(start.date()), str(end.date())], "hold_days": hold,
           "execution": "signal at close t -> enter open t+1 -> exit close t+hold",
           "n_signals": int(len(sig)), "n_trades": int(len(complete)),
           "n_incomplete_trades": int(len(trades) - len(complete)),
           "scenarios": {}, "benchmarks": {}, "warnings": []}
    for scen, c in config.COST_SCENARIOS.items():
        per_side = c["commission"] + c["slippage"]
        daily = daily_strategy_returns(complete, prices, calendar, per_side) if len(complete) else pd.Series(0.0, index=calendar)
        perf = calculate_performance(daily, rf_annual)
        if len(complete):
            net = (1 + complete["gross_return"]) * (1 - per_side) ** 2 - 1
            perf.update({"win_rate": round(float((net > 0).mean()), 4),
                         "avg_trade_net_return": round(float(net.mean()), 5),
                         "median_trade_net_return": round(float(net.median()), 5)})
        perf["exposure"] = round(float((daily != 0).mean()), 4)
        out["scenarios"][scen] = perf
    xu_perf = calculate_performance(xu["close"].pct_change(fill_method=None).fillna(0.0), rf_annual)
    out["benchmarks"]["XU100_buy_and_hold"] = xu_perf
    bh = pd.concat([p["close"].pct_change(fill_method=None) for p in prices.values()], axis=1).mean(axis=1)
    out["benchmarks"]["tickers_equal_weight_buy_and_hold"] = calculate_performance(bh.reindex(calendar).fillna(0.0), rf_annual)
    base = out["scenarios"][config.BASE_COST]["cumulative_return"]
    out["benchmark_difference_vs_xu100_base_cost"] = round(base - xu_perf["cumulative_return"], 5)
    if len(complete) < config.MIN_EVENTS_WARNING:
        out["warnings"].append(f"FEW_TRADES: only {len(complete)} completed trades; results are not reliable")
    if out["n_incomplete_trades"]:
        out["warnings"].append(f"INCOMPLETE_TRADES: {out['n_incomplete_trades']} signal(s) too close to {end.date()} excluded")
    out["trades"] = trades
    return out


def split_periods(start, end, n_folds: int = 3) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive, non-overlapping walk-forward test windows."""
    dates = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), periods=n_folds + 1)
    return [(dates[i], dates[i + 1] - pd.Timedelta(days=1) if i < n_folds - 1 else dates[i + 1])
            for i in range(n_folds)]
