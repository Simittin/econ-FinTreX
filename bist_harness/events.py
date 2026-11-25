"""Technical reversal-event detection, forward returns and event statistics.

Timing rules (no look-ahead):
* An event on date t uses only bars <= t. Pivot-type events (RSI troughs/peaks)
  are dated on their CONFIRMATION day (pivot + k bars), not on the pivot itself.
* Forward return h = close[t+h] / close[t] - 1. If t+h is after the period end
  (`end`, at most AS_OF), the event is INCOMPLETE for h and excluded from that
  horizon's statistics; incomplete events are counted and listed separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import get_index_history, get_stock_history
from .indicators import calculate_indicators
from .sr import sr_touch_flags

EVENT_FAMILIES = {
    # name: expected direction (+1 = upward reversal/continuation, -1 = downward, 0 = neutral)
    "BB_LOWER_TOUCH": 1,
    "BB_UPPER_TOUCH": -1,
    "BB_MID_TEST_FROM_ABOVE": 1,
    "BB_MID_TEST_FROM_BELOW": -1,
    "RSI_TROUGH": 1,
    "RSI_PEAK": -1,
    "SUPERTREND_FLIP_UP": 1,
    "SUPERTREND_FLIP_DOWN": -1,
    "KAMA_CROSS_UP": 1,
    "KAMA_CROSS_DOWN": -1,
    "KAMA_SLOPE_TURN_UP": 1,
    "KAMA_SLOPE_TURN_DOWN": -1,
    "ICHI_BREAKOUT_UP": 1,
    "ICHI_BREAKDOWN": -1,
    "ICHI_REJECTION_FROM_BELOW": -1,
    "ICHI_REJECTION_FROM_ABOVE": 1,
    "ICHI_RETURN_INTO_CLOUD": 0,
    "SR_SUPPORT_TOUCH": 1,
    "SR_RESISTANCE_TOUCH": -1,
}

DEFAULT_EVENT_CONFIG = {
    "rsi_pivot_k": 3,            # bars on each side of an RSI pivot
    "rsi_trough_max": 40.0,      # RSI troughs must be below this
    "rsi_peak_min": 60.0,        # RSI peaks must be above this
    "rsi_low_window": 10,        # context: RSI at its N-day low  -> rsi_state LOCAL_LOW
    "volume_high_ratio": 1.5,    # context: volume / prior 20d average
    "kama_flat_band": 0.005,     # context: |KAMA 5d slope| below this -> FLAT
    "episode_gap": 5,            # a touch starts a new episode if none in previous N bars
    "success_horizon": 5,
}


def add_context(ind: pd.DataFrame, market: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """Causal market-state labels attached to every bar."""
    out = ind.copy()
    w = cfg["rsi_low_window"]
    rmin = out["rsi"].rolling(w, min_periods=w).min()
    rmax = out["rsi"].rolling(w, min_periods=w).max()
    out["rsi_state"] = np.where(out["rsi"] <= rmin, "LOCAL_LOW",
                                np.where(out["rsi"] >= rmax, "LOCAL_HIGH", "NEUTRAL"))
    out["volume_regime"] = np.where(out["volume_ratio"] >= cfg["volume_high_ratio"], "HIGH", "NORMAL")
    out["supertrend_state"] = out["supertrend_dir"].map({1.0: "BULLISH", -1.0: "BEARISH"})
    band = cfg["kama_flat_band"]
    out["kama_state"] = np.where(out["kama_slope_5"] > band, "RISING",
                                 np.where(out["kama_slope_5"] < -band, "FALLING", "FLAT"))
    if market is not None and len(market):
        reg = market_regimes(market, out.index)
        out["market_trend"], out["vol_regime"] = reg["market_trend"], reg["vol_regime"]
    return out


def market_regimes(market: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Causal XU100 regime of every date in `index` (doc sections 12-13: results by market regime):
    market_trend = XU100 close above / below its 50-day average; vol_regime = 20-day volatility above / below
    its own 250-day median. Only data up to each date is used. One definition for every research tool."""
    mc = market["close"].reindex(index).ffill()
    m_sma50 = market["close"].rolling(50, min_periods=50).mean().reindex(index).ffill()
    m_ret = market["close"].pct_change(fill_method=None)
    m_vol = (m_ret.rolling(20, min_periods=20).std() * np.sqrt(252))
    m_vol_med = m_vol.rolling(250, min_periods=60).median()
    out = pd.DataFrame(index=index)
    out["market_trend"] = np.where(mc > m_sma50, "XU100_UP", "XU100_DOWN")
    out.loc[m_sma50.isna(), "market_trend"] = None
    vol_ok = m_vol.reindex(index).ffill()
    med_ok = m_vol_med.reindex(index).ffill()
    out["vol_regime"] = np.where(vol_ok > med_ok, "HIGH_VOL", "LOW_VOL")
    out.loc[med_ok.isna(), "vol_regime"] = None
    return out


def _cross_up(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a > b) & (a.shift(1) <= b.shift(1))


def _cross_down(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a < b) & (a.shift(1) >= b.shift(1))


def _rsi_pivots(rsi: pd.Series, k: int):
    """Boolean series dated on the confirmation bar (pivot + k)."""
    win = 2 * k + 1
    centered_min = rsi.rolling(win, min_periods=win).min()
    centered_max = rsi.rolling(win, min_periods=win).max()
    pivot_val = rsi.shift(k)  # value of the bar k days ago (the pivot candidate)
    trough = (pivot_val == centered_min) & pivot_val.notna()
    peak = (pivot_val == centered_max) & pivot_val.notna()
    return trough, peak, pivot_val


def raw_event_flags(ctx: pd.DataFrame, cfg: dict) -> dict[str, pd.Series]:
    c, h, lo = ctx["close"], ctx["high"], ctx["low"]
    pc = c.shift(1)
    flags = {
        "BB_LOWER_TOUCH": lo <= ctx["bb_lower"],
        "BB_UPPER_TOUCH": h >= ctx["bb_upper"],
        "BB_MID_TEST_FROM_ABOVE": (lo <= ctx["bb_mid"]) & (pc > ctx["bb_mid"].shift(1)),
        "BB_MID_TEST_FROM_BELOW": (h >= ctx["bb_mid"]) & (pc < ctx["bb_mid"].shift(1)),
        "SUPERTREND_FLIP_UP": (ctx["supertrend_dir"] == 1) & (ctx["supertrend_dir"].shift(1) == -1),
        "SUPERTREND_FLIP_DOWN": (ctx["supertrend_dir"] == -1) & (ctx["supertrend_dir"].shift(1) == 1),
        "KAMA_CROSS_UP": _cross_up(c, ctx["kama"]),
        "KAMA_CROSS_DOWN": _cross_down(c, ctx["kama"]),
        "KAMA_SLOPE_TURN_UP": (ctx["kama_slope_5"] > 0) & (ctx["kama_slope_5"].shift(1) <= 0),
        "KAMA_SLOPE_TURN_DOWN": (ctx["kama_slope_5"] < 0) & (ctx["kama_slope_5"].shift(1) >= 0),
    }
    st, prev = ctx["ichi_state"], ctx["ichi_state"].shift(1)
    valid = st.notna() & prev.notna()
    flags["ICHI_BREAKOUT_UP"] = valid & (st == "ABOVE") & (prev != "ABOVE")
    flags["ICHI_BREAKDOWN"] = valid & (st == "BELOW") & (prev != "BELOW")
    flags["ICHI_RETURN_INTO_CLOUD"] = valid & (st == "INSIDE") & (prev != "INSIDE")
    flags["ICHI_REJECTION_FROM_BELOW"] = valid & (st == "BELOW") & (prev == "BELOW") & (h >= ctx["ichi_cloud_bottom"])
    flags["ICHI_REJECTION_FROM_ABOVE"] = valid & (st == "ABOVE") & (prev == "ABOVE") & (lo <= ctx["ichi_cloud_top"])
    trough, peak, pivot_val = _rsi_pivots(ctx["rsi"], cfg["rsi_pivot_k"])
    flags["RSI_TROUGH"] = trough & (pivot_val < cfg["rsi_trough_max"])
    flags["RSI_PEAK"] = peak & (pivot_val > cfg["rsi_peak_min"])
    flags["SR_SUPPORT_TOUCH"], flags["SR_RESISTANCE_TOUCH"] = sr_touch_flags(ctx, cfg.get("sr"))
    return {k: v.fillna(False).astype(bool) for k, v in flags.items()}


def forward_returns(close: pd.Series, horizons=config.FORWARD_HORIZONS) -> pd.DataFrame:
    """fwd_ret_h; NaN when t+h is beyond the last available bar (incomplete)."""
    return pd.DataFrame({f"fwd_ret_{h}d": close.shift(-h) / close - 1 for h in horizons})


CONTEXT_COLS = ["close", "rsi", "rsi_state", "volume_ratio", "volume_regime", "supertrend_state",
                "kama_state", "ichi_state", "bb_width", "atr_pct", "market_trend", "vol_regime"]


def detect_events(ind: pd.DataFrame, market: pd.DataFrame | None = None, event_config: dict | None = None,
                  start=None, end=None, families=None, horizons=config.FORWARD_HORIZONS) -> pd.DataFrame:
    """Event table for one indicator frame. Events are restricted to [start, end]."""
    cfg = {**DEFAULT_EVENT_CONFIG, **(event_config or {})}
    ctx = add_context(ind, market, cfg)
    flags = raw_event_flags(ctx, cfg)
    start = pd.Timestamp(start or config.ANALYSIS_START)
    end = pd.Timestamp(end or config.AS_OF)
    # forward windows close at `end` (team decision 2026-11-24): a study "up to end" never sees later prices
    fwd = forward_returns(ctx["close"].loc[:end], horizons).reindex(ctx.index)
    in_period = (ctx.index >= start) & (ctx.index <= end)
    rows = []
    for name in families or EVENT_FAMILIES:
        f = flags[name]
        recent = f.shift(1).rolling(cfg["episode_gap"], min_periods=1).max().fillna(0).astype(bool)
        new_episode = f & ~recent
        sel = f & in_period
        if not sel.any():
            continue
        part = ctx.loc[sel, [c for c in CONTEXT_COLS if c in ctx.columns]].copy()
        part.insert(0, "event", name)
        part.insert(1, "direction", EVENT_FAMILIES[name])
        part["new_episode"] = new_episode[sel].values
        part = part.join(fwd.loc[sel])
        rows.append(part)
    if not rows:
        return pd.DataFrame()
    ev = pd.concat(rows).sort_index()
    ev.index.name = "date"
    sh = cfg["success_horizon"]
    col = f"fwd_ret_{sh}d"
    if col in ev:
        d = ev["direction"].replace(0, 1)
        ev[f"complete_{sh}d"] = ev[col].notna()
        ev["success"] = np.where(ev[col].isna(), np.nan, (d * ev[col] > 0).astype(float))
        for h in horizons:
            ev[f"strength_{h}d"] = d * ev[f"fwd_ret_{h}d"]
    return ev


def summarize_events(ev: pd.DataFrame, horizons=config.FORWARD_HORIZONS, success_horizon: int = 5,
                     min_events: int = config.MIN_EVENTS_WARNING) -> dict:
    """Counts, success/failure and forward-return statistics for one event subset."""
    n = int(len(ev))
    col = f"fwd_ret_{success_horizon}d"
    complete = ev[ev[col].notna()] if n else ev
    succ = int((complete["success"] == 1).sum()) if n else 0
    fail = int((complete["success"] == 0).sum()) if n else 0
    out = {
        "n_events": n,
        "n_complete": int(len(complete)),
        "n_incomplete": n - int(len(complete)),
        "incomplete_dates": [d.strftime("%Y-%m-%d") for d in ev.index[ev[col].isna()]] if n else [],
        f"success_{success_horizon}d": succ,
        f"failure_{success_horizon}d": fail,
        f"success_rate_{success_horizon}d": round(succ / len(complete), 4) if len(complete) else None,
        "horizons": {},
        "warnings": [],
    }
    for h in horizons:
        r = ev[f"fwd_ret_{h}d"].dropna() if n else pd.Series(dtype=float)
        s = ev[f"strength_{h}d"].dropna() if n else pd.Series(dtype=float)
        out["horizons"][f"{h}d"] = {
            "n": int(len(r)),
            "mean_return": round(float(r.mean()), 5) if len(r) else None,
            "median_return": round(float(r.median()), 5) if len(r) else None,
            "mean_reversal_strength": round(float(s.mean()), 5) if len(s) else None,
            "median_reversal_strength": round(float(s.median()), 5) if len(s) else None,
        }
    if len(complete) < min_events:
        out["warnings"].append(f"SMALL_SAMPLE: only {len(complete)} complete events (< {min_events})")
    if out["n_incomplete"]:
        out["warnings"].append(f"INCOMPLETE_FORWARD_WINDOW: {out['n_incomplete']} event(s) near the period end "
                               f"excluded from {success_horizon}d statistics")
    return out


DEFAULT_CONDITIONS = {
    "ALL": None,
    "RSI_LOCAL_LOW": "rsi_state == 'LOCAL_LOW'",
    "VOLUME_HIGH": "volume_regime == 'HIGH'",
    "RSI_LOCAL_LOW & VOLUME_HIGH": "rsi_state == 'LOCAL_LOW' and volume_regime == 'HIGH'",
    "KAMA_FLAT": "kama_state == 'FLAT'",
    "SUPERTREND_BEARISH": "supertrend_state == 'BEARISH'",
    "BELOW_CLOUD": "ichi_state == 'BELOW'",
    "SUPERTREND_BEARISH & BELOW_CLOUD": "supertrend_state == 'BEARISH' and ichi_state == 'BELOW'",
    "XU100_UP": "market_trend == 'XU100_UP'",
    "XU100_DOWN": "market_trend == 'XU100_DOWN'",
    "HIGH_VOL": "vol_regime == 'HIGH_VOL'",
    "LOW_VOL": "vol_regime == 'LOW_VOL'",
}


BASIC_CONDITIONS = [k for k in DEFAULT_CONDITIONS if "&" not in k and k != "ALL"]


def condition_query(cond: str | None) -> str | None:
    """Condition NAME(S) -> pandas query. Only names from DEFAULT_CONDITIONS are accepted (combine with '&');
    free-text queries are rejected so that a model cannot pass arbitrary expressions."""
    if not cond or cond.strip().upper() == "ALL":
        return None
    key = cond.strip().upper()
    if key in DEFAULT_CONDITIONS:
        return DEFAULT_CONDITIONS[key]
    parts = [p.strip() for p in key.split("&")]
    bad = [p for p in parts if p not in BASIC_CONDITIONS]
    if bad:
        raise ValueError(f"unknown condition {bad}. Allowed: {BASIC_CONDITIONS} (combine with '&')")
    return " and ".join(DEFAULT_CONDITIONS[p] for p in parts)


def compare_conditions(ev: pd.DataFrame, conditions: dict | None = None, **kw) -> dict:
    """Summaries of the same event family under single and combined conditions."""
    out = {}
    for name, q in (conditions or DEFAULT_CONDITIONS).items():
        sub = ev if q is None else ev.query(q)
        out[name] = summarize_events(sub, **kw)
    return out


def detect_reversal_events(ticker: str, families=None, start=None, end=None,
                           event_config: dict | None = None, indicator_config: dict | None = None,
                           episodes_only: bool = False) -> pd.DataFrame:
    """Load data (with warm-up), compute indicators and return the event table."""
    df = get_stock_history(ticker, warmup=True)
    market = get_index_history(warmup=True)
    ind = calculate_indicators(df, indicator_config)
    ev = detect_events(ind, market, event_config, start=start, end=end, families=families)
    if len(ev):
        ev.insert(0, "ticker", df.attrs["meta"]["ticker"])
        if episodes_only:
            ev = ev[ev["new_episode"]]
    ev.attrs["meta"] = {**df.attrs["meta"], "period_start": str(pd.Timestamp(start or config.ANALYSIS_START).date()),
                        "period_end": str(pd.Timestamp(end or config.AS_OF).date())}
    return ev


def reversal_event_report(ticker: str, family: str, start=None, end=None, conditions: dict | None = None,
                          event_config: dict | None = None) -> dict:
    """Both counts (event days and distinct episodes); statistics are computed on episodes."""
    cfg = {**DEFAULT_EVENT_CONFIG, **(event_config or {})}
    ev = detect_reversal_events(ticker, families=[family], start=start, end=end, event_config=event_config)
    meta = ev.attrs.get("meta", {})
    episodes = ev[ev["new_episode"]] if len(ev) else ev
    return {
        "ticker": meta.get("ticker", ticker.upper()), "event": family,
        "period": [meta.get("period_start"), meta.get("period_end")],
        "n_event_days": int(len(ev)),
        "n_episodes": int(len(episodes)),
        "counting_rule": f"statistics use episodes: an event day starts a new episode if no same event "
                         f"occurred in the previous {cfg['episode_gap']} trading days",
        "success_rule": f"success = price moved in the expected direction after {cfg['success_horizon']} trading days",
        "conditions": compare_conditions(episodes, conditions) if len(episodes) else {},
        "episode_dates": [d.strftime("%Y-%m-%d") for d in episodes.index],
    }
