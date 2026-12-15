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
    # negative (bearish) divergence: price makes an equal or higher high while RSI makes a lower high;
    # positive (bullish): price an equal or lower low while RSI a higher low (divergence_candidates)
    "RSI_BEARISH_DIVERGENCE": -1,
    "RSI_BULLISH_DIVERGENCE": 1,
}
DIVERGENCE_FAMILIES = {"RSI_BEARISH_DIVERGENCE": "HIGH", "RSI_BULLISH_DIVERGENCE": "LOW"}

# How questions name each event family (Turkish and English, case-insensitive regular expressions). One table for
# every family: the harness reads from it which events a question asks about (session.question_events), so that
# the analysis is the analysis of the event the question names. A term may name several families (an indicator
# without a direction names all of its families).
_DIV = r"\w*\s+(rsi\s+)?(uyumsuzlu|divergen)"
EVENT_TERMS = {
    "BB_LOWER_TOUCH": r"alt bollinger|lower bollinger|bollinger alt",
    "BB_UPPER_TOUCH": r"üst bollinger|upper bollinger|bollinger üst",
    "BB_MID_TEST_FROM_ABOVE": r"orta bollinger|middle bollinger|bollinger orta|bollinger mid",
    "BB_MID_TEST_FROM_BELOW": r"orta bollinger|middle bollinger|bollinger orta|bollinger mid",
    "RSI_TROUGH": r"rsi\s*(\(\d+\))?\s*(dib|dip)|rsi trough|aşırı satım\w*\s+(bölgesinden\s+)?dön|oversold\w*\s+rev",
    "RSI_PEAK": r"rsi\s*(\(\d+\))?\s*tepe|rsi peak|aşırı alım\w*\s+(bölgesinde\s+)?(tepe|dön)|overbought\w*\s+rev",
    "SUPERTREND_FLIP_UP": r"supertrend\w*\s+(yukarı|yükseliş\w*\s+dön|up|bullish\s+flip)",
    "SUPERTREND_FLIP_DOWN": r"supertrend\w*\s+(aşağı|düşüş\w*\s+dön|down|bearish\s+flip)",
    "KAMA_CROSS_UP": r"kama", "KAMA_CROSS_DOWN": r"kama", "KAMA_SLOPE_TURN_UP": r"kama",
    "KAMA_SLOPE_TURN_DOWN": r"kama",
    "ICHI_BREAKOUT_UP": r"bulut\w*\s+(yukarı|üstüne)\s+kır|cloud breakout",
    "ICHI_BREAKDOWN": r"bulut\w*\s+(aşağı|altına)\s+kır|cloud breakdown",
    "ICHI_REJECTION_FROM_BELOW": r"bulut\w*\s+.*(red|reddedil)|cloud rejection",
    "ICHI_REJECTION_FROM_ABOVE": r"bulut\w*\s+.*(red|reddedil)|cloud rejection",
    "ICHI_RETURN_INTO_CLOUD": r"bulut\w*\s+(içine|girdi|dön)|into the cloud",
    "SR_SUPPORT_TOUCH": r"destek seviye|desteğe|destek bölge|support level|support zone|touch\w* support",
    "SR_RESISTANCE_TOUCH": r"direnç seviye|dirence|direnç bölge|resistance level|resistance zone|touch\w* resistance",
    "RSI_BEARISH_DIVERGENCE": r"(negatif|negative|bearish|ayı)" + _DIV,
    "RSI_BULLISH_DIVERGENCE": r"(pozitif|positive|bullish|boğa)" + _DIV,
}
# a divergence named without a direction names both
UNDIRECTED_TERMS = {r"uyumsuzlu|divergen": set(DIVERGENCE_FAMILIES)}

DEFAULT_EVENT_CONFIG = {
    "rsi_pivot_k": 3,            # bars on each side of an RSI pivot
    "rsi_trough_max": 40.0,      # RSI troughs must be below this
    "rsi_peak_min": 60.0,        # RSI peaks must be above this
    "rsi_low_window": 10,        # context: RSI at its N-day low  -> rsi_state LOCAL_LOW
    "volume_high_ratio": 1.5,    # context: volume / prior 20d average
    "kama_flat_band": 0.005,     # context: |KAMA 5d slope| below this -> FLAT
    "episode_gap": 5,            # a touch starts a new episode if none in previous N bars
    "success_horizon": 5,
    # RSI divergence: price and RSI pivots with the same window, consecutive price pivots compared
    "div_pivot_k": 5,            # bars on each side of a price pivot and of the RSI pivot matched to it
    "div_price_tol": 0.02,       # 'equal or higher high': second high >= first high * (1 - tol) (lows mirrored)
    "div_rsi_min_diff": 3.0,     # 'lower RSI high': second RSI peak <= first - this many points (lows mirrored)
    "div_max_gap": 60,           # the two pivots at most this many trading days apart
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


def divergence_candidates(ctx: pd.DataFrame, cfg: dict, kind: str) -> pd.DataFrame:
    """RSI divergence candidates, one row per pair of consecutive price pivots (kind 'HIGH' bearish, 'LOW'
    bullish). A price pivot at bar p (high[p] the max of high[p-k .. p+k]) is known only at p+k, so the signal is
    dated on the CONFIRMATION bar of the second pivot (no look-ahead). The RSI value of a pivot is the RSI
    extreme within the same window around it (RSI pivot with the same window as price).
    Bearish: high2 >= high1 * (1 - tol) and rsi2 <= rsi1 - min_diff. Bullish: low2 <= low1 * (1 + tol) and
    rsi2 >= rsi1 + min_diff."""
    k, tol, dmin, gap = cfg["div_pivot_k"], cfg["div_price_tol"], cfg["div_rsi_min_diff"], cfg["div_max_gap"]
    win = 2 * k + 1
    price = ctx["high"] if kind == "HIGH" else ctx["low"]
    roll = price.rolling(win, center=True, min_periods=win)
    is_pivot = price == (roll.max() if kind == "HIGH" else roll.min())
    rsi_ext = ctx["rsi"].rolling(win, center=True, min_periods=win)
    rsi_ext = rsi_ext.max() if kind == "HIGH" else rsi_ext.min()
    idx = list(np.flatnonzero(is_pivot.fillna(False).to_numpy()))
    rows = []
    for a, b in zip(idx, idx[1:]):
        if b - a > gap or b + k >= len(ctx):
            continue
        p1, p2, r1, r2 = price.iloc[a], price.iloc[b], rsi_ext.iloc[a], rsi_ext.iloc[b]
        if kind == "HIGH":
            hit = p2 >= p1 * (1 - tol) and r2 <= r1 - dmin
        else:
            hit = p2 <= p1 * (1 + tol) and r2 >= r1 + dmin
        if hit:
            rows.append({"pivot1_date": ctx.index[a], "pivot1_price": p1, "pivot1_rsi": r1,
                         "pivot2_date": ctx.index[b], "pivot2_price": p2, "pivot2_rsi": r2,
                         "signal_date": ctx.index[b + k]})
    return pd.DataFrame(rows, columns=["pivot1_date", "pivot1_price", "pivot1_rsi", "pivot2_date", "pivot2_price",
                                       "pivot2_rsi", "signal_date"])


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
    for name, kind in DIVERGENCE_FAMILIES.items():
        cand = divergence_candidates(ctx, cfg, kind)
        flags[name] = pd.Series(ctx.index.isin(cand["signal_date"]), index=ctx.index)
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


def base_rates(close: pd.Series, direction: int, start, end, horizons=config.FORWARD_HORIZONS) -> dict:
    """Unconditional rate per horizon: the share of ALL trading days in [start, end] after which the price moved in
    the event's direction h days later (forward windows close at `end`, like the events). A success rate means
    something only against this rate: in a rising market most days are followed by a rise."""
    d = direction or 1
    end = pd.Timestamp(end)
    c = close.loc[:end]
    out = {}
    for h in horizons:
        f = (c.shift(-h) / c - 1).loc[pd.Timestamp(start):end].dropna()
        out[h] = round(float((d * f > 0).mean()), 4) if len(f) else None
    return out


def _binom_p(k: int, n: int, p: float | None) -> float | None:
    """Two-sided exact binomial test of k successes in n against the base rate p."""
    if not n or p is None or not 0 < p < 1:
        return None
    from scipy.stats import binomtest
    return round(float(binomtest(k, n, p).pvalue), 4)


def summarize_events(ev: pd.DataFrame, horizons=config.FORWARD_HORIZONS, success_horizon: int = 5,
                     min_events: int = config.MIN_EVENTS_WARNING, base: dict | None = None) -> dict:
    """Counts, success/failure and forward-return statistics for one event subset. Success at horizon h = the
    close h trading days after the event moved in the expected direction against the event-day close; with
    `base` (base_rates) each horizon also gets the unconditional rate, the edge over it and a binomial p-value."""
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
        k = int((s > 0).sum())
        rate = round(k / len(s), 4) if len(s) else None
        b = (base or {}).get(h)
        out["horizons"][f"{h}d"] = {
            "n": int(len(r)),
            "n_success": k,
            "success_rate": rate,
            "base_rate": b,
            "edge_vs_base": round(rate - b, 4) if rate is not None and b is not None else None,
            "binom_p_value": _binom_p(k, len(s), b),
            "mean_return": round(float(r.mean()), 5) if len(r) else None,
            "median_return": round(float(r.median()), 5) if len(r) else None,
            "mean_reversal_strength": round(float(s.mean()), 5) if len(s) else None,
            "median_reversal_strength": round(float(s.median()), 5) if len(s) else None,
        }
    sh = out["horizons"].get(f"{success_horizon}d", {})
    out[f"base_rate_{success_horizon}d"] = sh.get("base_rate")
    out[f"edge_vs_base_{success_horizon}d"] = sh.get("edge_vs_base")
    out[f"binom_p_value_{success_horizon}d"] = sh.get("binom_p_value")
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
    # the textbook RSI(14) thresholds: oversold at or below 30, overbought at or above 70 (on the event day)
    "RSI_BELOW_30": "rsi <= 30",
    "RSI_ABOVE_70": "rsi >= 70",
}


BASIC_CONDITIONS = [k for k in DEFAULT_CONDITIONS if "&" not in k and k != "ALL"]
# Conditions that exclude each other (observed: 'RSI_BELOW_30 & RSI_ABOVE_70', an empty set by definition).
EXCLUSIVE_CONDITIONS = [{"RSI_BELOW_30", "RSI_ABOVE_70"}, {"RSI_LOCAL_LOW", "RSI_ABOVE_70"},
                        {"XU100_UP", "XU100_DOWN"}, {"HIGH_VOL", "LOW_VOL"}]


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
    for group in EXCLUSIVE_CONDITIONS:
        both = [p for p in parts if p in group]
        if len(both) > 1:
            raise ValueError(f"conditions {both} cannot hold on the same day; use one of them")
    return " and ".join(DEFAULT_CONDITIONS[p] for p in parts)


def condition_membership(episodes: pd.DataFrame, days: pd.DataFrame, conditions: dict | None) -> dict:
    """{condition: [bool per episode]} for the requested conditions other than ALL: an episode belongs to a
    condition when it holds on any of its event days (the rule of compare_conditions)."""
    out = {}
    if not len(days):
        return out
    episode_id = days["new_episode"].cumsum()
    ep_ids = episode_id.loc[episodes.index]
    for name, q in (conditions or {}).items():
        if q is None:
            continue
        ids = set(episode_id[days.eval(q).fillna(False).astype(bool)])
        out[name] = ep_ids.isin(ids).tolist()
    return out


def compare_conditions(ev: pd.DataFrame, conditions: dict | None = None, days: pd.DataFrame | None = None,
                       **kw) -> dict:
    """Summaries of the same event family under single and combined conditions, all counted in episodes.
    With `days` (every event day, `new_episode` marking episode starts) an episode belongs to a condition when the
    condition holds on ANY of its event days, and its statistics start from the episode's first day like ALL.
    Observed: a condition read only on the first day of an episode missed episodes in which the condition was
    met on a later event day of the same episode. Every subset is a subset of ALL (never larger)."""
    out = {}
    episode_id = days["new_episode"].cumsum() if days is not None and len(days) else None
    for name, q in (conditions or DEFAULT_CONDITIONS).items():
        if q is None:
            sub = ev
        elif episode_id is not None:
            ids = set(episode_id[days.eval(q).fillna(False).astype(bool)])
            sub = ev[episode_id.loc[ev.index].isin(ids).values]
        else:
            sub = ev.query(q)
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
    s, e = meta.get("period_start") or config.ANALYSIS_START, meta.get("period_end") or config.AS_OF
    base = base_rates(get_stock_history(ticker, warmup=True)["close"], EVENT_FAMILIES[family], s, e)
    sh = cfg["success_horizon"]
    table = pd.DataFrame()
    if len(episodes):
        table = episodes[["close", "rsi"] + [f"fwd_ret_{h}d" for h in (5, 10, 20) if f"fwd_ret_{h}d" in episodes]]
        ep = ev["new_episode"].cumsum()
        rsi_range = ev["rsi"].groupby(ep).agg(["min", "max"])
        table = table.assign(rsi_min_in_episode=rsi_range["min"].loc[ep.loc[episodes.index]].values,
                             rsi_max_in_episode=rsi_range["max"].loc[ep.loc[episodes.index]].values,
                             success_5d=episodes["success"])
        # which requested condition each episode belongs to (same membership rule as compare_conditions); only for
        # conditions the call asked for, not the default set of every standard condition
        asked = conditions if conditions is not None and conditions is not DEFAULT_CONDITIONS else {}
        for name, members in condition_membership(episodes, ev, asked).items():
            table[name] = members
        table = table.reset_index()
        table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    return {
        "ticker": meta.get("ticker", ticker.upper()), "event": family,
        "period": [s, e],
        "n_event_days": int(len(ev)),
        "n_episodes": int(len(episodes)),
        "counting_rule": f"statistics use episodes: an event day starts a new episode if no same event "
                         f"occurred in the previous {cfg['episode_gap']} trading days; an episode is in a condition "
                         f"subset when the condition holds on any of its event days; every subset is counted in "
                         f"episodes, so it never exceeds ALL",
        "success_rule": f"success at h days = the close h trading days after the event day moved in the expected "
                        f"direction against the event-day close (headline: h = {sh}); base_rate = the same share "
                        f"over all trading days of the period; binom_p_value = exact two-sided binomial test of "
                        f"the success count against base_rate",
        "conditions": compare_conditions(episodes, conditions, days=ev, base=base) if len(episodes) else {},
        "episode_dates": [d.strftime("%Y-%m-%d") for d in episodes.index],
        "episodes": table,
        **(_divergence_detail(ticker, family, s, e, cfg) if family in DIVERGENCE_FAMILIES else {}),
    }


def _divergence_detail(ticker: str, family: str, start, end, cfg: dict) -> dict:
    """The pivot pairs behind each divergence signal of [start, end] and its 20-day forward return (window closed
    at `end`), with the definition used."""
    df = get_stock_history(ticker, warmup=True)
    ctx = add_context(calculate_indicators(df), get_index_history(warmup=True), cfg)
    cand = divergence_candidates(ctx, cfg, DIVERGENCE_FAMILIES[family])
    cand = cand[(cand["signal_date"] >= pd.Timestamp(start)) & (cand["signal_date"] <= pd.Timestamp(end))].copy()
    close = ctx["close"].loc[:pd.Timestamp(end)]
    fwd = close.shift(-20) / close - 1
    cand["fwd_ret_20d"] = cand["signal_date"].map(fwd)
    for c in ("pivot1_date", "pivot2_date", "signal_date"):
        cand[c] = cand[c].dt.strftime("%Y-%m-%d")
    k = cfg["div_pivot_k"]
    side = "high" if DIVERGENCE_FAMILIES[family] == "HIGH" else "low"
    return {"definition": {
        "pivot_window": f"a price pivot {side} is the extreme of {2 * k + 1} bars ({k} on each side); the RSI(14) "
                        f"value of a pivot is the RSI extreme in the same window",
        "comparison": "two consecutive price pivots at most "
                      f"{cfg['div_max_gap']} trading days apart",
        "price_rule": (f"second high >= first high x (1 - {cfg['div_price_tol']})" if side == "high"
                       else f"second low <= first low x (1 + {cfg['div_price_tol']})"),
        "rsi_rule": (f"second RSI peak <= first RSI peak - {cfg['div_rsi_min_diff']} points" if side == "high"
                     else f"second RSI trough >= first RSI trough + {cfg['div_rsi_min_diff']} points"),
        "signal_day": f"the confirmation day of the second pivot (pivot + {k} trading days): no look-ahead"},
        "candidates": cand.round(4)}
