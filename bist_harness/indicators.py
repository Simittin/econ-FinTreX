"""Technical indicators implemented in plain pandas/numpy.

Rule: every value at date t uses only data up to and including t (causal).
tests/test_no_lookahead.py verifies this by recomputing on truncated data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_CONFIG = {
    "sma": (20, 50, 200),
    "ema": (12, 26),
    "rsi": 14,
    "macd": (12, 26, 9),
    "bollinger": (20, 2.0),
    "atr": 14,
    "kama": (10, 2, 30),
    "supertrend": (10, 3.0),
    "ichimoku": (9, 26, 52),
    "volume_window": 20,
}


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder smoothing (RMA), used by RSI and ATR."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = wilder(delta.clip(lower=0), n)
    loss = wilder(-delta.clip(upper=0), n)
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    out[(loss == 0) & gain.notna()] = 100.0
    return out


def macd(close: pd.Series, fast=12, slow=26, signal=9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})


def bollinger(close: pd.Series, n=20, k=2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    upper, lower = mid + k * sd, mid - k * sd
    return pd.DataFrame({
        "bb_mid": mid, "bb_upper": upper, "bb_lower": lower,
        "bb_width": (upper - lower) / mid,
        "bb_pctb": (close - lower) / (upper - lower),
    })


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(),
                      (df["low"] - prev).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n=14) -> pd.Series:
    return wilder(true_range(df), n)


def kama(close: pd.Series, n=10, fast=2, slow=30) -> pd.Series:
    """Kaufman Adaptive Moving Average."""
    change = (close - close.shift(n)).abs()
    volatility = close.diff().abs().rolling(n, min_periods=n).sum()
    er = (change / volatility).fillna(0.0)
    fast_sc, slow_sc = 2.0 / (fast + 1), 2.0 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    values = close.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) > n:
        out[n] = values[n]
        scv = sc.to_numpy()
        for i in range(n + 1, len(values)):
            out[i] = out[i - 1] + scv[i] * (values[i] - out[i - 1])
    return pd.Series(out, index=close.index)


def supertrend(df: pd.DataFrame, n=10, mult=3.0) -> pd.DataFrame:
    """Supertrend line and direction (+1 bullish, -1 bearish)."""
    a = atr(df, n).to_numpy()
    hl2 = ((df["high"] + df["low"]) / 2).to_numpy()
    close = df["close"].to_numpy()
    upper_basic, lower_basic = hl2 + mult * a, hl2 - mult * a
    m = len(df)
    upper, lower = np.full(m, np.nan), np.full(m, np.nan)
    line, direction = np.full(m, np.nan), np.full(m, np.nan)
    start = int(np.argmax(~np.isnan(a))) if np.any(~np.isnan(a)) else m
    for i in range(start, m):
        if i == start:
            upper[i], lower[i] = upper_basic[i], lower_basic[i]
            direction[i] = 1.0 if close[i] >= hl2[i] else -1.0
        else:
            upper[i] = upper_basic[i] if (upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
            lower[i] = lower_basic[i] if (lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]
            if direction[i - 1] == -1.0 and close[i] > upper[i - 1]:
                direction[i] = 1.0
            elif direction[i - 1] == 1.0 and close[i] < lower[i - 1]:
                direction[i] = -1.0
            else:
                direction[i] = direction[i - 1]
        line[i] = lower[i] if direction[i] == 1.0 else upper[i]
    return pd.DataFrame({"supertrend": line, "supertrend_dir": direction}, index=df.index)


def ichimoku(df: pd.DataFrame, tenkan=9, kijun=26, senkou=52) -> pd.DataFrame:
    """Ichimoku cloud as visible on date t (spans computed `kijun` days earlier).

    The classical Chikou span plots today's close 26 days in the past, which would
    leak future data into earlier rows. We use the causal equivalent instead:
    chikou_above = close_t > close_{t-26}.
    """
    hh = lambda n: df["high"].rolling(n, min_periods=n).max()
    ll = lambda n: df["low"].rolling(n, min_periods=n).min()
    tk = (hh(tenkan) + ll(tenkan)) / 2
    kj = (hh(kijun) + ll(kijun)) / 2
    span_a = ((tk + kj) / 2).shift(kijun)
    span_b = ((hh(senkou) + ll(senkou)) / 2).shift(kijun)
    top = pd.concat([span_a, span_b], axis=1).max(axis=1, skipna=False)
    bottom = pd.concat([span_a, span_b], axis=1).min(axis=1, skipna=False)
    close = df["close"]
    state = pd.Series(np.where(close > top, "ABOVE", np.where(close < bottom, "BELOW", "INSIDE")),
                      index=df.index).where(top.notna())
    return pd.DataFrame({
        "ichi_tenkan": tk, "ichi_kijun": kj, "ichi_span_a": span_a, "ichi_span_b": span_b,
        "ichi_cloud_top": top, "ichi_cloud_bottom": bottom, "ichi_state": state,
        "ichi_chikou_above": (close > close.shift(kijun)).where(close.shift(kijun).notna()),
    })


def calculate_indicators(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Return df with all indicator columns appended. Unknown config keys are an error listing the valid ones
    (never silently ignored: {'indicators': [...]} used to be accepted and changed nothing)."""
    unknown = sorted(set(config or {}) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError(f"unknown indicator setting(s) {unknown}; the settings are the indicator lengths "
                         f"{DEFAULT_CONFIG} (all indicators are always computed)")
    for k, v in (config or {}).items():
        d = DEFAULT_CONFIG[k]
        n = len(d) if isinstance(d, tuple) else 1
        got = len(v) if isinstance(v, (list, tuple)) else 1
        if got != n or not all(isinstance(x, (int, float)) and x > 0 for x in (v if isinstance(v, (list, tuple)) else [v])):
            raise ValueError(f"indicator setting '{k}' needs {n} positive number(s) like {d}, got {v}")
    cfg = {**DEFAULT_CONFIG, **{k: tuple(v) if isinstance(v, list) else v for k, v in (config or {}).items()}}
    out = df.copy()
    c = out["close"]
    for n in cfg["sma"]:
        out[f"sma_{n}"] = sma(c, n)
    for n in cfg["ema"]:
        out[f"ema_{n}"] = ema(c, n)
    out["rsi"] = rsi(c, cfg["rsi"])
    out = out.join(macd(c, *cfg["macd"]))
    out = out.join(bollinger(c, *cfg["bollinger"]))
    out["atr"] = atr(out, cfg["atr"])
    out["atr_pct"] = out["atr"] / c
    out["kama"] = kama(c, *cfg["kama"])
    out["kama_slope_5"] = out["kama"].pct_change(5, fill_method=None)
    out = out.join(supertrend(out, *cfg["supertrend"]))
    out = out.join(ichimoku(out, *cfg["ichimoku"]))
    vw = cfg["volume_window"]
    prev_vol = out["volume"].shift(1).rolling(vw, min_periods=vw)
    out["volume_ratio"] = out["volume"] / prev_vol.mean()
    out["volume_z"] = (out["volume"] - prev_vol.mean()) / prev_vol.std()
    out["ret_1d"] = c.pct_change(fill_method=None)
    out["vol_20d"] = out["ret_1d"].rolling(20, min_periods=20).std() * np.sqrt(252)
    return out
