"""Market data layer: Yahoo Finance download, local Parquet cache, point-in-time clamp.

Every price that leaves this module has date <= AS_OF. The cache is a frozen
snapshot, so repeated runs see identical data (reproducibility).
"""
from __future__ import annotations

import os

import pandas as pd

from . import config


def load_universe(role: str | None = None) -> pd.DataFrame:
    """Study universe and sector map. role='core' -> the 30 study stocks only."""
    uni = pd.read_csv(config.CONFIG_DIR / "universe.csv")
    if role is not None:
        uni = uni[uni["role"] == role]
    return uni.reset_index(drop=True)


def to_yahoo_symbol(ticker: str) -> str:
    t = ticker.strip().upper()
    if t.startswith("^") or t.endswith(".IS") or "=" in t:
        return t
    return f"{t}.IS"


def _cache_path(symbol: str):
    safe = symbol.replace("^", "IDX_").replace("=", "_")
    return config.RAW_DIR / f"{safe}.parquet"


def _download(symbol: str) -> pd.DataFrame:
    import yfinance as yf

    end_exclusive = (pd.Timestamp(config.AS_OF) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(symbol, start=config.WARMUP_START, end=end_exclusive, auto_adjust=False,
                      actions=False, progress=False, multi_level_index=False)
    if raw is None or raw.empty:
        raise ValueError(f"No data returned by Yahoo Finance for {symbol}")
    raw = raw.rename(columns=str.lower).rename(columns={"adj close": "adj_close"})
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
    raw.index.name = "date"
    return raw[["open", "high", "low", "close", "adj_close", "volume"]]


def _load_raw(symbol: str, refresh: bool = False) -> pd.DataFrame:
    """Frozen snapshot in data/raw. The final system is offline: a symbol without a local file is an
    unknown ticker, never a silent download (which would also change the snapshot). Downloading needs
    refresh=True or the environment variable BIST_ALLOW_DOWNLOAD=1."""
    path = _cache_path(symbol)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    if not (refresh or os.environ.get("BIST_ALLOW_DOWNLOAD") == "1"):
        raise ValueError(f"No local price data for {symbol}: not in the frozen snapshot (data/raw). Known tickers "
                         "are listed in config/universe.csv")
    df = _download(symbol)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def _clamp_dates(start, end, warmup: bool):
    floor = config.WARMUP_START if warmup else config.ANALYSIS_START
    start = pd.Timestamp(start or floor)
    end_req = pd.Timestamp(end or config.AS_OF)
    end = min(end_req, pd.Timestamp(config.AS_OF))
    return start, end, end_req > end


def _prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Dividend/split-adjusted OHLC (scaled by adj_close/close); raw close kept."""
    df = raw[~raw.index.duplicated(keep="last")].sort_index().copy()
    df = df.dropna(subset=["close"])
    factor = df["adj_close"] / df["close"]
    out = pd.DataFrame(index=df.index)
    for col in ("open", "high", "low"):
        out[col] = df[col] * factor
    out["close"] = df["adj_close"]
    out["volume"] = df["volume"].astype(float)
    out["raw_close"] = df["close"]
    return out


def load_corporate_actions() -> pd.DataFrame:
    """Capital increases Yahoo left unadjusted, with ratios taken from KAP (config/corporate_actions.csv)."""
    path = config.CONFIG_DIR / "corporate_actions.csv"
    if not path.exists():
        return pd.DataFrame(columns=["ticker", "break_date", "action", "capital_ratio", "subscription_price"])
    ca = pd.read_csv(path, parse_dates=["break_date"])
    return ca


def _apply_corporate_actions(ticker: str, df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Divide prices before each break date by the adjustment factor (volume multiplied).

    bonus  : factor = capital ratio k
    rights : factor = P_cum / TERP, TERP = (P_cum + (k - 1) * S) / k, S = subscription price (1 TL nominal)
    raw_close is left untouched (it is the traded price, used with issued capital for market value).
    """
    ca = load_corporate_actions()
    ca = ca[ca["ticker"] == ticker]
    applied = []
    for a in ca.itertuples():
        before = df.index < a.break_date
        if not before.any() or before.all():
            continue
        p_cum = float(df.loc[before, "raw_close"].iloc[-1])
        k = float(a.capital_ratio)
        if a.action == "rights":
            terp = (p_cum + (k - 1) * float(a.subscription_price)) / k
            factor = p_cum / terp
        else:
            factor = k
        for col in ("open", "high", "low", "close"):
            df.loc[before, col] = df.loc[before, col] / factor
        df.loc[before, "volume"] = df.loc[before, "volume"] * factor
        applied.append({"break_date": str(a.break_date.date()), "action": a.action,
                        "capital_ratio": k, "factor": round(factor, 4)})
    return df, applied


def get_stock_history(ticker: str, start=None, end=None, warmup: bool = False,
                      refresh: bool = False) -> pd.DataFrame:
    """Adjusted daily OHLCV for one BIST ticker, never later than AS_OF.

    warmup=True allows data from WARMUP_START (for indicator initialisation only).
    Metadata is attached in df.attrs['meta'].
    """
    symbol = to_yahoo_symbol(ticker)
    start, end, clamped = _clamp_dates(start, end, warmup)
    tkr = ticker.upper().replace(".IS", "")
    df, applied = _apply_corporate_actions(tkr, _prepare(_load_raw(symbol, refresh)))
    df = df.loc[(df.index >= start) & (df.index <= end)]
    df.attrs["meta"] = {
        "ticker": tkr,
        "symbol": symbol,
        "source": "Yahoo Finance (yfinance), adjusted for splits/dividends",
        "start": df.index.min().strftime("%Y-%m-%d") if len(df) else None,
        "end": df.index.max().strftime("%Y-%m-%d") if len(df) else None,
        "rows": int(len(df)),
        "as_of": config.AS_OF,
        "end_clamped_to_as_of": bool(clamped),
        "corporate_action_adjustments": applied,
    }
    return df


_CALENDAR = None


def trading_calendar() -> pd.DatetimeIndex:
    """BIST trading days <= AS_OF: dates on which at least half of the universe has a bar.

    Used instead of the XU100 series, which on Yahoo misses some real sessions (e.g. 25 December).
    """
    global _CALENDAR
    if _CALENDAR is None:
        counts = pd.Series(dtype=float)
        tickers = load_universe()["ticker"].tolist()
        for t in tickers:
            idx = _prepare(_load_raw(to_yahoo_symbol(t))).index
            counts = counts.add(pd.Series(1.0, index=idx), fill_value=0)
        cal = counts[counts >= len(tickers) / 2].index
        _CALENDAR = cal[cal <= pd.Timestamp(config.AS_OF)]
    return _CALENDAR


def get_index_history(index: str = config.INDEX_SYMBOL, start=None, end=None,
                      warmup: bool = False, refresh: bool = False) -> pd.DataFrame:
    """Benchmark index series (default XU100), never later than AS_OF."""
    symbol = index if index.endswith(".IS") or index.startswith("^") else f"{index.upper()}.IS"
    return get_stock_history(symbol, start=start, end=end, warmup=warmup, refresh=refresh)


def get_close_panel(tickers, start=None, end=None, warmup: bool = False) -> pd.DataFrame:
    """Adjusted closes for several tickers, one column per ticker."""
    cols = {}
    for t in tickers:
        df = get_stock_history(t, start=start, end=end, warmup=warmup)
        cols[df.attrs["meta"]["ticker"]] = df["close"]
    return pd.DataFrame(cols).sort_index()
