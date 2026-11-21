"""Support/resistance from confirmed price pivots.

A pivot high at bar p (high[p] is the max of high[p-k .. p+k]) is only KNOWN at
bar p+k. Levels used on date t are built from pivots confirmed before t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_SR_CONFIG = {"pivot_k": 5, "tolerance": 0.015, "lookback": 250, "min_pivots": 2}


def confirmed_pivots(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Rows: pivot_date, confirm_date, price, kind ('HIGH'/'LOW'), volume_ratio at pivot."""
    win = 2 * k + 1
    hi = df["high"]
    lo = df["low"]
    is_hi = hi.shift(k) == hi.rolling(win, min_periods=win).max()
    is_lo = lo.shift(k) == lo.rolling(win, min_periods=win).min()
    vol_ratio = df["volume"] / df["volume"].shift(1).rolling(20, min_periods=20).mean()
    idx = df.index
    rows = []
    for i in np.flatnonzero(is_hi.to_numpy()):
        rows.append((idx[i - k], idx[i], float(hi.iloc[i - k]), "HIGH", float(vol_ratio.iloc[i - k])))
    for i in np.flatnonzero(is_lo.to_numpy()):
        rows.append((idx[i - k], idx[i], float(lo.iloc[i - k]), "LOW", float(vol_ratio.iloc[i - k])))
    out = pd.DataFrame(rows, columns=["pivot_date", "confirm_date", "price", "kind", "volume_ratio"])
    return out.sort_values("confirm_date").reset_index(drop=True)


def _cluster(prices: np.ndarray, tol: float) -> list[list[int]]:
    order = np.argsort(prices)
    clusters, current = [], [order[0]] if len(order) else []
    for i in order[1:]:
        center = prices[current].mean()
        if abs(prices[i] - center) / center <= tol:
            current.append(i)
        else:
            clusters.append(current)
            current = [i]
    if current:
        clusters.append(current)
    return clusters


def find_support_resistance(df: pd.DataFrame, tolerance: float | None = None, as_of=None,
                            config: dict | None = None) -> pd.DataFrame:
    """Price zones known at `as_of` (default: last bar), with touch count and strength."""
    cfg = {**DEFAULT_SR_CONFIG, **(config or {})}
    tol = tolerance if tolerance is not None else cfg["tolerance"]
    as_of = pd.Timestamp(as_of) if as_of is not None else df.index[-1]
    hist = df.loc[df.index <= as_of].tail(cfg["lookback"] + cfg["pivot_k"])
    piv = confirmed_pivots(hist, cfg["pivot_k"])
    piv = piv[piv["confirm_date"] <= as_of]
    if piv.empty:
        return pd.DataFrame()
    last_close = float(hist["close"].iloc[-1])
    prices = piv["price"].to_numpy()
    rows = []
    for members in _cluster(prices, tol):
        p = piv.iloc[members]
        level = float(p["price"].mean())
        band_lo, band_hi = level * (1 - tol), level * (1 + tol)
        touching = (hist["low"] <= band_hi) & (hist["high"] >= band_lo)
        # a touch = first bar of a contiguous run of bars inside the zone
        touches = int((touching & ~touching.shift(1, fill_value=False)).sum())
        last_touch = hist.index[touching.to_numpy()].max() if touching.any() else None
        rows.append({
            "level": round(level, 4),
            "zone_low": round(band_lo, 4),
            "zone_high": round(band_hi, 4),
            "type": "SUPPORT" if level < last_close else "RESISTANCE",
            "n_pivots": int(len(p)),
            "touch_count": touches,
            "last_touch": last_touch.strftime("%Y-%m-%d") if last_touch is not None else None,
            "days_since_touch": int((as_of - last_touch).days) if last_touch is not None else None,
            "avg_pivot_volume_ratio": round(float(p["volume_ratio"].mean()), 3),
            "distance_pct": round((level / last_close - 1), 4),
        })
    out = pd.DataFrame(rows)
    out = out[out["n_pivots"] >= cfg["min_pivots"]]
    if out.empty:
        return out
    recency = 1 / (1 + out["days_since_touch"].fillna(999) / 30)
    out["strength"] = (out["n_pivots"] + 0.5 * out["touch_count"]) * recency * out["avg_pivot_volume_ratio"].clip(0.5, 3)
    out["strength"] = out["strength"].round(3)
    return out.sort_values("strength", ascending=False).reset_index(drop=True)


def sr_touch_flags(df: pd.DataFrame, config: dict | None = None) -> tuple[pd.Series, pd.Series]:
    """Causal support/resistance touch flags.

    Support touch on t: low_t <= L*(1+tol) and close_t > L for some level L built from
    >= min_pivots pivots confirmed before t (within lookback). Resistance is symmetric.
    """
    cfg = {**DEFAULT_SR_CONFIG, **(config or {})}
    tol, k = cfg["tolerance"], cfg["pivot_k"]
    piv = confirmed_pivots(df, k)
    sup = pd.Series(False, index=df.index)
    res = pd.Series(False, index=df.index)
    if piv.empty:
        return sup, res
    lows, highs, closes = df["low"].to_numpy(), df["high"].to_numpy(), df["close"].to_numpy()
    conf = piv["confirm_date"].to_numpy()
    pdates = piv["pivot_date"].to_numpy()
    prices = piv["price"].to_numpy()
    idx = df.index.to_numpy()
    for i in range(len(df)):
        t = idx[i]
        lb = idx[max(0, i - cfg["lookback"])]
        known = (conf < t) & (pdates >= lb)
        if known.sum() < cfg["min_pivots"]:
            continue
        kp = prices[known]
        for members in _cluster(kp, tol):
            if len(members) < cfg["min_pivots"]:
                continue
            level = kp[members].mean()
            if lows[i] <= level * (1 + tol) and closes[i] > level and lows[i] >= level * (1 - 2 * tol):
                sup.iloc[i] = True
            if highs[i] >= level * (1 - tol) and closes[i] < level and highs[i] <= level * (1 + 2 * tol):
                res.iloc[i] = True
    return sup, res
