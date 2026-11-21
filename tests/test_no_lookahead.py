"""Look-ahead tests: values at date t must not change when future bars are removed."""
import numpy as np
import pandas as pd
import pytest

from bist_harness import indicators as ind
from bist_harness.events import detect_events
from bist_harness.sr import sr_touch_flags


def synthetic_ohlcv(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    high = close * (1 + rng.uniform(0, 0.02, n))
    low = close * (1 - rng.uniform(0, 0.02, n))
    open_ = low + (high - low) * rng.uniform(0, 1, n)
    vol = rng.integers(1_000, 10_000, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


CUT = 300


def test_indicators_are_causal():
    df = synthetic_ohlcv()
    full = ind.calculate_indicators(df)
    part = ind.calculate_indicators(df.iloc[:CUT])
    common = part.index
    num = full.select_dtypes("number").columns
    pd.testing.assert_frame_equal(full.loc[common, num], part[num], check_exact=False, rtol=1e-9)
    assert (full.loc[common, "ichi_state"].fillna("NA") == part["ichi_state"].fillna("NA")).all()


def test_event_flags_are_causal():
    df = synthetic_ohlcv()
    full = detect_events(ind.calculate_indicators(df), start="2023-01-01", end="2030-01-01")
    part = detect_events(ind.calculate_indicators(df.iloc[:CUT]), start="2023-01-01", end="2030-01-01")
    cutoff = df.index[CUT - 1]
    f = full.loc[full.index <= cutoff, ["event", "close"]].reset_index()
    p = part[["event", "close"]].reset_index()
    pd.testing.assert_frame_equal(f.sort_values(["date", "event"]).reset_index(drop=True),
                                  p.sort_values(["date", "event"]).reset_index(drop=True))


def test_sr_touches_are_causal():
    df = synthetic_ohlcv()
    s_full, r_full = sr_touch_flags(df)
    s_part, r_part = sr_touch_flags(df.iloc[:CUT])
    assert (s_full.iloc[:CUT].values == s_part.values).all()
    assert (r_full.iloc[:CUT].values == r_part.values).all()


def test_forward_returns_incomplete_at_end():
    df = synthetic_ohlcv()
    ev = detect_events(ind.calculate_indicators(df), start="2023-01-01", end="2030-01-01")
    last = df.index[-1]
    tail = ev[ev.index > df.index[-6]]
    assert tail["fwd_ret_5d"].isna().all()           # t+5 beyond the data -> incomplete
    head = ev[ev.index <= df.index[-11]]
    assert head["fwd_ret_10d"].notna().all()
    assert last == df.index[-1]


def test_rsi_pivot_dated_on_confirmation():
    # RSI trough must not be reported on the pivot bar itself (that needs k future bars)
    df = synthetic_ohlcv()
    ev = detect_events(ind.calculate_indicators(df), families=["RSI_TROUGH"],
                       start="2023-01-01", end="2030-01-01")
    full = ind.calculate_indicators(df)
    for d in ev.index:
        i = full.index.get_loc(d)
        assert full["rsi"].iloc[i - 3] == full["rsi"].iloc[i - 6:i + 1].min()
