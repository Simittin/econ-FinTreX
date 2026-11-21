"""Known-value checks for indicator formulas."""
import numpy as np
import pandas as pd

from bist_harness import indicators as ind


def test_rsi_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert ind.rsi(up, 14).dropna().eq(100).all()
    down = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert ind.rsi(down, 14).dropna().lt(1e-9).all()


def test_bollinger_constant_series():
    s = pd.Series(np.full(30, 10.0))
    bb = ind.bollinger(s, 20, 2)
    assert np.allclose(bb["bb_upper"].dropna(), 10) and np.allclose(bb["bb_lower"].dropna(), 10)


def test_bollinger_matches_manual():
    s = pd.Series(np.arange(1, 41, dtype=float))
    bb = ind.bollinger(s, 20, 2)
    window = s.iloc[20:40]
    assert np.isclose(bb["bb_mid"].iloc[39], window.mean())
    assert np.isclose(bb["bb_upper"].iloc[39], window.mean() + 2 * window.std(ddof=0))


def test_kama_follows_trend_and_starts_at_n():
    s = pd.Series(np.linspace(100, 200, 100))
    k = ind.kama(s, 10, 2, 30)
    assert k.iloc[:10].isna().all() and k.iloc[10] == s.iloc[10]
    assert (k.diff().dropna() > 0).all()          # strictly trending input -> rising KAMA
    assert (k.iloc[11:] < s.iloc[11:]).all()      # lags below a rising price


def test_supertrend_direction_on_trends():
    idx = pd.bdate_range("2024-01-01", periods=120)
    up = np.linspace(100, 200, 60)
    down = np.linspace(200, 100, 60)
    c = np.concatenate([up, down])
    df = pd.DataFrame({"high": c * 1.01, "low": c * 0.99, "close": c}, index=idx)
    st = ind.supertrend(df, 10, 3)
    assert st["supertrend_dir"].iloc[50] == 1
    assert st["supertrend_dir"].iloc[-1] == -1


def test_ichimoku_cloud_shifted_forward():
    idx = pd.bdate_range("2024-01-01", periods=120)
    c = np.linspace(100, 220, 120)
    df = pd.DataFrame({"high": c + 1, "low": c - 1, "close": c}, index=idx)
    ic = ind.ichimoku(df)
    # span B at t is the 52-bar midpoint computed 26 bars earlier
    t = 100
    expected = (df["high"].iloc[t - 26 - 51:t - 26 + 1].max() + df["low"].iloc[t - 26 - 51:t - 26 + 1].min()) / 2
    assert np.isclose(ic["ichi_span_b"].iloc[t], expected)
    assert ic["ichi_state"].iloc[-1] == "ABOVE"
