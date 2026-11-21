"""Sector catch-up, weekday patterns and backtest mechanics on synthetic data."""
import numpy as np
import pandas as pd

from bist_harness import backtest as bt
from bist_harness.patterns import _observations, _parse, _period_stats
from bist_harness.sector import catchup_events
from bist_harness import config


def test_sector_name_resolution_turkish():
    from bist_harness.sector import resolve_group
    assert resolve_group("Bankacılık sektörü")[0] == "Bankacilik"
    assert resolve_group("perakende")[0] == "Perakende"
    assert resolve_group("Gıda")[0] == "Gida_Icecek"
    assert "MAVI" in resolve_group("Perakende")[1]
    assert resolve_group(None, ["bimas", "MGROS.IS"])[1] == ["BIMAS", "MGROS"]


def test_catchup_detects_constructed_laggard():
    idx = pd.bdate_range("2024-01-01", periods=80)
    a = pd.Series(np.linspace(100, 130, 80), index=idx)       # leader
    b = pd.Series(np.linspace(100, 128, 80), index=idx)
    lag = np.concatenate([np.full(40, 100.0), np.linspace(100, 150, 40)])  # flat, then catches up
    c = pd.Series(lag, index=idx)
    panel = pd.DataFrame({"A": a, "B": b, "C": c})
    xu = pd.Series(np.full(80, 100.0), index=idx)
    ev = catchup_events(panel, xu, window=20, lag_threshold=-0.05, forward=(5, 10, 20),
                        start="2024-01-01", end="2024-12-31")
    assert len(ev) and set(ev["ticker"]) == {"C"}
    first = ev.iloc[0]
    assert first["lag"] <= -0.05
    later = ev[ev["date"] >= idx[40]]
    assert (later["fwd_rel_20d"].dropna() > 0).all()


def test_weekday_pattern_counts():
    # 10 weeks: Mon-Wed down / Thu-Fri up in the first 6 weeks only
    idx = pd.bdate_range("2024-01-01", periods=50)
    r = []
    for w in range(10):
        r += [-0.01, -0.01, -0.01, 0.01, 0.01] if w < 6 else [0.01, -0.01, 0.01, -0.01, 0.01]
    ret = pd.Series(r, index=idx)
    kind, cond, outc, _ = _parse("MON_TUE_WED_DOWN_THU_FRI_UP")
    obs = _observations(ret, kind, cond, outc)
    st = _period_stats(obs, config.COST_SCENARIOS)
    assert st["n_opportunities"] == 10 and st["n_condition"] == 6 and st["n_full_pattern"] == 6
    assert st["p_outcome_given_condition"] == 1.0
    assert np.isclose(st["cond_mean_hold_return"], 1.01 ** 2 - 1)
    base = config.COST_SCENARIOS["base"]
    assert np.isclose(st["net_mean_after_costs"]["base"],
                      (1.01 ** 2 - 1) - 2 * (base["commission"] + base["slippage"]))


def test_sequence_pattern():
    idx = pd.bdate_range("2024-01-01", periods=8)
    ret = pd.Series([-0.01, -0.01, -0.01, 0.02, 0.02, 0.0, 0.01, 0.01], index=idx)
    kind, cond, outc, _ = _parse("DDD => UU")
    obs = _observations(ret, kind, cond, outc)
    hit = obs[obs["cond"]]
    assert len(hit) == 1 and bool(hit["outcome"].iloc[0])


def test_trades_enter_next_open_and_skip_incomplete():
    idx = pd.bdate_range("2024-01-01", periods=10)
    px = pd.DataFrame({"open": np.arange(10, 20, dtype=float), "close": np.arange(10.5, 20.5, dtype=float)}, index=idx)
    sig = pd.DataFrame({"date": [idx[0], idx[8]], "ticker": ["X", "X"]})
    tr = bt.build_trades(sig, {"X": px}, hold=3)
    done = tr[tr["complete"]].iloc[0]
    assert done["entry_date"] == idx[1] and done["entry_price"] == 11.0   # open of t+1
    assert done["exit_date"] == idx[3] and done["exit_price"] == 13.5     # close of t+3
    assert (~tr["complete"]).sum() == 1                                     # signal near the end


def test_costs_reduce_returns():
    idx = pd.bdate_range("2024-01-01", periods=10)
    px = pd.DataFrame({"open": np.full(10, 10.0), "close": np.full(10, 11.0)}, index=idx)
    sig = pd.DataFrame({"date": [idx[0]], "ticker": ["X"]})
    tr = bt.build_trades(sig, {"X": px}, hold=2)
    d0 = bt.daily_strategy_returns(tr, {"X": px}, idx, 0.0)
    d1 = bt.daily_strategy_returns(tr, {"X": px}, idx, 0.0015)
    assert (1 + d1).prod() < (1 + d0).prod()
    assert np.isclose((1 + d0).prod() - 1, 0.1)
