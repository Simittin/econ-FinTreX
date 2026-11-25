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


def test_sector_names_from_document_labels_and_tickers():
    import pytest
    from bist_harness.sector import resolve_group
    assert resolve_group("Banking")[0] == "Bankacilik"                 # simplified labels of doc section 5
    assert resolve_group("Retail Trade")[0] == "Perakende"
    assert resolve_group("Retail")[0] == "Perakende"                   # 'Retail Trade' + 'Retail / Apparel'
    assert resolve_group("Telecommunications sector")[0] == "Telekomunikasyon"
    assert resolve_group("Transportation / Airlines")[0] == "Havacilik_Lojistik"
    assert resolve_group("Cement")[0] == "Insaat_Yapi_Malzemeleri"
    assert resolve_group("AKBNK sektörü")[0] == "Bankacilik"           # a member ticker names its group
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_group("Chemicals")                                     # Plastics vs Fertilizer: two groups


def test_weekday_pattern_condition_must_precede_outcome():
    import pytest
    for bad in ("WED- => TUE+", "FRI+ => MON+", "MON-,THU- => WED+"):
        with pytest.raises(ValueError, match="before every outcome day"):
            _parse(bad)
    with pytest.raises(ValueError, match="bad weekday token"):
        _parse("MON-,XYZ+ => FRI+")
    with pytest.raises(ValueError, match="bad up/down"):
        _parse("DDX => UU")
    assert _parse("POST_LARGE_DOWN")[2] == [1, 1, 1]                  # outcome parsed to signs, not 'UUU'


def test_weekday_strategy_rejects_lookahead_pattern():
    from bist_harness import tools
    out = tools.run_backtest({"type": "weekday", "ticker": "THYAO", "pattern": "WED- => TUE+"})
    assert "error" in out and "before every outcome day" in out["error"]


def test_post_large_down_preset_runs():
    from bist_harness.patterns import test_weekday_pattern
    res = test_weekday_pattern("THYAO", "POST_LARGE_DOWN")
    assert res["pattern_type"] == "large_down" and res["periods"]["in_sample"]["n_opportunities"] > 0


def test_in_sample_and_out_of_sample_never_overlap():
    from bist_harness import tools
    out = tools.test_weekday_pattern("THYAO", "MON- => FRI+", out_sample_start="2026-01-01")
    assert out["periods"]["in_sample"]["end"] == "2025-12-31"          # defaults to the day before OOS
    assert out["periods"]["out_of_sample"]["start"] == "2026-01-01"
    bad = tools.test_weekday_pattern("THYAO", "MON- => FRI+", in_sample_end="2026-03-31",
                                     out_sample_start="2026-01-01")
    assert "error" in bad and "overlaps" in bad["error"]


def test_backtest_calendar_keeps_sessions_missing_from_xu100():
    cal = bt.backtest_calendar("2024-01-01", config.AS_OF)
    assert pd.Timestamp("2024-12-25") in cal and pd.Timestamp("2025-12-25") in cal
    assert cal.max() <= pd.Timestamp(config.AS_OF)


def test_turkish_sector_labels():
    from bist_harness.sector import resolve_group
    for name, group in (("Çimento", "Insaat_Yapi_Malzemeleri"), ("havayolu", "Havacilik_Lojistik"),
                        ("Elektrik", "Enerji"), ("gayrimenkul", "GYO"), ("aracı kurum", "Sigorta_Araci_Kurum"),
                        ("beyaz eşya", "Dayanikli_Tuketim"), ("Petrol", "Petrokimya_Endustri")):
        assert resolve_group(name)[0] == group, name


def test_sector_ranking_survives_a_member_without_a_bar():
    from bist_harness import tools
    out = tools.rank_sector_relative_strength(sector="Otomotiv", date="2024-08-19", windows=[20])
    assert "error" not in out
    assert any(w.startswith("MISSING_BAR") for w in out["warnings"])
    w = out["windows"]["20d"]
    assert len(w["peers"]) < len(out["members"])                      # the stock without a bar is excluded


def test_weekday_pattern_is_broken_down_by_market_regime():
    """Doc section 12: test the pattern in different market regimes (XU100 direction, volatility). Each regime
    is compared with its own unconditional rate, and the regime label of a date never uses later data."""
    from bist_harness.data import get_index_history
    from bist_harness.events import market_regimes
    from bist_harness.patterns import test_weekday_pattern as twp
    res = twp("THYAO", "DDD => UU")
    reg = res["periods"]["in_sample"]["by_regime"]
    assert {"XU100_UP", "XU100_DOWN", "HIGH_VOL", "LOW_VOL", "stable_across_regimes"} <= set(reg)
    assert reg["XU100_UP"]["n_condition"] + reg["XU100_DOWN"]["n_condition"] <= \
        res["periods"]["in_sample"]["n_condition"]
    market = get_index_history(warmup=True)
    dates = market.index[300::97]
    full = market_regimes(market, dates)
    for d in dates:                                                        # causal: cut the future away
        cut = market_regimes(market.loc[:d], pd.DatetimeIndex([d]))
        assert cut.loc[d].equals(full.loc[d])
